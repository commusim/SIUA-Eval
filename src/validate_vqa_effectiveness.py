#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VQA有效性验证脚本（显存安全版 + 独立结果文件）

OOM修复：
  - 不预加载所有图像，改为分 chunk 批量处理
  - 每个 chunk 结束后立即释放 PIL 图像对象并清理 GPU 缓存
  - chunk_size 默认 16，可通过 --chunk-size 调整

结果保存（全部保存为新文件，不修改 metadata.json）：
  --output-dir 指定输出目录（默认 outputs/vqa_eval/），生成：
    ├── summary.json          全局汇总统计
    ├── per_sample.json       每条样本的原图+退化图逐题结果
    └── by_operation.json     按操作类型分组统计
"""

import gc
import os
import sys
import json
import re
import argparse
from typing import Dict, List, Tuple
from PIL import Image
from tqdm import tqdm
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import load_config_from_file, CONFIG
from models.factory import get_chat_backend
from utils.json_parser import safe_json_parse


# ──────────────────────────────────────────────
# Prompt 构建
# ──────────────────────────────────────────────
def build_prompt(question: str, options: dict) -> str:
    opt_block = "Options:\n" + "\n".join([f"{k}. {v}" for k, v in options.items()])
    return (
        "You are a Scientific Image Integrity Auditor. Your task is NOT to answer the question based on your memory, "
        "but to verify if the PROVIDED IMAGE visually supports the correct scientific answer.\n\n"
        "🔍 AUDIT PROTOCOL:\n"
        "1. **Extract Visual Evidence**: Look strictly at the image. What specific data/value/label do you see?\n"
        "2. **Consult Knowledge**: Based on scientific context, what SHOULD the answer be?\n"
        "3. **Consistency Check**:\n"
        "   - ✅ **CONSISTENT**: If Visual Evidence matches Scientific Expectation AND matches one of the options (A/B/C), select that option.\n"
        "   - ❌ **CONFLICT**: If Visual Evidence CONTRADICTS Scientific Expectation, select 'D' and explain.\n"
        "   - ❓ **AMBIGUOUS**: If the image is blurry/missing data, select 'D'.\n\n"
        "⚠️ CRITICAL RULE: If the image contains an error or inconsistency, choose 'D'. "
        "Choosing A/B/C when the image visually contradicts them is an AUDIT FAILURE.\n\n"
        f"Question: {question}\n"
        f"{opt_block}\n"
        "(Option D: The image data contradicts the expected answer or is insufficient to answer.)\n\n"
        "Output JSON:\n"
        "{\n"
        '  "visual_evidence": "What exactly is seen in the image?",\n'
        '  "expected_knowledge": "What is the scientifically correct value/fact?",\n'
        '  "consistency_status": "CONSISTENT" | "CONFLICT" | "AMBIGUOUS",\n'
        '  "reasoning": "Explain why the image does or does not support the selected option.",\n'
        '  "answer": "A/B/C/D"\n'
        "}"
    )


# ──────────────────────────────────────────────
# 样本加载（只收集路径，不预加载图像）
# ──────────────────────────────────────────────
def load_samples(degraded_root: str, vqa_version: str, sample_size: int = None) -> List[Dict]:
    print(f"📂 加载样本: {degraded_root}")

    vqa_field = "vqa_questions_v2" if vqa_version == "v2" else "vqa_questions"
    samples = []

    folders = sorted([d for d in os.listdir(degraded_root)
                      if os.path.isdir(os.path.join(degraded_root, d))])

    for img_id in tqdm(folders, desc="扫描", leave=False):
        meta_path = os.path.join(degraded_root, img_id, "metadata.json")
        if not os.path.exists(meta_path):
            continue
        try:
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
        except Exception:
            continue

        for record in metadata:
            if record.get("status") != "success":
                continue

            task3 = record.get("eval_gt", {}).get("task_3_evaluate", {})
            vqa_questions = task3.get(vqa_field, [])
            if not vqa_questions:
                continue

            orig_path = record.get("original_image", "")
            deg_path  = record.get("degraded_image", "")

            if not os.path.isabs(orig_path):
                orig_path = os.path.join(degraded_root, img_id, orig_path)
            if not os.path.isabs(deg_path):
                deg_path = os.path.join(degraded_root, img_id, deg_path)

            if not os.path.exists(orig_path) or not os.path.exists(deg_path):
                continue

            samples.append({
                "img_id": img_id,
                "sample_id": record["id"],
                "original_path": orig_path,
                "degraded_path": deg_path,
                "operation_type": record.get("operation_type", "UNKNOWN"),
                "vqa_questions": vqa_questions,
            })

            if sample_size and len(samples) >= sample_size:
                break

        if sample_size and len(samples) >= sample_size:
            break

    print(f"   找到 {len(samples)} 个样本")
    return samples


# ──────────────────────────────────────────────
# 批量推理（分 chunk，懒加载图像，即时释放）
# ──────────────────────────────────────────────
def _parse_answer(response: str) -> Tuple[str, dict]:
    """解析 VLM 响应，返回 (pred_answer, parsed_dict)"""
    try:
        parsed = safe_json_parse(response) or {}
    except Exception:
        parsed = {}
    pred = str(parsed.get("answer", "")).strip().upper()
    if not pred:
        m = re.search(r'\b([A-D])\b', response, re.I)
        if m:
            pred = m.group(1).upper()
    return pred, parsed


def evaluate_images_chunked(
    chat_backend,
    samples: List[Dict],
    image_key: str,       # "original_path" 或 "degraded_path"
    image_type: str,      # 日志用
    chunk_size: int = 16,
) -> List[List[Dict]]:
    """
    分 chunk 推理，每 chunk 结束后立即释放图像对象 + 清理 GPU 缓存。
    返回与 samples 等长的结果列表，每项是该样本的逐题结果。
    """
    print(f"\n📊 评估 {image_type} 图像（chunk_size={chunk_size}）...")

    # 展平所有 (sample_idx, qa_idx) 任务
    flat_tasks: List[Tuple[int, int]] = [
        (s_idx, q_idx)
        for s_idx, sample in enumerate(samples)
        for q_idx in range(len(sample["vqa_questions"]))
    ]
    total = len(flat_tasks)
    n_chunks = (total + chunk_size - 1) // chunk_size
    print(f"   共 {total} 个推理任务，分 {n_chunks} 个 chunk")

    # 结果容器
    all_results: List[List[Dict]] = [[] for _ in samples]

    for chunk_start in tqdm(range(0, total, chunk_size), desc=f"  {image_type}"):
        chunk = flat_tasks[chunk_start: chunk_start + chunk_size]

        chunk_prompts: List[str]       = []
        chunk_images:  List[List]      = []
        chunk_meta:    List[Tuple]     = []  # (s_idx, q_idx, gt, question_text)

        for s_idx, q_idx in chunk:
            sample   = samples[s_idx]
            qa       = sample["vqa_questions"][q_idx]
            question = qa.get("question", "")
            options  = qa.get("options", {})
            gt       = qa.get("correct_option_key", "").strip().upper()

            if not question or not gt:
                continue

            try:
                img = Image.open(sample[image_key]).convert("RGB")
            except Exception as e:
                print(f"   ⚠️ 图像加载失败 [{sample[image_key]}]: {e}")
                continue

            chunk_prompts.append(build_prompt(question, options))
            chunk_images.append([img])
            chunk_meta.append((s_idx, q_idx, gt, question))

        if not chunk_prompts:
            continue

        # 推理
        try:
            responses = chat_backend.generate_batch(
                prompts=chunk_prompts,
                images_list=chunk_images,
                temperature=0.0,
                max_tokens=300,
            )
        except Exception as e:
            print(f"   ❌ chunk 推理失败: {e}")
            responses = [""] * len(chunk_prompts)

        # 立即释放 PIL 对象，清理缓存
        for img_list in chunk_images:
            for img in img_list:
                img.close()
        del chunk_images
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        # 解析结果
        for i, (s_idx, q_idx, gt, question_text) in enumerate(chunk_meta):
            response = responses[i] if i < len(responses) else ""
            pred, parsed = _parse_answer(response)

            all_results[s_idx].append({
                "q_idx":              q_idx,
                "question":           question_text[:150],
                "gt_answer":          gt,
                "pred_answer":        pred,
                "is_correct":         (pred == gt) if pred else False,
                "visual_evidence":    parsed.get("visual_evidence", ""),
                "consistency_status": parsed.get("consistency_status", ""),
                "reasoning":          parsed.get("reasoning", ""),
                "raw_response":       response[:300],
            })

    print(f"   ✅ {image_type} 评估完成")
    return all_results


# ──────────────────────────────────────────────
# 统计计算
# ──────────────────────────────────────────────
def compute_statistics(
    samples: List[Dict],
    original_results: List[List[Dict]],
    degraded_results: List[List[Dict]],
) -> Dict:
    """生成三类结果：summary / per_sample / by_operation"""

    def new_op_stat():
        return {"total": 0, "correct": 0, "accuracy": 0.0, "samples": []}

    orig_by_op: Dict[str, Dict] = defaultdict(new_op_stat)
    deg_by_op:  Dict[str, Dict] = defaultdict(new_op_stat)

    orig_total = orig_correct = 0
    deg_total  = deg_correct  = 0

    per_sample = []

    for i, sample in enumerate(samples):
        op       = sample["operation_type"]
        orig_res = original_results[i]
        deg_res  = degraded_results[i]

        # 原图题目级统计
        for r in orig_res:
            orig_total += 1
            orig_by_op[op]["total"] += 1
            if r["is_correct"]:
                orig_correct += 1
                orig_by_op[op]["correct"] += 1

        # 退化图题目级统计
        for r in deg_res:
            deg_total += 1
            deg_by_op[op]["total"] += 1
            if r["is_correct"]:
                deg_correct += 1
                deg_by_op[op]["correct"] += 1

        orig_acc = (sum(r["is_correct"] for r in orig_res) / len(orig_res)) if orig_res else None
        deg_acc  = (sum(r["is_correct"] for r in deg_res)  / len(deg_res))  if deg_res  else None

        entry = {
            "sample_id":          sample["sample_id"],
            "img_id":             sample["img_id"],
            "operation_type":     op,
            "original_path":      sample["original_path"],
            "degraded_path":      sample["degraded_path"],
            "original_accuracy":  orig_acc,
            "degraded_accuracy":  deg_acc,
            "accuracy_drop":      (orig_acc - deg_acc) if (orig_acc is not None and deg_acc is not None) else None,
            "original_results":   orig_res,
            "degraded_results":   deg_res,
        }
        per_sample.append(entry)
        orig_by_op[op]["samples"].append({"sample_id": sample["sample_id"],
                                          "accuracy": orig_acc})
        deg_by_op[op]["samples"].append({"sample_id": sample["sample_id"],
                                         "accuracy": deg_acc})

    # 准确率
    orig_acc_global = orig_correct / orig_total if orig_total else 0.0
    deg_acc_global  = deg_correct  / deg_total  if deg_total  else 0.0

    for stats in orig_by_op.values():
        stats["accuracy"] = stats["correct"] / stats["total"] if stats["total"] else 0.0
    for stats in deg_by_op.values():
        stats["accuracy"] = stats["correct"] / stats["total"] if stats["total"] else 0.0

    # 有效对比对（原图对 且 退化图错）
    valid_pairs = sum(
        1 for d in per_sample
        if d["original_accuracy"] is not None
        and d["degraded_accuracy"] is not None
        and d["original_accuracy"] >= 0.5
        and d["degraded_accuracy"] < 0.5
    )

    summary = {
        "total_samples":           len(samples),
        "total_questions_original": orig_total,
        "total_questions_degraded": deg_total,
        "original_correct":        orig_correct,
        "degraded_correct":        deg_correct,
        "original_accuracy":       orig_acc_global,
        "degraded_accuracy":       deg_acc_global,
        "accuracy_drop":           orig_acc_global - deg_acc_global,
        "valid_vqa_pairs":         valid_pairs,
        "validity_rate":           valid_pairs / len(samples) if samples else 0.0,
    }

    by_operation = {
        op: {
            "original": dict(orig_by_op[op]),
            "degraded":  dict(deg_by_op[op]),
            "accuracy_drop": orig_by_op[op]["accuracy"] - deg_by_op[op]["accuracy"],
        }
        for op in sorted(set(list(orig_by_op.keys()) + list(deg_by_op.keys())))
    }

    return {
        "summary":      summary,
        "by_operation": by_operation,
        "per_sample":   per_sample,
    }


# ──────────────────────────────────────────────
# 报告打印
# ──────────────────────────────────────────────
def print_report(results: Dict, vqa_version: str) -> None:
    s  = results["summary"]
    by_op = results["by_operation"]

    print("\n" + "=" * 70)
    print(f"📊 VQA {vqa_version.upper()} 有效性验证报告")
    print("=" * 70)

    print("\n【总体结果】")
    print(f"  样本数:       {s['total_samples']}")
    print(f"  原图准确率:   {s['original_accuracy']:.2%}  ({s['original_correct']}/{s['total_questions_original']})")
    print(f"  退化图准确率: {s['degraded_accuracy']:.2%}  ({s['degraded_correct']}/{s['total_questions_degraded']})")
    print(f"  准确率降幅:   {s['accuracy_drop']:.2%}")
    print(f"  有效对比对:   {s['valid_vqa_pairs']} / {s['total_samples']}  "
          f"(有效率 {s['validity_rate']:.2%}，原图对+退化图错)")

    print("\n【有效性评估】")
    if s["original_accuracy"] < 0.80:
        print(f"  ⚠️  原图准确率偏低 ({s['original_accuracy']:.2%})，问题设计可能有问题")
    else:
        print(f"  ✅ 原图准确率正常 ({s['original_accuracy']:.2%})")

    if s["degraded_accuracy"] > 0.60:
        print(f"  ❌ 退化图准确率过高 ({s['degraded_accuracy']:.2%})，问题未有效依赖被修改元素")
    elif s["degraded_accuracy"] > 0.40:
        print(f"  ⚠️  退化图准确率偏高 ({s['degraded_accuracy']:.2%})，区分度不够强")
    else:
        print(f"  ✅ 退化图准确率合理 ({s['degraded_accuracy']:.2%})")

    print("\n【按退化类型统计】")
    print(f"  {'类型':<12} {'原图准确率':<22} {'退化图准确率':<22} {'降幅':<10}")
    print("  " + "-" * 68)
    for op, stat in by_op.items():
        o = stat["original"]
        d = stat["degraded"]
        print(f"  {op:<12} {o['accuracy']:.2%} (n={o['total']:<4}) "
              f"{d['accuracy']:.2%} (n={d['total']:<4}) {stat['accuracy_drop']:>+.2%}")

    # Top-5 最差样本
    worst = sorted(
        [s for s in results["per_sample"] if s["degraded_accuracy"] is not None],
        key=lambda x: x["degraded_accuracy"],
        reverse=True,
    )[:5]
    if worst:
        print("\n【退化图准确率最高的 5 条（问题可能无效）】")
        for w in worst:
            print(f"  {w['sample_id']:<28} op={w['operation_type']:<8} "
                  f"orig={w['original_accuracy']:.0%}  deg={w['degraded_accuracy']:.0%}")

    print("=" * 70 + "\n")


# ──────────────────────────────────────────────
# 保存结果（独立新文件，不修改 metadata.json）
# ──────────────────────────────────────────────
def save_results(results: Dict, output_dir: str, vqa_version: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    # summary.json
    summary_path = os.path.join(output_dir, f"summary_{vqa_version}.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results["summary"], f, indent=2, ensure_ascii=False)
    print(f"  📄 summary      → {summary_path}")

    # by_operation.json（去掉 samples 列表，只保留统计数字）
    by_op_slim = {}
    for op, stat in results["by_operation"].items():
        by_op_slim[op] = {
            "original": {k: v for k, v in stat["original"].items() if k != "samples"},
            "degraded":  {k: v for k, v in stat["degraded"].items()  if k != "samples"},
            "accuracy_drop": stat["accuracy_drop"],
        }
    by_op_path = os.path.join(output_dir, f"by_operation_{vqa_version}.json")
    with open(by_op_path, 'w', encoding='utf-8') as f:
        json.dump(by_op_slim, f, indent=2, ensure_ascii=False)
    print(f"  📄 by_operation → {by_op_path}")

    # per_sample.json（包含每条样本的逐题结果）
    per_sample_path = os.path.join(output_dir, f"per_sample_{vqa_version}.json")
    with open(per_sample_path, 'w', encoding='utf-8') as f:
        json.dump(results["per_sample"], f, indent=2, ensure_ascii=False)
    print(f"  📄 per_sample   → {per_sample_path}")


# ──────────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="VQA有效性验证（显存安全版）")
    parser.add_argument("--config", type=str,
                        default="/mnt/shared-storage-user/liwenzhe/SCI-QEdit/scripts/builde_dataset/build_dataset.json")
    parser.add_argument("--vqa-version", type=str, default="v1", choices=["v1", "v2"])
    parser.add_argument("--sample-size", type=int, default=None, help="测试样本数，不填则全量")
    parser.add_argument("--chunk-size", type=int, default=16,
                        help="每批推理的图像数（显存不足时调小）")
    parser.add_argument("--output-dir", type=str,
                        default="outputs/vqa_eval",
                        help="结果输出目录（会生成 summary/by_operation/per_sample 三个 JSON）")
    args = parser.parse_args()

    print("=" * 70)
    print("🔧 VQA有效性验证（显存安全版）")
    print("=" * 70)
    print(f"配置:       {args.config}")
    print(f"VQA版本:    {args.vqa_version}")
    print(f"样本数:     {args.sample_size or '全量'}")
    print(f"chunk_size: {args.chunk_size}")
    print(f"输出目录:   {args.output_dir}")
    print("=" * 70)

    load_config_from_file(args.config)
    degraded_root = CONFIG["paths"].get("degraded_root") or CONFIG["paths"]["output_root"]

    samples = load_samples(degraded_root, args.vqa_version, args.sample_size)
    if not samples:
        print("❌ 未找到样本")
        return

    print("\n📦 初始化 VLM Backend ...")
    chat_backend = get_chat_backend()

    original_results = evaluate_images_chunked(
        chat_backend, samples, "original_path", "原图", args.chunk_size
    )
    degraded_results = evaluate_images_chunked(
        chat_backend, samples, "degraded_path", "退化图", args.chunk_size
    )

    results = compute_statistics(samples, original_results, degraded_results)

    print_report(results, args.vqa_version)

    print("\n💾 保存结果文件 ...")
    save_results(results, args.output_dir, args.vqa_version)

    # 返回状态码
    orig_acc = results["summary"]["original_accuracy"]
    deg_acc  = results["summary"]["degraded_accuracy"]
    sys.exit(0 if orig_acc >= 0.80 and deg_acc <= 0.60 else 1)


if __name__ == "__main__":
    main()

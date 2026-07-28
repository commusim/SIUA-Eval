#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Agent 3: IUA 三任务评估框架（所有评估逻辑集中于此）

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
P  感知可用 (Perception-Usable)
   - P_pred_true_rate : pred.found==True 的占比（模型检出率）
   - P_text           : LLM/CLIP/overlap 评分，衡量预测描述
                        与 GT 描述在"描述同一件事"上的程度（连续 0~1）

I  修复可用 (Instruction-Usable)
   - I_pred_true_rate : pred.can_instruct==True 的占比
   - I_text           : LLM/CLIP/overlap 评分，衡量预测指令
                        与 GT 指令描述同一操作的程度（连续 0~1）

E  执行可用 (Execution-Usable)   ── 双分支（gt / pred 指令）
   - E_{src}_full  : LLM-as-Judge（原图 + 退化图 + 修复图）
   - E_{src}_novqa : VQA 准确率（仅修复图）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

文本相似度（--text-metric）：
  clip    : CLIP 文本编码器余弦相似度（默认，无需额外 LLM）
  overlap : Token Jaccard 相似度（最快，无需任何模型）
  llm     : LLM-as-Judge（最慢，精度最高）
            prompt 专门评估"预测文本与参考文本是否描述同一件事"

Binary ACC 说明：
  GT binary 来自 metadata.eval_gt：
    P  → task_1_diagnose 字段存在且非空 → GT=True（图像确实有错误）
    I  → task_2_instruct.expected_instruction 非空 → GT=True
  ACC = mean(pred_binary == gt_binary)
  同时保留 binary_pass_rate（pred=True 的比率）供参考。

Null 处理：
  GT binary 无法确定 → 该样本 ACC 跳过（不计入均值）
  任意一方文本为 null → 该样本文本分数跳过（不计入均值）

使用示例：
  python agent_3_evaluate.py --tasks P I E
  python agent_3_evaluate.py --tasks P I --text-metric llm
  python agent_3_evaluate.py --tasks E --e-sources gt pred --e-refs full novqa
  python agent_3_evaluate.py --tasks P --force
"""

import os, json, re, gc, copy, time, argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from configs.default_config import CONFIG
from models.factory import get_chat_backend

# ─────────────────────────── 基本配置 ───────────────────────────

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    torch.cuda.set_device(0)

MC     = CONFIG.get("model_config", {})
CLIP_PATH    = MC.get("clip_model",
    "/mnt/shared-storage-user/liwenzhe/my_model/clip-vit-large-patch14")

STOP_WORDS = {"the","a","an","in","of","at","to","and","is","are",
              "for","on","with","by","from","that","this","it","its","be"}


# ═══════════════════════════════════════════════════════════════
#  工具函数
# ═══════════════════════════════════════════════════════════════

def _parse_json(text: str) -> Optional[Dict]:
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = "\n".join(l for l in t.split("\n") if not l.strip().startswith("```")).strip()
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r'\{.*\}', t, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return None


def _save(path: str, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(data, open(path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)


def _clear_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.empty_cache(); gc.collect(); time.sleep(0.3)


# ═══════════════════════════════════════════════════════════════
#  文本相似度（可插拔）
# ═══════════════════════════════════════════════════════════════

class TextSim:
    """
    可插拔文本相似度计算器。
    method: "clip" | "overlap" | "llm"
    score() 返回 0~1 的连续 float，衡量"预测文本与参考文本描述同一件事的程度"。
    任意一方为 None/空串 → 返回 None（表示跳过）。
    """

    def __init__(self, method: str = "clip", llm_backend=None):
        self.method      = method
        self.llm_backend = llm_backend
        self._clip_model = None
        self._clip_proc  = None

    def _load_clip(self):
        if self._clip_model is None:
            _clear_gpu()
            print("   ⏳ 加载 CLIP 文本编码器...")
            self._clip_model = CLIPModel.from_pretrained(CLIP_PATH).to(DEVICE).eval()
            self._clip_proc  = CLIPProcessor.from_pretrained(CLIP_PATH)
            print("   ✅ CLIP 加载完成")

    def unload_clip(self):
        if self._clip_model is not None:
            self._clip_model = self._clip_model.to('cpu')
            del self._clip_model, self._clip_proc
            self._clip_model = self._clip_proc = None
            _clear_gpu()

    # ── 批量接口（减少推理次数）──
    def score_batch(self, pairs: List[tuple]) -> List[Optional[float]]:
        """
        pairs: [(gt_text, pred_text), ...]
        返回长度相同的连续分数列表（0~1），null 输入对应 None。
        分数含义：预测文本与参考文本描述同一件事的程度。
        """
        valid_idx, valid_pairs = [], []
        for i, (a, b) in enumerate(pairs):
            if a and b:
                valid_idx.append(i)
                valid_pairs.append((a, b))

        results = [None] * len(pairs)
        if not valid_pairs:
            return results

        if self.method == "overlap":
            for i, (a, b) in zip(valid_idx, valid_pairs):
                results[i] = self._overlap(a, b)
        elif self.method == "clip":
            self._load_clip()
            scores = self._clip_batch(valid_pairs)
            for i, s in zip(valid_idx, scores):
                results[i] = s
        elif self.method == "llm":
            scores = self._llm_batch(valid_pairs)
            for i, s in zip(valid_idx, scores):
                results[i] = s
        return results

    # ── overlap ──
    def _overlap(self, a: str, b: str) -> float:
        wa = set(a.lower().split()) - STOP_WORDS
        wb = set(b.lower().split()) - STOP_WORDS
        if not wa or not wb:
            return 0.0
        return len(wa & wb) / len(wa | wb)

    # ── CLIP 文本余弦相似度（批量）──
    def _clip_batch(self, pairs: List[tuple]) -> List[float]:
        texts = [t for pair in pairs for t in pair]   # 展平
        inp   = self._clip_proc(
            text=texts, return_tensors="pt",
            padding=True, truncation=True, max_length=77
        ).to(DEVICE)
        with torch.no_grad():
            feats = self._clip_model.get_text_features(**inp)
            feats = feats.pooler_output
            feats = F.normalize(feats, dim=-1)

        scores = []
        for i in range(len(pairs)):
            sim = float(feats[i*2] @ feats[i*2+1])
            # CLIP 余弦值范围约 [-1, 1]，线性映射到 [0, 1]
            scores.append((sim + 1.0) / 2.0)
        return scores

    # ── LLM-as-Judge（批量）──
    # 专门评估预测文本与参考文本描述同一件事的程度，返回连续分数
    LLM_PROMPT = (
        "You are evaluating the quality of a predicted scientific image description.\n"
        "Reference (ground truth): {a}\n"
        "Prediction: {b}\n\n"
        "Score how well the prediction describes the SAME error or operation as the reference (0.0-1.0):\n"
        "  1.0 = Same error type, same location, same details — essentially identical in meaning\n"
        "  0.7 = Same error type and approximate location, minor detail differences\n"
        "  0.4 = Correct general category but wrong specific details or location\n"
        "  0.1 = Vaguely related, mostly different content\n"
        "  0.0 = Completely different, or prediction has no error detected\n"
        "Respond ONLY with JSON: {{\"score\": 0.X}}"
    )

    def _llm_batch(self, pairs: List[tuple]) -> List[float]:
        if self.llm_backend is None:
            return [0.0] * len(pairs)
        # pairs: (gt, pred) 顺序
        prompts = [self.LLM_PROMPT.format(a=a, b=b) for a, b in pairs]
        resps   = self.llm_backend.generate_batch(prompts, [[]] * len(prompts))
        scores  = []
        for r in resps:
            parsed = _parse_json(r)
            scores.append(float(parsed.get("score", 0.0)) if parsed else 0.0)
        return scores


# ═══════════════════════════════════════════════════════════════
#  数据加载
# ═══════════════════════════════════════════════════════════════

def load_metadata(degraded_root: str, advanced_only: bool = False) -> Dict:
    """sample_id → metadata record（含 eval_gt）
    兼容一层（benchmark/image_dataset）和两层（benchmark_annotated）目录结构。
    advanced_only=True 时只加载 advanced_* 分组的样本。
    """
    result = {}
    for meta_path in sorted(Path(degraded_root).glob("**/metadata.json")):
        if advanced_only:
            group = meta_path.parent.parent.name
            if not group.startswith("advanced"):
                continue
        try:
            for entry in json.load(open(meta_path)):
                if entry.get("status") == "success":
                    result[entry["id"]] = entry
        except Exception:
            pass
    return result


def load_diagnose(output_base: str) -> Dict:
    """sample_id → {found, error_description}
    递归扫描，兼容 {img_id}/ 和 {group}/{img_id}/ 两种目录结构。
    """
    result = {}
    for f in sorted(Path(output_base).glob("**/diagnose.json")):
        try:
            for r in json.load(open(f)):
                result[r["sample_id"]] = r
        except Exception:
            pass
    return result


def load_instruct(output_base: str, source: str) -> Dict:
    """sample_id → {can_instruct, instruction}
    递归扫描，兼容 {img_id}/ 和 {group}/{img_id}/ 两种目录结构。
    """
    result = {}
    for f in sorted(Path(output_base).glob(f"**/instruct_from_{source}.json")):
        try:
            for r in json.load(open(f)):
                result[r["sample_id"]] = r
        except Exception:
            pass
    return result


def find_restored(restored_root: str, sample_id: str) -> Optional[str]:
    """在 restored_root 下递归查找 {sample_id}_restored.png。
    pred: restored_root = improve_root/{vl_model}/{edit_model}/
    gt:   restored_root = improve_root/gt/{edit_model}/
    """
    base = Path(restored_root)
    if not base.exists():
        return None
    matches = list(base.glob(f"**/{sample_id}_restored.png"))
    return str(matches[0]) if matches else None


# ═══════════════════════════════════════════════════════════════
#  P 任务：感知可用
# ═══════════════════════════════════════════════════════════════

def evaluate_P(metadata: Dict, diagnose: Dict,
               text_sim: TextSim, out_path: str, force: bool) -> Dict:
    """
    全样本评估（分母 = len(metadata)）。
    Binary ACC : GT_found vs Pred_found 匹配率（GT_found=None 的样本跳过）。
    Text       : GT_found=True AND Pred_found=True → 正常计算；其余 → 0。
    不在 diagnose 中的样本视为 pred_found=False。
    """
    if not force and os.path.exists(out_path):
        print("   [P] 已有结果，跳过（--force 重跑）")
        return json.load(open(out_path))

    total = len(metadata)
    print(f"\n[P] 感知可用评估  total={total}  diagnose={len(diagnose)}")

    details: Dict[str, Dict] = {}
    text_pairs = []   # (sid, gt_desc, pred_desc)

    for sid in sorted(metadata.keys()):
        meta     = metadata[sid]
        pred_rec = diagnose.get(sid)
        gt_diag  = meta.get("eval_gt", {}).get("task_1_diagnose", {})

        pred_found = bool(pred_rec.get("found", False)) if pred_rec else False
        gt_found   = meta.get("eval_gt", {}).get("_human_has_error", None)
        gt_desc    = gt_diag.get("error_description") if gt_diag else None
        pred_desc  = pred_rec.get("error_description") if pred_rec else None

        # gt=True：pred=True 正常算文本，pred=False 记 0；gt=False/None：跳过（text=None）
        if gt_found is True:
            if pred_found and pred_desc and gt_desc:
                text_pairs.append((sid, gt_desc, pred_desc))
                text_val = None       # 批量计算后填入
            else:
                text_val = 0.0        # pred 未检出或缺描述 → 0
        else:
            text_val = None           # gt=False/None，不纳入文本均值

        details[sid] = {
            "pred":    pred_found,
            "gt":      gt_found,
            "correct": (pred_found == gt_found) if gt_found is not None else None,
            "text":    text_val,
        }

    # 批量计算有效文本对
    gt_true_n = sum(1 for v in details.values() if v["gt"] is True)
    n_zero    = gt_true_n - len(text_pairs)
    if text_pairs:
        print(f"   P_text: gt=True 共 {gt_true_n} 条，计算 {len(text_pairs)} 对 + {n_zero} 零分"
              f" (method={text_sim.method})...")
        sids, a_list, b_list = zip(*text_pairs)
        scores = text_sim.score_batch(list(zip(a_list, b_list)))
        for sid, score in zip(sids, scores):
            details[sid]["text"] = score

    # 汇总（text_vals 仅含 gt=True 的样本：有效对或 0；gt=False 已被排除）
    pred_vals    = [v["pred"]    for v in details.values()]
    gt_vals      = [v["gt"]      for v in details.values() if v["gt"] is not None]
    correct_vals = [v["correct"] for v in details.values() if v["correct"] is not None]
    text_vals    = [v["text"]    for v in details.values() if v["text"] is not None]

    summary = {
        "total":           total,
        "gt_true_count":   sum(gt_vals),
        "gt_true_rate":    float(np.mean(gt_vals))   if gt_vals   else None,
        "pred_true_count": sum(pred_vals),
        "pred_true_rate":  float(np.mean(pred_vals)) if pred_vals else 0.0,
        "binary_acc":      float(np.mean(correct_vals)) if correct_vals else None,
        "binary_acc_n":    len(correct_vals),
        "text_gt_true_n":  len(text_vals),          # gt=True 的样本数（文本分母）
        "text_both_true":  len(text_pairs),          # 其中 pred 也正确的数量
        "avg_text_score":  float(np.mean(text_vals)) if text_vals else None,
        "text_metric":     text_sim.method,
    }
    result = {"summary": summary, "details": details}
    _save(out_path, result)

    acc_s  = f"{summary['binary_acc']:.1%}"      if summary["binary_acc"]     is not None else "N/A"
    text_s = f"{summary['avg_text_score']:.3f}"  if summary["avg_text_score"] is not None else "N/A"
    print(f"   ✅ P  total={total}  gt_true={summary['gt_true_count']}"
          f"  pred_true={summary['pred_true_rate']:.1%}"
          f"  binary_acc={acc_s}  avg_text={text_s}({text_sim.method})"
          f"  [text_denom={len(text_vals)}, both_true={len(text_pairs)}]")
    return result


# ═══════════════════════════════════════════════════════════════
#  I 任务：修复可用
# ═══════════════════════════════════════════════════════════════

def evaluate_I(metadata: Dict, instruct: Dict,
               text_sim: TextSim,
               out_path: str, force: bool,
               source: str = "pred") -> Dict:
    """
    全样本评估（分母 = len(metadata)）。
    Binary ACC : GT_can vs Pred_can 匹配率（GT_can=None 的样本跳过）。
    Text       : GT_can=True AND Pred_can=True → 正常计算；其余 → 0。
    Cascade    : Pred_found=False 的样本不在 instruct 中 → pred_can=False（自然级联）。
    """
    if not force and os.path.exists(out_path):
        print(f"   [I_{source}] 已有结果，跳过（--force 重跑）")
        return json.load(open(out_path))

    total = len(metadata)
    print(f"\n[I_{source}] 修复可用评估  total={total}  instruct={len(instruct)}")

    details: Dict[str, Dict] = {}
    text_pairs = []   # (sid, gt_inst, pred_inst)

    for sid in sorted(metadata.keys()):
        meta     = metadata[sid]
        rec      = instruct.get(sid)
        gt_inst  = (meta.get("eval_gt", {})
                        .get("task_2_instruct", {})
                        .get("expected_instruction"))
        gt_can   = meta.get("eval_gt", {}).get("_human_instruction_inferable", None)

        pred_can  = bool(rec.get("can_instruct", False)) if rec else False
        pred_inst = rec.get("instruction") if rec else None

        # gt=True：pred=True 正常算文本，pred=False 记 0；gt=False/None：跳过（text=None）
        if gt_can is True:
            if pred_can and pred_inst and gt_inst:
                text_pairs.append((sid, gt_inst, pred_inst))
                text_val = None       # 批量计算后填入
            else:
                text_val = 0.0        # pred 未能生成指令 → 0
        else:
            text_val = None           # gt=False/None，不纳入文本均值

        details[sid] = {
            "pred":    pred_can,
            "gt":      gt_can,
            "correct": (pred_can == gt_can) if gt_can is not None else None,
            "text":    text_val,
        }

    # 批量计算有效文本对
    gt_true_n = sum(1 for v in details.values() if v["gt"] is True)
    n_zero    = gt_true_n - len(text_pairs)
    if text_pairs:
        print(f"   I_text: gt=True 共 {gt_true_n} 条，计算 {len(text_pairs)} 对 + {n_zero} 零分"
              f" (method={text_sim.method})...")
        sids, a_list, b_list = zip(*text_pairs)
        scores = text_sim.score_batch(list(zip(a_list, b_list)))
        for sid, score in zip(sids, scores):
            details[sid]["text"] = score

    # 汇总（text_vals 包含全部 total 条，含 0）
    pred_vals    = [v["pred"]    for v in details.values()]
    gt_vals      = [v["gt"]      for v in details.values() if v["gt"] is not None]
    correct_vals = [v["correct"] for v in details.values() if v["correct"] is not None]
    text_vals    = [v["text"]    for v in details.values() if v["text"] is not None]

    summary = {
        "total":           total,
        "gt_true_count":   sum(gt_vals),
        "gt_true_rate":    float(np.mean(gt_vals))   if gt_vals   else None,
        "pred_true_count": sum(pred_vals),
        "pred_true_rate":  float(np.mean(pred_vals)) if pred_vals else 0.0,
        "binary_acc":      float(np.mean(correct_vals)) if correct_vals else None,
        "binary_acc_n":    len(correct_vals),
        "text_gt_true_n":  len(text_vals),          # gt=True 的样本数（文本分母）
        "text_both_true":  len(text_pairs),          # 其中 pred 也正确的数量
        "avg_text_score":  float(np.mean(text_vals)) if text_vals else None,
        "text_metric":     text_sim.method,
    }
    result = {"summary": summary, "details": details}
    _save(out_path, result)

    acc_s  = f"{summary['binary_acc']:.1%}"      if summary["binary_acc"]     is not None else "N/A"
    text_s = f"{summary['avg_text_score']:.3f}"  if summary["avg_text_score"] is not None else "N/A"
    print(f"   ✅ I({source})  total={total}  gt_true={summary['gt_true_count']}"
          f"  pred_true={summary['pred_true_rate']:.1%}"
          f"  binary_acc={acc_s}  avg_text={text_s}({text_sim.method})"
          f"  [text_denom={len(text_vals)}, both_true={len(text_pairs)}]")
    return result


# ═══════════════════════════════════════════════════════════════
#  E 任务：执行可用
# ═══════════════════════════════════════════════════════════════

E_FULL_PROMPT = (
    "Three images: Image1=ORIGINAL, Image2=DEGRADED, Image3=RESTORED.\n"
    "Expected fix: {instruction}\n\n"
    "Did Image3 successfully fix the error present in Image2 compared to Image1?\n"
    "Score 0.0-1.0 (1.0=perfect restoration, 0.0=no change or worse).\n"
    "JSON only: {{\"score\": 0.X, \"fixed\": true/false}}"
)

VQA_PROMPT = (
    "Based STRICTLY on visual evidence in this image, answer:\n"
    "Question: {question}\n{options}\n"
    "Respond with ONLY the letter (A/B/C/D)."
)


def evaluate_E_full(metadata: Dict, restored_root: str, inst_source: str,
                    backend, out_path: str, force: bool) -> Dict:
    if not force and os.path.exists(out_path):
        print(f"   [E_{inst_source}_full] 已有结果，跳过")
        return json.load(open(out_path))

    print(f"\n[E_{inst_source}_full] 执行评估 - 有参考 LLM-as-Judge...")

    tasks = []
    for sid, meta in metadata.items():
        restored = find_restored(restored_root, sid)
        if not restored:
            continue
        orig_img = meta.get("original_image", "")
        deg_img  = meta.get("degraded_image", "")
        if not os.path.exists(orig_img) or not os.path.exists(deg_img):
            continue
        gt_inst = (meta.get("eval_gt", {})
                       .get("task_2_instruct", {})
                       .get("expected_instruction", ""))
        tasks.append({"sid": sid, "orig": orig_img, "deg": deg_img,
                      "rest": restored, "gt_inst": gt_inst})

    if not tasks:
        print(f"   ⚠ 未找到修复图像（{inst_source}）")
        return {}

    print(f"   共 {len(tasks)} 个样本...")
    prompts     = [E_FULL_PROMPT.format(instruction=t["gt_inst"]) for t in tasks]
    images_list = [[t["orig"], t["deg"], t["rest"]] for t in tasks]
    resps       = backend.generate_batch(prompts, images_list)

    details = {}
    for task, resp in zip(tasks, resps):
        parsed = _parse_json(resp)
        details[task["sid"]] = {
            "score": float(parsed.get("score", 0.0)) if parsed else 0.0,
            "fixed": bool(parsed.get("fixed"))       if parsed else False,
        }

    scores  = [v["score"] for v in details.values()]
    summary = {
        "source":       inst_source,
        "total":        len(details),
        "avg_score":    float(np.mean(scores)) if scores else 0.0,
        "fixed_rate":   sum(v["fixed"] for v in details.values()) / len(details) if details else 0.0,
    }
    result = {"summary": summary, "details": details}
    _save(out_path, result)
    print(f"   ✅ avg_score={summary['avg_score']:.3f}  fixed_rate={summary['fixed_rate']:.1%}")
    return result


def evaluate_E_novqa(metadata: Dict, restored_root: str, inst_source: str,
                     backend, out_path: str, force: bool) -> Dict:
    if not force and os.path.exists(out_path):
        print(f"   [E_{inst_source}_novqa] 已有结果，跳过")
        return json.load(open(out_path))

    print(f"\n[E_{inst_source}_novqa] 执行评估 - 无参考 VQA...")

    vqa_tasks = []
    for sid, meta in metadata.items():
        restored = find_restored(restored_root, sid)
        if not restored:
            continue
        questions = (meta.get("eval_gt", {})
                         .get("task_3_evaluate", {})
                         .get("vqa_questions", []))
        if not questions:
            continue
        for q_idx, q in enumerate(questions):
            opts = "\n".join(f"  {k}: {v}" for k, v in q["options"].items())
            vqa_tasks.append({
                "sid":      sid,
                "q_idx":    q_idx,
                "restored": restored,
                "prompt":   VQA_PROMPT.format(question=q["question"], options=opts),
                "gt":       q["correct_option_key"],
            })

    if not vqa_tasks:
        print(f"   ⚠ 无 VQA 样本（{inst_source}）")
        return {}

    print(f"   共 {len(vqa_tasks)} 个 VQA 问题...")
    prompts     = [t["prompt"] for t in vqa_tasks]
    images_list = [[t["restored"]] for t in vqa_tasks]
    resps       = backend.generate_batch(prompts, images_list)

    # 按样本聚合
    by_sample: Dict[str, Dict] = defaultdict(lambda: {"total": 0, "correct": 0, "qs": []})
    for task, resp in zip(vqa_tasks, resps):
        m    = re.search(r'\b([A-D])\b', (resp or "").strip().upper())
        pred = m.group(1) if m else "?"
        ok   = (pred == task["gt"])
        s    = by_sample[task["sid"]]
        s["total"]   += 1
        s["correct"] += int(ok)
        s["qs"].append({"q_idx": task["q_idx"], "gt": task["gt"], "pred": pred, "ok": ok})
    for sid in by_sample:
        t = by_sample[sid]["total"]
        c = by_sample[sid]["correct"]
        by_sample[sid]["accuracy"] = c / t if t else 0.0

    details = dict(by_sample)
    accs    = [v["accuracy"] for v in details.values()]
    summary = {
        "source":        inst_source,
        "total_samples": len(details),
        "total_questions": sum(v["total"] for v in details.values()),
        "avg_accuracy":  float(np.mean(accs)) if accs else 0.0,
    }
    result = {"summary": summary, "details": details}
    _save(out_path, result)
    print(f"   ✅ avg_accuracy={summary['avg_accuracy']:.1%}")
    return result


# ═══════════════════════════════════════════════════════════════
#  Backend 管理（懒加载 + 单例）
# ═══════════════════════════════════════════════════════════════

class _BackendMgr:
    def __init__(self):
        self._b = None
    def get(self):
        if self._b is None:
            _clear_gpu()
            cfg = copy.deepcopy(CONFIG)
            cfg["model_config"]["vl_model_name"] = (
                cfg["model_config"].get("eval_model_name") or
                cfg["model_config"]["vl_model_name"]
            )
            self._b = get_chat_backend(cfg)
        return self._b
    def release(self):
        if self._b is not None:
            if hasattr(self._b, "unload"):
                self._b.unload()
            del self._b
            self._b = None
            _clear_gpu()


# ═══════════════════════════════════════════════════════════════
#  汇总打印
# ═══════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════
#  细粒度分析工具
# ═══════════════════════════════════════════════════════════════

KNOWN_SUBJECTS = {"physics", "chemistry", "biology", "mathematics",
                  "engineering", "medicine", "computer_science", "other",
                  "earth_science"}


def _get_sample_attrs(meta: dict) -> dict:
    """从 metadata 提取分析维度：操作类型、难度、学科、数据集"""
    attrs = {
        "operation":  meta.get("operation_type", "UNKNOWN"),
        "difficulty": "unknown",
        "subject":    "unknown",
        "dataset":    "unknown",
    }
    # 从 degraded_image 路径提取 difficulty + subject
    # 格式: .../benchmark_annotated/{difficulty}_{subject}/{image_id}/xxx.png
    deg_img = meta.get("degraded_image", "")
    for part in Path(deg_img).parts:
        if "_" in part:
            first, rest = part.split("_", 1)
            if first in ("simple", "advanced") and rest in KNOWN_SUBJECTS:
                attrs["difficulty"] = first
                attrs["subject"]    = rest
                break
    # 从 id 提取数据集名称（非数字开头：BMMR、ScienceQA、GenExam 等）
    sample_id = meta.get("id", "")
    id_parts  = sample_id.split("_")
    if id_parts and not id_parts[0].isdigit():
        attrs["dataset"] = id_parts[0]
    return attrs


def _slice_details(details: dict, metadata: dict, dim: str) -> dict:
    """按指定维度分组 details，返回 {group_val: [detail_dict, ...]}"""
    groups: Dict[str, list] = defaultdict(list)
    for sid, d in details.items():
        val = _get_sample_attrs(metadata.get(sid, {})).get(dim, "unknown")
        groups[val].append(d)
    return dict(groups)


def _group_metrics(items: list) -> dict:
    """从 detail dict 列表自动检测类型并计算统计量"""
    if not items:
        return {}
    sample = items[0]
    stats  = {"n": len(items)}
    if "pred" in sample:                      # P / I 任务
        pv = [v["pred"]    for v in items]
        tv = [v["text"]    for v in items if v.get("text")    is not None]
        cv = [v["correct"] for v in items if v.get("correct") is not None]
        stats["pred_true_rate"] = float(np.mean(pv)) if pv else None
        stats["avg_text"]       = float(np.mean(tv)) if tv else None
        stats["binary_acc"]     = float(np.mean(cv)) if cv else None
    elif "score" in sample:                   # E_full 任务
        sv = [v["score"]     for v in items]
        fv = [int(v["fixed"]) for v in items]
        stats["avg_score"]  = float(np.mean(sv)) if sv else None
        stats["fixed_rate"] = float(np.mean(fv)) if fv else None
    elif "accuracy" in sample:                # E_novqa 任务
        av = [v["accuracy"] for v in items]
        stats["avg_accuracy"] = float(np.mean(av)) if av else None
    return stats


def _compute_breakdown(details: dict, metadata: dict) -> dict:
    """计算 operation/difficulty/subject/dataset 四维度分组统计"""
    breakdown = {}
    for dim in ("operation", "difficulty", "subject", "dataset"):
        grouped = _slice_details(details, metadata, dim)
        breakdown[dim] = {
            gv: _group_metrics(items)
            for gv, items in sorted(grouped.items())
        }
    return breakdown


def _fmt_metric(v, key: str) -> str:
    if v is None:
        return "N/A"
    pct_keys = ("rate", "acc", "accuracy", "fixed")
    if any(k in key for k in pct_keys):
        return f"{v:.1%}"
    return f"{v:.3f}"


def _print_breakdown(task_label: str, breakdown: dict, metric_keys: list):
    """打印细粒度分组分析表"""
    DIMS = [
        ("operation",  "操作类型"),
        ("difficulty", "难度"),
        ("subject",    "学科"),
        ("dataset",    "数据集"),
    ]
    for dim, dim_zh in DIMS:
        groups = breakdown.get(dim, {})
        if not groups:
            continue
        header = f"  ┌─ {task_label} [{dim_zh}] " + "─" * max(0, 46 - len(task_label) - len(dim_zh))
        print(header)
        col_header = "  │  " + f"{'分组':<22}" + f"{'n':>4}   " + "   ".join(
            f"{k:<16}" for k in metric_keys
        )
        print(col_header)
        # print("  │  " + "─" * (22 + 4 + 9 + 19 * len(metric_keys)))
        for gv, stats in groups.items():
            n    = stats.get("n", 0)
            vals = "   ".join(f"{_fmt_metric(stats.get(k), k):<16}" for k in metric_keys)
            print(f"  │  {gv:<22}{n:>4}   {vals}")
        print("  └" + "─" * 60)


# ═══════════════════════════════════════════════════════════════
#  样本对齐工具
# ═══════════════════════════════════════════════════════════════

def _aligned_metrics(details_a: Dict, details_b: Dict, label_a: str, label_b: str) -> Dict:
    """
    取两个 details dict 的交集样本，分别计算各自在交集上的指标。
    用于 I_pred vs I_gt、E_pred vs E_gt 的公平比较。
    返回包含 intersection_n、coverage_a、coverage_b 及各自指标的 dict。
    """
    ids_a   = set(details_a.keys())
    ids_b   = set(details_b.keys())
    common  = ids_a & ids_b
    only_a  = ids_a - ids_b
    only_b  = ids_b - ids_a

    result = {
        "intersection_n": len(common),
        f"only_{label_a}_n": len(only_a),
        f"only_{label_b}_n": len(only_b),
        f"coverage_{label_a}": len(ids_a) / len(ids_b) if ids_b else None,  # A 覆盖 B 的比例
    }

    for label, details in ((label_a, details_a), (label_b, details_b)):
        sub = {sid: details[sid] for sid in common}
        if not sub:
            result[label] = {}
            continue
        pred_vals    = [v["pred"]    for v in sub.values()]
        gt_vals      = [v["gt"]      for v in sub.values() if v.get("gt") is not None]
        correct_vals = [v["correct"] for v in sub.values() if v.get("correct") is not None]
        text_vals    = [v["text"]    for v in sub.values() if v.get("text") is not None]
        result[label] = {
            "pred_true_rate": float(np.mean(pred_vals))    if pred_vals    else None,
            "binary_acc":     float(np.mean(correct_vals)) if correct_vals else None,
            "avg_text_score": float(np.mean(text_vals))    if text_vals    else None,
        }
    return result


def build_summary(all_res: Dict, out_dir: str, metadata: Dict = None):
    ts       = datetime.now().isoformat()
    report   = {"timestamp": ts, "P": {}, "I": {}, "E": {}}
    meta_ref = metadata or {}

    # ── P ────────────────────────────────────────────────────────
    if "P" in all_res:
        s = all_res["P"].get("summary", {})
        report["P"] = {
            "gt_true_rate":   s.get("gt_true_rate"),
            "pred_true_rate": s.get("pred_true_rate"),
            "binary_acc":     s.get("binary_acc"),
            "avg_text_score": s.get("avg_text_score"),
            "text_metric":    s.get("text_metric"),
        }
        if meta_ref:
            report["P"]["breakdown"] = _compute_breakdown(
                all_res["P"].get("details", {}), meta_ref)

    # ── I ────────────────────────────────────────────────────────
    for isrc in ("pred", "gt"):
        k = f"I_{isrc}"
        if k in all_res:
            s = all_res[k].get("summary", {})
            entry = {
                "n":              s.get("total"),
                "gt_true_rate":   s.get("gt_true_rate"),
                "pred_true_rate": s.get("pred_true_rate"),
                "binary_acc":     s.get("binary_acc"),
                "avg_text_score": s.get("avg_text_score"),
                "text_metric":    s.get("text_metric"),
            }
            if meta_ref:
                entry["breakdown"] = _compute_breakdown(
                    all_res[k].get("details", {}), meta_ref)
            report["I"][isrc] = entry

    if "I_pred" in all_res and "I_gt" in all_res:
        aligned = _aligned_metrics(
            all_res["I_pred"].get("details", {}),
            all_res["I_gt"].get("details", {}),
            "pred", "gt"
        )
        report["I"]["aligned"] = aligned

    # ── E ────────────────────────────────────────────────────────
    for src in ("gt", "pred"):
        for ref in ("full", "novqa"):
            k = f"E_{src}_{ref}"
            if k in all_res:
                s = all_res[k].get("summary", {})
                entry = (
                    {"n": s.get("total"), "avg_score": s.get("avg_score"), "fixed_rate": s.get("fixed_rate")}
                    if ref == "full" else
                    {"n": s.get("total_samples"), "avg_accuracy": s.get("avg_accuracy")}
                )
                if meta_ref:
                    entry["breakdown"] = _compute_breakdown(
                        all_res[k].get("details", {}), meta_ref)
                report["E"].setdefault(src, {})[ref] = entry

    for ref in ("full", "novqa"):
        kp, kg = f"E_pred_{ref}", f"E_gt_{ref}"
        if kp in all_res and kg in all_res:
            ids_p = set(all_res[kp].get("details", {}).keys())
            ids_g = set(all_res[kg].get("details", {}).keys())
            common = ids_p & ids_g
            report["E"].setdefault("aligned", {})[ref] = {
                "intersection_n":  len(common),
                "only_pred_n":     len(ids_p - ids_g),
                "only_gt_n":       len(ids_g - ids_p),
            }
            if ref == "full":
                for label, k in (("pred", kp), ("gt", kg)):
                    sub_scores = [all_res[k]["details"][sid]["score"] for sid in common
                                  if sid in all_res[k]["details"]]
                    report["E"]["aligned"][ref][label] = {
                        "avg_score": float(np.mean(sub_scores)) if sub_scores else None
                    }
            else:
                for label, k in (("pred", kp), ("gt", kg)):
                    sub_accs = [all_res[k]["details"][sid]["accuracy"] for sid in common
                                if sid in all_res[k]["details"]]
                    report["E"]["aligned"][ref][label] = {
                        "avg_accuracy": float(np.mean(sub_accs)) if sub_accs else None
                    }

    _save(os.path.join(out_dir, "summary.json"), report)

    # ── 打印总体摘要 ─────────────────────────────────────────────
    print("\n" + "═" * 64)
    print("  IUA 评估摘要")
    print("═" * 64)

    if report["P"]:
        p = report["P"]
        gt_s   = f"{p['gt_true_rate']:.1%}"   if p.get("gt_true_rate")   is not None else "N/A"
        acc_s  = f"{p['binary_acc']:.1%}"      if p.get("binary_acc")     is not None else "N/A"
        text_s = f"{p['avg_text_score']:.3f}({p['text_metric']})" if p.get("avg_text_score") is not None else "N/A"
        print(f"  P  感知      gt_true={gt_s}  pred_true={p.get('pred_true_rate',0):.1%}  binary_acc={acc_s}  text={text_s}")

    for isrc in ("pred", "gt"):
        if isrc in report["I"]:
            v = report["I"][isrc]
            n      = v.get("n", "?")
            gt_s   = f"{v['gt_true_rate']:.1%}"   if v.get("gt_true_rate")   is not None else "N/A"
            acc_s  = f"{v['binary_acc']:.1%}"      if v.get("binary_acc")     is not None else "N/A"
            text_s = f"{v['avg_text_score']:.3f}({v['text_metric']})" if v.get("avg_text_score") is not None else "N/A"
            print(f"  I  修复({isrc},n={n})  gt_true={gt_s}  pred_true={v.get('pred_true_rate',0):.1%}  binary_acc={acc_s}  text={text_s}")

    if "aligned" in report["I"]:
        a = report["I"]["aligned"]
        n = a.get("intersection_n", 0)
        print(f"  I  对齐比较(n={n}, only_pred={a.get('only_pred_n',0)}, only_gt={a.get('only_gt_n',0)})")
        for label in ("pred", "gt"):
            if label in a:
                v = a[label]
                acc_s  = f"{v['binary_acc']:.1%}"      if v.get("binary_acc")     is not None else "N/A"
                text_s = f"{v['avg_text_score']:.3f}"  if v.get("avg_text_score") is not None else "N/A"
                print(f"       [{label}]  pred_true={v.get('pred_true_rate',0):.1%}  binary_acc={acc_s}  text={text_s}")

    for src in ("gt", "pred"):
        if src not in report["E"]:
            continue
        refs = report["E"][src]
        if "full" in refs:
            v = refs["full"]
            score_s = f"{v['avg_score']:.3f}" if v.get('avg_score') is not None else "N/A"
            fixed_s = f"{v['fixed_rate']:.1%}" if v.get('fixed_rate') is not None else "N/A"
            print(f"  E  执行({src},n={v.get('n','?')})-full   score={score_s}  fixed={fixed_s}")
        if "novqa" in refs:
            v = refs["novqa"]
            acc_s = f"{v['avg_accuracy']:.1%}" if v.get('avg_accuracy') is not None else "N/A"
            print(f"  E  执行({src},n={v.get('n','?')})-novqa  acc={acc_s}")

    if "aligned" in report["E"]:
        for ref, av in report["E"]["aligned"].items():
            n = av.get("intersection_n", 0)
            print(f"  E  对齐比较-{ref}(n={n}, only_pred={av.get('only_pred_n',0)}, only_gt={av.get('only_gt_n',0)})")
            for label in ("pred", "gt"):
                if label in av:
                    v = av[label]
                    if ref == "full":
                        s_s = f"{v['avg_score']:.3f}" if v.get("avg_score") is not None else "N/A"
                        print(f"       [{label}]  avg_score={s_s}")
                    else:
                        a_s = f"{v['avg_accuracy']:.1%}" if v.get("avg_accuracy") is not None else "N/A"
                        print(f"       [{label}]  avg_accuracy={a_s}")

    print("═" * 64)

    # ── 细粒度分析（仅当 metadata 可用时）────────────────────────
    if not meta_ref:
        return report
    if True:
        return report
    print("\n" + "═" * 64)
    print("  细粒度分析（按操作类型 / 难度 / 学科 / 数据集）")
    print("═" * 64)

    # P 细粒度
    if "P" in all_res and report["P"].get("breakdown"):
        _print_breakdown("P-感知", report["P"]["breakdown"],
                         ["pred_true_rate", "binary_acc", "avg_text"])

    # I 细粒度（pred / gt 分支）
    for isrc in ("pred", "gt"):
        k = f"I_{isrc}"
        if k in all_res and report["I"].get(isrc, {}).get("breakdown"):
            _print_breakdown(f"I-修复({isrc})", report["I"][isrc]["breakdown"],
                             ["pred_true_rate", "binary_acc", "avg_text"])

    # E 细粒度
    for src in ("gt", "pred"):
        for ref in ("full", "novqa"):
            k = f"E_{src}_{ref}"
            if k not in all_res:
                continue
            bd = report["E"].get(src, {}).get(ref, {}).get("breakdown")
            if not bd:
                continue
            if ref == "full":
                _print_breakdown(f"E-执行({src})-full", bd,
                                 ["avg_score", "fixed_rate"])
            else:
                _print_breakdown(f"E-执行({src})-novqa", bd,
                                 ["avg_accuracy"])

    print("═" * 64)
    return report


# ═══════════════════════════════════════════════════════════════
#  主入口
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="IUA 三任务评估框架")
    parser.add_argument("--tasks",       nargs="+", choices=["P","I","E"],
                        default=["P","I","E"])
    parser.add_argument("--e-sources",   nargs="+", choices=["gt","pred"],
                        default=["gt","pred"])
    parser.add_argument("--e-refs",      nargs="+", choices=["full","novqa"],
                        default=["full","novqa"])
    parser.add_argument("--text-metric", choices=["clip","overlap","llm"],
                        default="clip", help="文本相似度方法（默认 clip）")
    parser.add_argument("--force",       action="store_true")
    parser.add_argument("--advanced-only", action="store_true",
                        help="仅评估 advanced_* 数据")
    args = parser.parse_args()

    degraded_root   = CONFIG["paths"]["degraded_root"]
    improve_root    = CONFIG["paths"]["improve_root"]
    vl_model        = os.path.basename(CONFIG.get("model_config", {}).get("vl_model_name", "default_model").rstrip("/\\"))
    edit_model      = os.path.basename(CONFIG.get("model_config", {}).get("edit_model_name", "default_edit").rstrip("/\\"))
    output_base     = os.path.join(improve_root, vl_model)   # pred 分支根目录
    gt_base         = os.path.join(improve_root, "gt")        # gt 分支根目录
    # P/I 结果目录（与 edit_model 无关）
    out_dir         = os.path.join(output_base, "iua_evaluation")
    # E 结果目录（每个 vl×edit 组合独立）
    e_out_dir       = os.path.join(output_base, edit_model, "iua_evaluation")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(e_out_dir, exist_ok=True)

    print("═" * 64)
    print("  SCI-QEdit IUA 评估")
    print("═" * 64)
    print(f"  任务         : {args.tasks}")
    print(f"  文本相似度   : {args.text_metric}")
    print(f"  VL 模型      : {vl_model}")
    print(f"  Edit 模型    : {edit_model}")
    adv_tag = "  [ADVANCED-ONLY]" if args.advanced_only else ""
    print(f"  P/I 输出     : {out_dir}{adv_tag}")
    print(f"  E   输出     : {e_out_dir}{adv_tag}")

    print("\n📂 加载 benchmark 数据...")
    metadata = load_metadata(degraded_root, advanced_only=args.advanced_only)
    print(f"   样本数: {len(metadata)}")

    mgr      = _BackendMgr()
    text_sim = TextSim(method=args.text_metric,
                       llm_backend=mgr.get() if args.text_metric == "llm" else None)
    all_res: Dict = {}

    # ── P ─────────────────────────────────────────────────────
    if "P" in args.tasks:
        diagnose = load_diagnose(output_base)
        print(f"   诊断样本: {len(diagnose)}")
        all_res["P"] = evaluate_P(
            metadata, diagnose, text_sim,
            out_path=os.path.join(out_dir, "P_results.json"),
            force=args.force)

    # ── I ─────────────────────────────────────────────────────
    if "I" in args.tasks:
        for isrc in ("pred", "gt"):
            instruct = load_instruct(output_base, isrc)
            print(f"   指令样本({isrc}): {len(instruct)}")
            all_res[f"I_{isrc}"] = evaluate_I(
                metadata, instruct, text_sim,
                out_path=os.path.join(out_dir, f"I_{isrc}_results.json"),
                force=args.force, source=isrc)

    # CLIP text 用完即卸载，节省显存给 E 任务
    if args.text_metric == "clip":
        text_sim.unload_clip()

    # ── E ─────────────────────────────────────────────────────
    # E 结果按 vl×edit 组合独立存储，避免多次调用时互相覆盖
    if "E" in args.tasks:
        backend = mgr.get()
        for src in args.e_sources:
            # pred 分支：improve_root/{vl_model}/{edit_model}/
            # gt  分支：improve_root/gt/{edit_model}/
            r_root   = os.path.join(gt_base if src == "gt" else output_base, edit_model)
            cur_edir = os.path.join(
                gt_base if src == "gt" else output_base,
                edit_model, "iua_evaluation"
            )
            os.makedirs(cur_edir, exist_ok=True)
            if "full" in args.e_refs:
                all_res[f"E_{src}_full"] = evaluate_E_full(
                    metadata, r_root, src, backend,
                    out_path=os.path.join(cur_edir, f"E_{src}_full_results.json"),
                    force=args.force)
            if "novqa" in args.e_refs:
                all_res[f"E_{src}_novqa"] = evaluate_E_novqa(
                    metadata, r_root, src, backend,
                    out_path=os.path.join(cur_edir, f"E_{src}_novqa_results.json"),
                    force=args.force)

    mgr.release()
    # summary 保存到 E 输出目录（vl×edit 组合级）
    summary_dir = e_out_dir if "E" in args.tasks else out_dir
    build_summary(all_res, summary_dir, metadata)


def run_agent_3(tasks=None, task1_metrics=None, task2_metrics=None,
                task3_metrics=None, text_metric="clip",
                e_sources=None, force=False, advanced_only=False):
    """main_improve.py 统一调用接口。
    旧任务名映射：task1 → P（感知），task2 → I（修复），task3 → E（执行）。
    task3_metrics 中含 'vqa' 则同时跑 novqa 分支。
    advanced_only=True 时只评估 advanced_* 分组。
    """
    if tasks is None:
        tasks = ["task3"]

    # 旧任务名 → IUA 任务
    iua_tasks = []
    if "task1" in tasks:
        iua_tasks.append("P")
    if "task2" in tasks:
        iua_tasks.append("I")
    if "task3" in tasks:
        iua_tasks.append("E")
    if not iua_tasks:
        iua_tasks = ["P", "I", "E"]

    _e_sources = e_sources or ["gt", "pred"]
    _e_refs    = ["full", "novqa"] if (task3_metrics and "vqa" in task3_metrics) else ["full"]

    degraded_root = CONFIG["paths"]["degraded_root"]
    improve_root  = CONFIG["paths"]["improve_root"]
    vl_model      = os.path.basename(CONFIG.get("model_config", {}).get("vl_model_name",  "default_model").rstrip("/\\"))
    edit_model    = os.path.basename(CONFIG.get("model_config", {}).get("edit_model_name", "default_edit").rstrip("/\\"))
    output_base   = os.path.join(improve_root, vl_model)   # pred 分支根目录
    gt_base       = os.path.join(improve_root, "gt")        # gt 分支根目录
    # P/I 结果目录（与 edit_model 无关）
    out_dir       = os.path.join(output_base, "iua_evaluation")
    # E 结果目录（每个 vl×edit 组合独立，避免多次调用覆盖）
    e_out_dir     = os.path.join(output_base, edit_model, "iua_evaluation")
    os.makedirs(out_dir,   exist_ok=True)
    os.makedirs(e_out_dir, exist_ok=True)

    print("═" * 64)
    print("  SCI-QEdit IUA 评估")
    print("═" * 64)
    adv_tag = "  [ADVANCED-ONLY]" if advanced_only else ""
    print(f"  任务: {iua_tasks}  文本相似度: {text_metric}{adv_tag}")
    print(f"  VL 模型   : {vl_model}")
    print(f"  Edit 模型 : {edit_model}")
    print(f"  P/I 输出  : {out_dir}")
    print(f"  E   输出  : {e_out_dir}")

    metadata = load_metadata(degraded_root, advanced_only=advanced_only)
    print(f"   样本数: {len(metadata)}")

    mgr      = _BackendMgr()
    text_sim = TextSim(method=text_metric,
                       llm_backend=mgr.get() if text_metric == "llm" else None)
    all_res: Dict = {}

    if "P" in iua_tasks:
        diagnose = load_diagnose(output_base)
        print(f"   诊断样本: {len(diagnose)}")
        all_res["P"] = evaluate_P(
            metadata, diagnose, text_sim,
            out_path=os.path.join(out_dir, "P_results.json"),
            force=force)

    if "I" in iua_tasks:
        for isrc in ("pred", "gt"):
            instruct = load_instruct(output_base, isrc)
            print(f"   指令样本({isrc}): {len(instruct)}")
            all_res[f"I_{isrc}"] = evaluate_I(
                metadata, instruct, text_sim,
                out_path=os.path.join(out_dir, f"I_{isrc}_results.json"),
                force=force, source=isrc)

    if text_metric == "clip":
        text_sim.unload_clip()

    # ── E：按 vl×edit 组合独立存储，多次调用互不覆盖 ────────────
    if "E" in iua_tasks:
        backend = mgr.get()
        for src in _e_sources:
            # pred 分支：improve_root/{vl_model}/{edit_model}/
            # gt  分支：improve_root/gt/{edit_model}/
            r_root   = os.path.join(gt_base if src == "gt" else output_base, edit_model)
            cur_edir = os.path.join(
                gt_base if src == "gt" else output_base,
                edit_model, "iua_evaluation"
            )
            os.makedirs(cur_edir, exist_ok=True)
            if "full" in _e_refs:
                all_res[f"E_{src}_full"] = evaluate_E_full(
                    metadata, r_root, src, backend,
                    out_path=os.path.join(cur_edir, f"E_{src}_full_results.json"),
                    force=force)
            if "novqa" in _e_refs:
                all_res[f"E_{src}_novqa"] = evaluate_E_novqa(
                    metadata, r_root, src, backend,
                    out_path=os.path.join(cur_edir, f"E_{src}_novqa_results.json"),
                    force=force)

    mgr.release()
    # summary 保存到 E 输出目录（vl×edit 组合级），若仅跑 P/I 则存到 P/I 目录
    summary_dir = e_out_dir if "E" in iua_tasks else out_dir
    build_summary(all_res, summary_dir, metadata)


if __name__ == "__main__":
    main()

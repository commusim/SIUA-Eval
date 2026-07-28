#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Agent 2: 图像修复执行

读取 instruct_from_{source}.json，只执行图像编辑，不做任何评估。
输出：{edit_model}/from_{source}/{group}/{img_id}/{sample_id}_restored.png

输出目录结构与输入一致，保留 group 层级，方便按学科/难度分析。
只做推理，评估全部由 agent_3_evaluate.py 负责。
"""

import os
import json
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from configs.default_config import CONFIG
from models.factory import get_edit_backend


def _iter_meta(degraded_root: str):
    """兼容一层和两层目录结构，yield (group, img_id, meta_path)。
    一层结构 group 为空字符串；两层结构 group 为类别目录名（如 advanced_biology）。
    """
    root = Path(degraded_root)
    for p in sorted(root.glob("**/metadata.json")):
        img_id = p.parent.name
        group  = p.parent.parent.name if p.parent.parent != root else ""
        yield group, img_id, p


def _out_dir(base: str, group: str, img_id: str) -> str:
    """构造输出目录路径，保留 group 层级。"""
    return os.path.join(base, group, img_id) if group else os.path.join(base, img_id)


def run_agent_2(instruction_source: str = "pred", force: bool = False, advanced_only: bool = False):
    assert instruction_source in ("gt", "pred")

    degraded_root   = CONFIG["paths"]["degraded_root"]
    improve_root    = CONFIG["paths"]["improve_root"]
    vl_model_name   = os.path.basename(CONFIG.get("model_config", {}).get("vl_model_name", "default_model").rstrip("/\\"))
    edit_model_name = os.path.basename(CONFIG.get("model_config", {}).get("edit_model_name", "default_edit").rstrip("/\\"))

    instruct_file = "instruct_from_pred.json"  # 仅 pred 分支使用
    # gt 分支编辑结果独立于 vl_model，独立存放在 improve_root/gt/{edit_model}/ 下
    if instruction_source == "gt":
        input_base  = None  # gt 直接从 metadata 读，无需扫描 instruct 文件
        output_base = os.path.join(improve_root, "gt", edit_model_name)
    else:
        input_base  = os.path.join(improve_root, vl_model_name)
        output_base = os.path.join(improve_root, vl_model_name, edit_model_name)
    os.makedirs(output_base, exist_ok=True)

    adv_tag = "  [ADVANCED-ONLY]" if advanced_only else ""
    print(f"[Agent 2] 图像修复执行  instruction_source={instruction_source.upper()}"
          + ("  [FORCE]" if force else "") + adv_tag)
    if instruction_source == "gt":
        print(f"   读取: metadata.eval_gt.task_2_instruct  →  {output_base}")
    else:
        print(f"   读取: {instruct_file}  →  {output_base}")

    # ── 构建退化图路径索引 & 指令映射 ──
    deg_img_map: dict = {}   # sample_id → (group, img_id, deg_img)
    gt_instruct_map: dict = {}  # sample_id → expected_instruction（仅 gt 分支）

    for group, img_id, meta_path in _iter_meta(degraded_root):
        if advanced_only and not group.startswith("advanced"):
            continue
        try:
            for item in json.load(open(meta_path)):
                if item.get("status") == "success":
                    sid = item["id"]
                    deg_img_map[sid] = (group, img_id, item.get("degraded_image", ""))
                    if instruction_source == "gt":
                        inst = (item.get("eval_gt", {})
                                    .get("task_2_instruct", {})
                                    .get("expected_instruction"))
                        if inst:
                            gt_instruct_map[sid] = inst
        except Exception:
            pass

    # ── 收集任务（断点续跑）──
    tasks = []

    if instruction_source == "gt":
        # 直接用 metadata 中的 expected_instruction
        for sample_id, instruction in sorted(gt_instruct_map.items()):
            info = deg_img_map.get(sample_id)
            if not info:
                continue
            group, img_id, deg_img = info
            if not deg_img or not os.path.exists(deg_img):
                continue

            out_img_dir = _out_dir(output_base, group, img_id)
            os.makedirs(out_img_dir, exist_ok=True)
            out_path = os.path.join(out_img_dir, f"{sample_id}_restored.png")
            if not force and os.path.exists(out_path):
                continue

            tasks.append({
                "group": group, "img_id": img_id,
                "sample_id": sample_id, "deg_img": deg_img,
                "instruction": instruction, "out_path": out_path,
            })
    else:
        # 递归扫描 input_base 下所有 instruct 文件
        for inst_path in sorted(Path(input_base).glob(f"**/{instruct_file}")):
            try:
                instructions = json.load(open(inst_path))
            except Exception:
                continue

            for rec in instructions:
                sample_id   = rec.get("sample_id", "")
                instruction = rec.get("instruction")
                if not rec.get("can_instruct") or not instruction:
                    continue

                info = deg_img_map.get(sample_id)
                if not info:
                    continue
                group, img_id, deg_img = info
                if not deg_img or not os.path.exists(deg_img):
                    continue

                out_img_dir = _out_dir(output_base, group, img_id)
                os.makedirs(out_img_dir, exist_ok=True)
                out_path = os.path.join(out_img_dir, f"{sample_id}_restored.png")
                if not force and os.path.exists(out_path):
                    continue

                tasks.append({
                    "group": group, "img_id": img_id,
                    "sample_id": sample_id, "deg_img": deg_img,
                    "instruction": instruction, "out_path": out_path,
                })

    if not tasks:
        print("   ✅ 所有样本已完成（或无可用指令）")
        return

    print(f"   待编辑: {len(tasks)} 个")
    edit_backend = get_edit_backend()

    prompts     = [
        t["instruction"] + "\n### CONSTRAINTS: Modify ONLY the target region. Preserve all other elements."
        for t in tasks
    ]
    images      = [Image.open(t["deg_img"]).convert("RGB") for t in tasks]
    neg_prompts = ["global changes, color shift, blurry, distorted, watermark"] * len(tasks)

    print("   编辑中...")
    edited = edit_backend.edit_batch(
        prompts=prompts,
        images=images,
        negative_prompts=neg_prompts,
        num_inference_steps=CONFIG["inference"].get("edit_steps", 50),
        true_cfg_scale=CONFIG["inference"].get("cfg_scale", 5.5),
    )

    stats = {"ok": 0, "fail": 0}
    for task, img in tqdm(zip(tasks, edited), total=len(tasks), desc="保存"):
        if img is None:
            stats["fail"] += 1
            continue
        try:
            orig = Image.open(task["deg_img"])
            if img.size != orig.size:
                img = img.resize(orig.size, Image.Resampling.LANCZOS)
            img.save(task["out_path"])
            stats["ok"] += 1
        except Exception as e:
            print(f"   ❌ {task['sample_id']}: {e}")
            stats["fail"] += 1

    print(f"\n✅ 完成  成功={stats['ok']}  失败={stats['fail']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction-source", choices=["gt", "pred"], default="pred")
    parser.add_argument("--force", action="store_true", help="强制重跑，忽略已完成的样本")
    parser.add_argument("--advanced-only", action="store_true",
                        help="仅处理 advanced_* 数据（这些数据有 GT 标注）")
    args = parser.parse_args()
    run_agent_2(instruction_source=args.instruction_source, force=args.force,
                advanced_only=args.advanced_only)

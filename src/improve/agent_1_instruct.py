#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Agent 1: 纠错指令生成

输入：Agent 0 的预测错误描述（--source pred）
      或 GT 错误描述（--source gt）
输出：instruct_from_{source}.json
  [{"sample_id": "...", "error_source": "gt|pred",
    "can_instruct": true/false, "instruction": "..." | null}]

输出目录结构与输入一致：{improve_root}/{vl_model}/{group}/{img_id}/
只做推理，不做评估，评估全部由 agent_3_evaluate.py 负责。
"""

import os
import json
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from utils.json_parser import safe_json_parse
from configs.default_config import CONFIG
from models.factory import get_chat_backend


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


INSTRUCT_PROMPT_TPL = (
    "You are a scientific domain expert reviewing a figure that contains a deliberate error.\n\n"
    "Reported error: {error_description}\n\n"
    "Study the figure. Your task is to judge whether you can prescribe a definitive "
    "correction — the deciding factor is whether you know with confidence what the "
    "correct state at the error location should be.\n\n"
    "Output {{\"can_instruct\": true, \"instruction\": \"<what to change and what to change it to>\"}} when ALL of these hold:\n"
    "  - You can locate the affected region in the figure\n"
    "  - You know what the correct content, value, label, structure, or trend "
    "    should be at that location — whether from direct visual evidence, "
    "    scientific conventions, or domain knowledge about this subject\n"
    "  - You can express the fix as a single unambiguous instruction that specifies "
    "    both what is currently wrong and exactly what it should become\n\n"
    "Output {{\"can_instruct\": false, \"instruction\": null}} when ANY of these hold:\n"
    "  - The error location cannot be identified in the figure\n"
    "  - What the correct state should be is genuinely unknowable: the original "
    "    information has been so severely altered that scientific knowledge cannot "
    "    uniquely recover it — multiple incompatible correct answers are equally plausible\n"
    "  - The correct value depends on author-specific data (a particular measured "
    "    result, an arbitrary choice) that no scientific principle can supply\n\n"
    "Output ONLY raw JSON, nothing else."
)


def run_agent_1(source: str = "pred", force: bool = False, advanced_only: bool = False):
    assert source in ("gt", "pred")

    degraded_root   = CONFIG["paths"]["degraded_root"]
    improve_root    = CONFIG["paths"]["improve_root"]
    model_name      = os.path.basename(CONFIG.get("model_config", {}).get("vl_model_name", "default_model").rstrip("/\\"))
    output_base     = os.path.join(improve_root, model_name)  # gt/pred 指令均随 vl_model 保存
    output_filename = "instruct_from_gt.json" if source == "gt" else "instruct_from_pred.json"

    adv_tag = "  [ADVANCED-ONLY]" if advanced_only else ""
    print(f"[Agent 1] 纠错指令生成  source={source.upper()}  →  {output_filename}"
          + ("  [FORCE]" if force else "") + adv_tag)

    # ── 构建 sample_id → error_description 映射 ──
    error_map: dict = {}

    if source == "pred":
        # 用 glob 递归扫描 output_base 下所有 diagnose.json
        for diag_path in sorted(Path(output_base).glob("**/diagnose.json")):
            try:
                for r in json.load(open(diag_path)):
                    if r.get("found") and r.get("error_description"):
                        error_map[r["sample_id"]] = r["error_description"]
            except Exception:
                pass
    else:
        # 从 metadata.eval_gt 读 GT 错误描述
        for group, img_id, meta_path in _iter_meta(degraded_root):
            if advanced_only and not group.startswith("advanced"):
                continue
            try:
                for item in json.load(open(meta_path)):
                    if item.get("status") != "success":
                        continue
                    desc = (item.get("eval_gt", {})
                                .get("task_1_diagnose", {})
                                .get("error_description"))
                    if desc:
                        error_map[item["id"]] = desc
            except Exception:
                pass

    if not error_map:
        print(f"   ❌ 无可用错误描述（source={source}，先运行 Agent 0）")
        return

    # ── 收集待推理任务（断点续跑，force=True 时全部重跑）──
    done_ids: set = set()
    # 递归扫描所有已完成的 instruct 文件
    if not force:
        for inst_path in Path(output_base).glob(f"**/{output_filename}"):
            try:
                for r in json.load(open(inst_path)):
                    done_ids.add(r["sample_id"])
            except Exception:
                pass

    # 构建 sample_id → (group, img_id, deg_img) 索引
    deg_img_map: dict = {}
    for group, img_id, meta_path in _iter_meta(degraded_root):
        if advanced_only and not group.startswith("advanced"):
            continue
        try:
            for item in json.load(open(meta_path)):
                if item.get("status") == "success":
                    deg_img_map[item["id"]] = (group, img_id, item.get("degraded_image", ""))
        except Exception:
            pass

    tasks = []
    for sample_id, error_desc in sorted(error_map.items()):
        if sample_id in done_ids:
            continue
        info = deg_img_map.get(sample_id)
        if not info:
            continue
        group, img_id, deg_img = info
        tasks.append({
            "group":             group,
            "img_id":            img_id,
            "sample_id":         sample_id,
            "error_description": error_desc,
            "deg_img":           deg_img,
        })

    if not tasks:
        print("   ✅ 所有样本已完成")
        return

    print(f"   待推理: {len(tasks)} 个")
    chat = get_chat_backend()

    prompts     = [INSTRUCT_PROMPT_TPL.format(error_description=t["error_description"]) for t in tasks]
    images_list = []
    for t in tasks:
        if t["deg_img"] and os.path.exists(t["deg_img"]):
            images_list.append([Image.open(t["deg_img"]).convert("RGB")])
        else:
            images_list.append([])

    # ── on_result 回调：每条结果立即写入磁盘，防止崩溃丢失 ──
    stats = {"can": 0, "cannot": 0}

    def on_result(idx: int, resp: str):
        try:
            task = tasks[idx]

            parsed       = safe_json_parse(resp, expected_type='dict') or {}
            can_instruct = bool(parsed.get("can_instruct", False))
            record = {
                "sample_id":    task["sample_id"],
                "error_source": source,
                "can_instruct": can_instruct,
                "instruction":  parsed.get("instruction") if can_instruct else None,
            }
            out_dir  = _out_dir(output_base, task["group"], task["img_id"])
            out_file = os.path.join(out_dir, output_filename)
            os.makedirs(out_dir, exist_ok=True)
            existing = []
            if os.path.exists(out_file):
                try:
                    existing = json.load(open(out_file))
                except Exception:
                    pass
            done = {r["sample_id"] for r in existing}
            if record["sample_id"] not in done:
                json.dump(existing + [record], open(out_file, 'w'), indent=2, ensure_ascii=False)
            stats["can" if can_instruct else "cannot"] += 1
        except Exception as e:
            print(f"   ⚠️ on_result 处理失败 (idx={idx}): {e}")

    chat.generate_batch(prompts, images_list, on_result=on_result)

    total = stats["can"] + stats["cannot"]
    print(f"\n✅ 完成  总={total}  可生成={stats['can']}  无法生成={stats['cannot']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["gt", "pred"], default="pred")
    parser.add_argument("--force", action="store_true", help="强制重跑，忽略已完成的样本")
    parser.add_argument("--advanced-only", action="store_true",
                        help="仅处理 advanced_* 数据（这些数据有 GT 标注）")
    args = parser.parse_args()
    run_agent_1(source=args.source, force=args.force, advanced_only=args.advanced_only)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Agent 0: 错误感知推理

输入：退化图像
输出：diagnose.json
  [{"sample_id": "...", "found": true/false, "error_description": "..." | null}]

输出目录结构与输入一致：{improve_root}/{vl_model}/{group}/{img_id}/diagnose.json
只做推理，不做评估，评估全部由 agent_3_evaluate.py 负责。
"""

import os
import json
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


DIAGNOSE_PROMPT = (
    "You are a senior scientist reviewing a scientific figure. "
    "This figure may or may not contain a deliberate visual error.\n\n"
    "Carefully examine the figure. If you can identify a specific, visually locatable error "
    "(e.g., a wrong label, an incorrect trend, a missing or swapped element), describe it. "
    "If the figure looks correct or you cannot pinpoint a concrete error, say so.\n\n"
    "Output ONLY a raw JSON object:\n"
    "- Error found:  {\"found\": true,  \"error_description\": \"<location>: <what is wrong>\"}\n"
    "- No error:     {\"found\": false, \"error_description\": null}"
)


def run_agent_0(force: bool = False):
    degraded_root = CONFIG["paths"]["degraded_root"]
    improve_root  = CONFIG["paths"]["improve_root"]
    model_name    = os.path.basename(CONFIG.get("model_config", {}).get("vl_model_name", "default_model").rstrip("/\\"))
    output_base   = os.path.join(improve_root, model_name)
    os.makedirs(output_base, exist_ok=True)

    print(f"[Agent 0] 错误感知推理  →  {output_base}" + ("  [FORCE]" if force else ""))

    # ── 收集待推理任务（断点续跑，force=True 时全部重跑）──
    tasks = []
    for group, img_id, meta_path in _iter_meta(degraded_root):
        out_file = os.path.join(_out_dir(output_base, group, img_id), "diagnose.json")
        done_ids = set()
        if not force and os.path.exists(out_file):
            try:
                done_ids = {r["sample_id"] for r in json.load(open(out_file))}
            except Exception:
                pass

        with open(meta_path) as f:
            try:
                metadata = json.load(f)
            except Exception as e:
                print(f"   ⚠️ 跳过损坏的 metadata: {meta_path} ({e})")
                continue

        for item in metadata:
            if item.get("status") != "success":
                continue
            if item["id"] in done_ids:
                continue
            deg_img = item.get("degraded_image", "")
            if not deg_img or not os.path.exists(deg_img):
                continue
            tasks.append({
                "group":     group,
                "img_id":    img_id,
                "sample_id": item["id"],
                "deg_img":   deg_img,
            })

    if not tasks:
        print("   ✅ 所有样本已完成")
        return

    print(f"   待推理: {len(tasks)} 个")
    chat = get_chat_backend()

    # ── on_result 回调：每条结果立即写入磁盘，防止崩溃丢失 ──
    stats = {"found": 0, "not_found": 0}

    def on_result(idx: int, resp: str):
        try:
            task = tasks[idx]

            parsed = safe_json_parse(resp, expected_type='dict') or {}
            if not parsed:
                # 解析失败：打印原始响应前200字符，方便排查
                print(f"   ⚠️ JSON解析失败 (idx={idx}, sample={task['sample_id']}) 原始响应: {repr(resp[:200])}")
            found  = bool(parsed.get("found", False))
            record = {
                "sample_id":         task["sample_id"],
                "found":             found,
                "error_description": parsed.get("error_description") if found else None,
            }
            out_dir  = _out_dir(output_base, task["group"], task["img_id"])
            out_file = os.path.join(out_dir, "diagnose.json")
            os.makedirs(out_dir, exist_ok=True)
            existing = []
            if os.path.exists(out_file):
                try:
                    existing = json.load(open(out_file))
                except Exception:
                    pass
            done_ids = {r["sample_id"] for r in existing}
            if record["sample_id"] not in done_ids:
                json.dump(existing + [record], open(out_file, 'w'), indent=2, ensure_ascii=False)
            stats["found" if found else "not_found"] += 1
        except Exception as e:
            print(f"   ⚠️ on_result 处理失败 (idx={idx}): {e}")

    chat.generate_batch(
        [DIAGNOSE_PROMPT] * len(tasks),
        [[Image.open(t["deg_img"]).convert("RGB")] for t in tasks],
        on_result=on_result,
    )

    total = stats["found"] + stats["not_found"]
    print(f"\n✅ 完成  总={total}  找到={stats['found']}  未找到={stats['not_found']}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="强制重跑，忽略已完成的样本")
    args = parser.parse_args()
    run_agent_0(force=args.force)

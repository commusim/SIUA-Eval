# degrade/step3_edit.py
import os
import json
import threading
from PIL import Image
from typing import List, Dict, Any, Tuple
from configs.default_config import CONFIG
from utils.manifest_manager import update_image_status, load_manifest
from tqdm import tqdm


def _collect_tasks(workdir_root: str, output_root: str) -> Tuple[List[Dict], Dict[str, Any]]:
    """扫描并收集待编辑任务。"""
    tasks = []
    stats = {
        "total_plans": 0,
        "skipped_exists": 0,
        "skipped_no_img": 0,
        "images_with_pending": set(),
        "all_images_processed": set(),
    }

    if not os.path.exists(workdir_root):
        return tasks, stats

    print("[Step 3.1] 正在扫描待编辑任务...")
    # 1. 获取所有文件列表
    all_files = os.listdir(workdir_root)
    # 3. 遍历
    for img_id in all_files:
        dir_path = os.path.join(workdir_root, img_id)
        if not os.path.isdir(dir_path):
            continue

        s2_file = os.path.join(dir_path, "step2_validated.json")
        if not os.path.exists(s2_file):
            continue

        stats["all_images_processed"].add(img_id)

        try:
            with open(s2_file, 'r', encoding='utf-8') as f:
                plans = json.load(f)
        except Exception:
            continue

        if not plans:
            continue

        # 查找原图
        input_dir = CONFIG["paths"]["input_images"]
        img_path = next((p for p in [
            os.path.join(input_dir, f"{img_id}.png"),
            os.path.join(input_dir, f"{img_id}.jpg"),
            os.path.join(dir_path, "original.png")
        ] if os.path.exists(p)), None)

        if not img_path:
            stats["skipped_no_img"] += 1
            continue

        out_dir = os.path.join(output_root, img_id)
        os.makedirs(out_dir, exist_ok=True)

        has_pending = False
        for plan in plans:
            save_path = os.path.join(out_dir, f"{plan['id']}.png")
            if os.path.exists(save_path):
                stats["skipped_exists"] += 1
                continue

            # if plan["operation_type"] == "SWAP":
            #     continue
            
            has_pending = True
            stats["total_plans"] += 1
            try:
                with Image.open(img_path) as _img:
                    original_size = _img.size
            except Exception:
                original_size = None

            tasks.append({
                "img_id": img_id,
                "plan": plan,
                "img_path": img_path,
                "original_size": original_size,
                "save_path": save_path,
                "meta_file": os.path.join(out_dir, "metadata.json"),
            })

        if has_pending:
            stats["images_with_pending"].add(img_id)

    return tasks, stats


def _coords_to_region_desc(loc) -> str:
    """将 [0,1000] 归一化坐标转为自然语言区域描述 + 百分比双重定位。

    返回示例：'upper-left region (x: 10%–45%, y: 8%–38%)'
    坐标无效时返回空字符串。
    """
    if not (isinstance(loc, list) and len(loc) == 4):
        return ""
    try:
        x1, y1, x2, y2 = [int(v) for v in loc]
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            return ""
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        h = "left" if cx < 333 else ("right" if cx > 667 else "center")
        v = "upper" if cy < 333 else ("lower" if cy > 667 else "middle")
        region = f"{v}-{h}" if not (v == "middle" and h == "center") else "central"
        pct = f"x: {x1 // 10}%–{x2 // 10}%, y: {y1 // 10}%–{y2 // 10}%"
        return f"{region} region ({pct})"
    except (TypeError, ValueError):
        return ""


def _format_location(loc) -> str:
    """格式化 location 字段，兼容新格式（自然语言字符串）和旧格式（坐标列表）。

    新格式（step1 生成）：直接返回字符串，例如
        'The upper panel, where the rising curve... (approx. [120, 80, 860, 420] on a 0-1000 scale)'
    旧格式（历史存档）：坐标列表，转为区域描述兜底。
    """
    if isinstance(loc, str) and loc.strip():
        return loc.strip()
    # 旧格式兜底：坐标列表 → 自然语言区域描述
    return _coords_to_region_desc(loc)


def _build_prompts(task: Dict):
    """为 LLM 图像编辑模型构建优化的编辑指令。

    核心改进：
    1. 强化“目标导向”：弱化“当前状态”，强调“必须变成什么样”。
    2. 融合定位：将自然语言描述与坐标区域结合，减少模型困惑。
    3. 增加“防修正”指令：明确告诉模型这是“注入错误”，不要自动修正回真理。
    """
    plan        = task['plan']
    op_type     = plan.get('operation_type', 'MODIFY')
    target_desc = plan.get('target_description', '')
    orig_val    = plan.get('original_value', '')
    wrong_val   = plan.get('wrong_value', '')
    instruction = plan.get('surgical_instruction', '')

    # ── 1. 构建定位串（融合自然语言与坐标） ───────────────────────
    if op_type == "SWAP":
        loc_a = _format_location(plan.get('location_a'))
        loc_b = _format_location(plan.get('location_b'))
        # 融合描述：例如 "Region A (upper-left) containing the red curve"
        # 这里假设 target_description 包含了主要描述，我们简单拼接位置
        full_target = f"{target_desc}" 
        loc_line = ""
        if loc_a: loc_line += f"- Region A is at: {loc_a}\n"
        if loc_b: loc_line += f"- Region B is at: {loc_b}\n"
    else:
        loc = _format_location(plan.get('location'))
        full_target = f"{target_desc}"
        loc_line = f"- Location: {loc}\n" if loc else ""

    # ── 2. 操作类型专属指令（强调“视觉一致性”和“错误注入”） ───────
    # 关键点：必须告诉模型，wrong_value 是故意要做的，不要因为它不符合科学常识就自动修正
    anti_correction = "IMPORTANT: This is a data modification task. You must strictly follow the 'Target State' even if it looks scientifically incorrect. Do NOT auto-correct the data."
    
    if op_type == "REMOVE":
        op_rule = (
            f"{anti_correction}\n"
            "Action: Completely erase the target element.\n"
            "Inpainting: Reconstruct the background to match the surroundings perfectly (continue grid lines, smooth curves, or match plain background color). "
            "No visible hole, dark patch, or blurry artifact should remain."
        )
    elif op_type == "ADD":
        op_rule = (
            f"{anti_correction}\n"
            "Action: Draw the new element described in 'Target State'.\n"
            "Style Matching: You must match the existing chart style exactly: same line width, same font (if text), same color palette, and rendering quality. "
            "It should look like it was part of the original image."
        )
    elif op_type == "SWAP":
        op_rule = (
            f"{anti_correction}\n"
            "Action: Swap the visual content of the two specified regions.\n"
            "Constraint: Do NOT rescale, rotate, or recolor the elements during the swap. "
            "Preserve the exact visual appearance of the content, only changing its position."
        )
    else:  # MODIFY
        op_rule = (
            f"{anti_correction}\n"
            "Action: Alter the target element to match the 'Target State'.\n"
            "Constraint: The modification must be seamless. Keep the original line thickness, anti-aliasing, and texture. "
            "Do not alter any other curves, labels, or background elements."
        )

    # ── 3. 组合最终 Prompt（结构化指令） ─────────────────────────
    # 这种结构对 Qwen/Gemini 更友好：Role -> Task -> Details -> Constraints
    prompt = (
        "### Scientific Image Editing Task\n\n"
        f"**Objective**: {op_type} the specified element to introduce a specific visual change.\n\n"
        f"**Target Description**:\n{full_target}\n{loc_line}"
        f"**Target State (The Result)**: {wrong_val}\n\n"
        f"**Execution Rules**:\n{op_rule}\n\n"
        f"**Specific Instruction**: {instruction}"
    )

    return prompt, ""


def _sync_manifest_for_skipped_images(workdir_root: str, output_root: str, processed_imgs: set):
    """对全部跳过的图片，校验并修正 Manifest 状态。"""
    print("[Step 3.4] 正在同步已跳过图片的状态...")
    count = 0
    for img_id in processed_imgs:
        out_dir = os.path.join(output_root, img_id)
        meta_file = os.path.join(out_dir, "metadata.json")

        if os.path.exists(meta_file):
            try:
                with open(meta_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                success_count = sum(1 for r in data if r.get('status') == 'success')
                if success_count > 0:
                    current_status = (
                        load_manifest()["images"]
                        .get(img_id, {})
                        .get("steps", {})
                        .get("3", {})
                        .get("status")
                    )
                    if current_status not in ["success", "partial_success"]:
                        update_image_status(img_id, 3, "success", {"note": "Verified from existing metadata"})
                        count += 1
            except Exception:
                pass
    if count > 0:
        print(f"   ℹ️ 修正了 {count} 个已跳过图片的状态。")


def run_step3(edit_backend, workdir_root, output_root, force=False):
    """
    Step 3: 手术刀级图像编辑（on_result 回调版）

    - API 后端：edit_batch 内部并发，每个任务完成时通过 on_result 立即保存，充分利用 max_workers
    - Local 后端：edit_batch 串行推理，每张推理完毕后通过 on_result 立即保存，避免结果堆积 OOM
    """
    # ── 1. 收集任务 ──
    tasks, collect_stats = _collect_tasks(workdir_root, output_root)
    if collect_stats["skipped_exists"] > 0:
        print(f"   ℹ️ 已跳过 {collect_stats['skipped_exists']} 个已存在的编辑结果。")

    if not tasks:
        print("\n✅ [Step 3] 无新任务需要处理。正在校验历史状态...")
        _sync_manifest_for_skipped_images(workdir_root, output_root, collect_stats["all_images_processed"])
        print("✅ 状态同步完成。")
        return

    print(f"   📊 统计：待编辑 {len(tasks)} 个，涉及 {len(collect_stats['images_with_pending'])} 张图片。")

    # ── 2. 预先构建全量 prompts（传给 edit_batch，API 后端可并发用上） ──
    prompts, neg_prompts, img_paths = [], [], []
    for task in tasks:
        p, n = _build_prompts(task)
        prompts.append(p)
        neg_prompts.append(n)
        img_paths.append(task["img_path"])

    # ── 3. 统计每张图片的子任务总数（用于判断何时写 metadata + manifest） ──
    total_per_img: Dict[str, int] = {}
    for t in tasks:
        total_per_img[t["img_id"]] = total_per_img.get(t["img_id"], 0) + 1

    # ── 4. 每张图片的锁、缓冲、计数 ──
    # 预读已有 metadata，断点续跑时不丢失已完成记录
    _img_locks   = {img_id: threading.Lock() for img_id in total_per_img}
    _completed   = {img_id: 0  for img_id in total_per_img}
    _img_stats   = {img_id: {"success": 0, "failed": 0} for img_id in total_per_img}
    _meta_existing    = {}   # img_id -> 已有 records 列表（从磁盘预读）
    _meta_existing_ids = {}  # img_id -> 已有 record id 集合（去重用）
    for img_id in total_per_img:
        meta_file = os.path.join(output_root, img_id, "metadata.json")
        try:
            with open(meta_file, 'r', encoding='utf-8') as f:
                records = json.load(f)
            if not isinstance(records, list):
                records = []
        except Exception:
            records = []
        _meta_existing[img_id] = records
        _meta_existing_ids[img_id] = {r['id'] for r in records}

    # ── 5. on_result 回调：每个子任务完成后立即触发 ──
    def on_result(idx, out_img):
        task   = tasks[idx]
        img_id = task["img_id"]
        plan   = task["plan"]

        record = {
            "id":                 plan["id"],
            "operation_type":     plan["operation_type"],
            "target_description": plan["target_description"],
            "original_value":     plan["original_value"],
            "wrong_value":        plan["wrong_value"],
        }

        if out_img is None:
            record.update({"status": "failed", "error": "Model returned None or API Error"})
        else:
            try:
                original_size = task.get("original_size") or Image.open(task["img_path"]).size
                if out_img.size != original_size:
                    out_img = out_img.resize(original_size, Image.Resampling.LANCZOS)
                out_img.save(task["save_path"])

                # SWAP 使用 location_a + location_b，其他操作使用 location
                if plan["operation_type"] == "SWAP":
                    error_location = {
                        "location_a": plan.get("location_a"),
                        "location_b": plan.get("location_b"),
                    }
                else:
                    error_location = plan.get("location")

                eval_gt = {
                    "task_1_diagnose": {
                        "error_type":        plan["operation_type"],
                        "error_location":    error_location,
                        "error_description": plan.get("gt_wrong_description", plan["target_description"]),
                        "wrong_content":     plan["wrong_value"],
                        "correct_content":   plan["original_value"],
                    },
                    "task_2_instruct": {
                        "expected_instruction":  plan.get("gt_restoration_instruction", ""),
                        "degradation_reference": plan.get("surgical_instruction", ""),
                        "key_change": {
                            "from": plan["wrong_value"],
                            "to":   plan["original_value"],
                        },
                    },
                    "task_3_evaluate": {
                        "original_image_path": task["img_path"],
                        "bbox":          None,
                        "vqa_questions": None,
                        "score":         [None, None],
                    },
                }
                record.update({
                    "original_image":       task["img_path"],
                    "degraded_image":       os.path.abspath(task["save_path"]),
                    "location":             error_location,
                    "instruction_used":     prompts[idx],
                    "surgical_instruction": plan["surgical_instruction"],
                    "negative_prompt_used": plan.get("negative_prompt", ""),
                    "status":               "success",
                    "eval_gt":              eval_gt,
                })
            except Exception as e:
                record.update({"status": "failed", "error": f"Save failed: {str(e)}"})

        # 每条完成立即写入 metadata，不等全部完成，防止崩溃丢失记录
        with _img_locks[img_id]:
            _completed[img_id] += 1

            if record["status"] == "success":
                _img_stats[img_id]["success"] += 1
            else:
                _img_stats[img_id]["failed"] += 1

            # 去重后立即追加写入（以 id 为唯一键）
            if record['id'] not in _meta_existing_ids[img_id]:
                _meta_existing[img_id].append(record)
                _meta_existing_ids[img_id].add(record['id'])
                meta_file = task["meta_file"]
                try:
                    with open(meta_file, 'w', encoding='utf-8') as f:
                        json.dump(_meta_existing[img_id], f, indent=2, ensure_ascii=False)
                except Exception as e:
                    print(f"  ⚠️ 写入 metadata 失败 {img_id}: {e}")

            # 全部子任务完成时更新 manifest 状态
            if _completed[img_id] == total_per_img[img_id]:
                s = _img_stats[img_id]["success"]
                f = _img_stats[img_id]["failed"]
                if s == 0 and f > 0:
                    status = "failed"
                    print(f"\n   ⚠️ {img_id}: 所有子任务均失败，标记为 FAILED")
                elif f > 0:
                    status = "partial_success"
                    print(f"\n   ⚠️ {img_id}: 部分成功 ({s}/{s+f})，标记为 PARTIAL_SUCCESS")
                else:
                    status = "success"
                update_image_status(img_id, 3, status, {"generated": s, "failed": f})

    # ── 6. 一次性提交全量任务，on_result 回调动态保存 ──
    print("[Step 3.2] 开始编辑...")
    edit_backend.edit_batch(
        prompts, img_paths, neg_prompts,
        on_result=on_result,
        num_inference_steps=CONFIG["inference"].get("edit_steps", 50),
        true_cfg_scale=CONFIG["inference"].get("cfg_scale", 5.5),
    )

    # ── 7. 汇总 ──
    total_success = sum(v["success"] for v in _img_stats.values())
    total_failed  = sum(v["failed"]  for v in _img_stats.values())
    print(f"\n✅ [Step 3] 全部完成。")
    print(f"   🟢 成功：{total_success}")
    print(f"   🔴 失败：{total_failed}")
    if total_failed > 0:
        print(f"   ⚠️ 注意：部分图片标记为 FAILED 或 PARTIAL_SUCCESS，请检查日志或重试。")
    print(f"📌 结果保存至：{output_root}")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 4: 填充Q-Score到eval_gt (真正的Batch推理版本)

使用models/QScorer.py的ScoreModel进行批量计算

输出格式:
    eval_gt.task_3_evaluate.score = [退化图obj, 退化图sub]  # 退化图的质量分数
    eval_gt.task_3_evaluate.original_score = [原图obj, 原图sub]  # 原图的质量分数（参考）

注意: 保存的是**预测分数本身**，不是差异值
"""

import gc
import os
import sys
import json
import torch
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Tuple

# 添加项目路径
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from configs.default_config import CONFIG
from models.QScorer import ScoreModel

# 全局模型缓存
_QSCORE_MODEL = None


def get_qscore_model(device: str = "cuda"):
    """加载Q-Score模型（单例）"""
    global _QSCORE_MODEL
    if _QSCORE_MODEL is not None:
        return _QSCORE_MODEL

    model_config = CONFIG.get("model_config", {})
    model_path = model_config.get("scorer_model")

    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError(f"Q-Score模型路径未找到: {model_path}")

    print(f"📦 Loading Q-Score Model: {model_path}")
    _QSCORE_MODEL = ScoreModel.from_pretrained(model_path, device=device)
    _QSCORE_MODEL.eval()

    return _QSCORE_MODEL


def collect_all_tasks(degraded_root: str, force: bool = False) -> List[Dict]:
    """收集所有待处理任务"""
    tasks = []
    folders = [d for d in os.listdir(degraded_root) if os.path.isdir(os.path.join(degraded_root, d))]

    print(f"   🔍 扫描目录: {degraded_root}")
    print(f"   📁 找到 {len(folders)} 个文件夹")

    stats = {
        "total_folders": len(folders),
        "no_metadata": 0,
        "parse_error": 0,
        "total_items": 0,
        "status_not_success": 0,
        "already_has_score": 0,
        "missing_images": 0,
        "valid_tasks": 0
    }

    for img_id in folders:
        img_dir = os.path.join(degraded_root, img_id)
        meta_file = os.path.join(img_dir, "metadata.json")

        if not os.path.exists(meta_file):
            stats["no_metadata"] += 1
            continue

        try:
            with open(meta_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

            stats["total_items"] += len(metadata)

            for item in metadata:
                # 检查status
                if item.get("status") != "success":
                    stats["status_not_success"] += 1
                    continue

                # 检查是否已有score
                if not force and "eval_gt" in item and \
                   "task_3_evaluate" in item["eval_gt"] and \
                   item["eval_gt"]["task_3_evaluate"].get("score") is not None:
                    stats["already_has_score"] += 1
                    continue

                orig_img_path = item.get("original_image")
                deg_img_path = item.get("degraded_image")

                if not orig_img_path or not os.path.exists(orig_img_path):
                    stats["missing_images"] += 1
                    continue
                if not deg_img_path or not os.path.exists(deg_img_path):
                    stats["missing_images"] += 1
                    continue

                tasks.append({
                    "img_id": img_id,
                    "plan_id": item["id"],
                    "orig_path": orig_img_path,
                    "deg_path": deg_img_path,
                    "meta_file": meta_file,
                    "item": item
                })
                stats["valid_tasks"] += 1

        except Exception as e:
            stats["parse_error"] += 1
            print(f"   ⚠️ Error reading {meta_file}: {e}")
            continue

    # 打印统计信息
    print(f"\n   📊 扫描统计:")
    print(f"      总文件夹: {stats['total_folders']}")
    print(f"      缺少metadata: {stats['no_metadata']}")
    print(f"      解析错误: {stats['parse_error']}")
    print(f"      总metadata条目: {stats['total_items']}")
    print(f"      状态非success: {stats['status_not_success']}")
    print(f"      已有score（跳过）: {stats['already_has_score']}")
    print(f"      图像路径缺失: {stats['missing_images']}")
    print(f"      ✅ 有效任务: {stats['valid_tasks']}")

    if stats["already_has_score"] > 0 and not force:
        print(f"\n   💡 提示: 使用 --force 可重新计算已有score")

    return tasks


@torch.no_grad()
def batch_compute_qscore(
    model: ScoreModel,
    tasks: List[Dict],
    batch_size: int = 32
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """
    真正的批量计算Q-Score

    Args:
        model: ScoreModel实例
        tasks: 任务列表
        batch_size: 批量大小

    Returns:
        List[Tuple]: [((deg_obj, deg_sub), (orig_obj, orig_sub)), ...]
        - 第一个元组是退化图分数
        - 第二个元组是原图分数（作为参考）
    """
    print(f"   🚀 Computing Q-Scores for {len(tasks)} items (batch_size={batch_size})...")

    # 收集图像路径（不预加载，由 QScorer 内部按批次加载以节省内存）
    print("   📂 Collecting image paths...")
    orig_paths = []
    deg_paths = []
    valid_indices = []

    for idx, task in enumerate(tasks):
        if os.path.exists(task["orig_path"]) and os.path.exists(task["deg_path"]):
            orig_paths.append(task["orig_path"])
            deg_paths.append(task["deg_path"])
            valid_indices.append(idx)
        else:
            print(f"   ⚠️ Missing images for {task['plan_id']}, skipping")
            orig_paths.append(None)
            deg_paths.append(None)

    # 初始化结果（所有任务）
    results = [((None, None), (None, None))] * len(tasks)

    # 过滤有效路径
    valid_orig = [p for p in orig_paths if p is not None]  # 路径列表
    valid_deg = [p for p in deg_paths if p is not None]    # 路径列表

    if not valid_orig:
        print("   ⚠️ No valid images to process")
        return results

    print(f"   ✅ Loaded {len(valid_orig)} valid image pairs")

    # === 批量计算退化图分数 ===
    print(f"\n   📊 Computing Degraded Image Scores...")

    # 退化图 - 主观分数
    print(f"      🔹 Subjective scores (degraded)...")
    sub_scores_deg = []
    for i in tqdm(range(0, len(valid_deg), batch_size), desc="Deg-Sub", unit="batch"):
        batch_imgs = valid_deg[i:i + batch_size]
        batch_tasks = ["score_sub"] * len(batch_imgs)

        try:
            batch_scores = model.predict_score_batch(batch_imgs, batch_tasks)
            sub_scores_deg.extend(batch_scores)
        except Exception as e:
            print(f"   ⚠️ Batch {i//batch_size + 1} error: {e}")
            sub_scores_deg.extend([None] * len(batch_imgs))

    # 退化图 - 客观分数
    print(f"      🔹 Objective scores (degraded)...")
    obj_scores_deg = []
    for i in tqdm(range(0, len(valid_deg), batch_size), desc="Deg-Obj", unit="batch"):
        batch_imgs = valid_deg[i:i + batch_size]
        batch_tasks = ["score_obj"] * len(batch_imgs)

        try:
            batch_scores = model.predict_score_batch(batch_imgs, batch_tasks)
            obj_scores_deg.extend(batch_scores)
        except Exception as e:
            print(f"   ⚠️ Batch {i//batch_size + 1} error: {e}")
            obj_scores_deg.extend([None] * len(batch_imgs))

    # === 批量计算原图分数（参考用） ===
    print(f"\n   📊 Computing Original Image Scores (reference)...")

    # 原图 - 主观分数
    print(f"      🔹 Subjective scores (original)...")
    sub_scores_orig = []
    for i in tqdm(range(0, len(valid_orig), batch_size), desc="Orig-Sub", unit="batch"):
        batch_imgs = valid_orig[i:i + batch_size]
        batch_tasks = ["score_sub"] * len(batch_imgs)

        try:
            batch_scores = model.predict_score_batch(batch_imgs, batch_tasks)
            sub_scores_orig.extend(batch_scores)
        except Exception as e:
            print(f"   ⚠️ Batch {i//batch_size + 1} error: {e}")
            sub_scores_orig.extend([None] * len(batch_imgs))

    # 原图 - 客观分数
    print(f"      🔹 Objective scores (original)...")
    obj_scores_orig = []
    for i in tqdm(range(0, len(valid_orig), batch_size), desc="Orig-Obj", unit="batch"):
        batch_imgs = valid_orig[i:i + batch_size]
        batch_tasks = ["score_obj"] * len(batch_imgs)

        try:
            batch_scores = model.predict_score_batch(batch_imgs, batch_tasks)
            obj_scores_orig.extend(batch_scores)
        except Exception as e:
            print(f"   ⚠️ Batch {i//batch_size + 1} error: {e}")
            obj_scores_orig.extend([None] * len(batch_imgs))

    # === 组装结果 ===
    print(f"\n   🧮 Assembling results...")
    for i, valid_idx in enumerate(valid_indices):
        try:
            sub_deg = sub_scores_deg[i]
            obj_deg = obj_scores_deg[i]
            sub_orig = sub_scores_orig[i]
            obj_orig = obj_scores_orig[i]

            # 跳过无效分数
            if None in [sub_deg, obj_deg, sub_orig, obj_orig]:
                continue

            # 保存退化图分数和原图分数
            deg_scores = (round(float(obj_deg), 4), round(float(sub_deg), 4))
            orig_scores = (round(float(obj_orig), 4), round(float(sub_orig), 4))

            results[valid_idx] = (deg_scores, orig_scores)

        except Exception as e:
            print(f"   ⚠️ Error processing task {valid_idx}: {e}")
            continue

    return results


def fill_qscore_to_eval_gt(force: bool = False, batch_size: int = 32, device: str = "cuda"):
    """主函数：填充Q-Score到eval_gt"""
    degraded_root = CONFIG["paths"].get("degraded_root") or CONFIG["paths"]["output_root"]

    print(f"[Step 4] 扫描退化数据: {degraded_root}")

    # 加载模型
    try:
        model = get_qscore_model(device)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 收集所有任务
    print("   📊 Collecting tasks...")
    tasks = collect_all_tasks(degraded_root, force)

    if not tasks:
        print("✅ 无需处理的任务")
        return

    print(f"   找到 {len(tasks)} 个待处理任务")

    # 批量计算
    scores = batch_compute_qscore(model, tasks, batch_size)

    # 保存结果
    print("\n   💾 Saving scores to metadata...")
    modified_files = {}  # {meta_file: [items]}

    for task, score_pair in zip(tasks, scores):
        deg_scores, orig_scores = score_pair

        # 跳过无效结果
        if deg_scores[0] is None or orig_scores[0] is None:
            continue

        # 填充到item
        item = task["item"]
        if "eval_gt" not in item:
            item["eval_gt"] = {}
        if "task_3_evaluate" not in item["eval_gt"]:
            item["eval_gt"]["task_3_evaluate"] = {}

        # 保存退化图的分数（主要用于评估）
        item["eval_gt"]["task_3_evaluate"]["score"] = [deg_scores[0], deg_scores[1]]  # [obj, sub]

        # 保存原图的分数（参考用）
        item["eval_gt"]["task_3_evaluate"]["original_score"] = [orig_scores[0], orig_scores[1]]  # [obj, sub]

        # 记录需要保存的文件
        meta_file = task["meta_file"]
        if meta_file not in modified_files:
            # 重新读取完整metadata
            with open(meta_file, 'r', encoding='utf-8') as f:
                modified_files[meta_file] = json.load(f)

        # 更新对应的item
        for idx, meta_item in enumerate(modified_files[meta_file]):
            if meta_item.get("id") == task["plan_id"]:
                modified_files[meta_file][idx] = item
                break

    # 批量写入文件
    stats = {"success": 0, "failed": 0}
    for meta_file, metadata in tqdm(modified_files.items(), desc="Writing files"):
        try:
            with open(meta_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            stats["success"] += 1
        except Exception as e:
            print(f"   ⚠️ 保存失败: {meta_file} - {e}")
            stats["failed"] += 1

    print(f"\n[Step 4] 完成")
    print(f"   总任务: {len(tasks)}")
    print(f"   有效分数: {sum(1 for s in scores if s[0][0] is not None)}")
    print(f"   成功保存: {stats['success']} 个文件")
    print(f"   失败: {stats['failed']} 个文件")
    print(f"\n   📝 数据格式:")
    print(f"      eval_gt.task_3_evaluate.score = [退化图obj, 退化图sub]")
    print(f"      eval_gt.task_3_evaluate.original_score = [原图obj, 原图sub]")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 4: Fill Q-Score to eval_gt")
    parser.add_argument("--config", type=str,
                       default="/mnt/shared-storage-user/liwenzhe/SCI-QEdit/src/configs/api_config.json",
                       help="配置文件路径")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="批量推理的batch size")
    parser.add_argument("--device", type=str, default="cuda",
                       help="设备 (cuda/cpu)")
    parser.add_argument("--force", action="store_true",
                       help="强制重新计算已有score")
    args = parser.parse_args()

    from configs.default_config import load_config_from_file
    load_config_from_file(args.config)

    fill_qscore_to_eval_gt(args.force, args.batch_size, args.device)

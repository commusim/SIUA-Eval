#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1.2: 使用SA2VA检测Bbox并填充到eval_gt

流程：
1. 读取sa2va_prompts.json
2. 批量调用SA2VA模型在原图上检测
3. 将bbox映射到退化图坐标系
4. 保存可视化对比图
5. 填充到eval_gt.task_3_evaluate.bbox
"""

import gc
import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image, ImageDraw
from transformers import AutoTokenizer, AutoModel

# 添加项目路径
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from configs.default_config import CONFIG

# 全局模型缓存
_SA2VA_MODEL = None


def get_sa2va_model(model_path: str):
    """加载SA2VA模型（单例）"""
    global _SA2VA_MODEL
    if _SA2VA_MODEL is not None:
        return _SA2VA_MODEL

    print(f"📦 Loading SA2VA Model: {model_path}")
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True
    ).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
    _SA2VA_MODEL = (model, tokenizer)
    return _SA2VA_MODEL


def unload_sa2va_model():
    """显式卸载 SA2VA 模型，释放 GPU 显存"""
    global _SA2VA_MODEL
    if _SA2VA_MODEL is None:
        return
    print("   🗑️ 卸载 SA2VA 模型...")
    model, tokenizer = _SA2VA_MODEL
    model = model.to('cpu')
    del model, tokenizer
    _SA2VA_MODEL = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_bbox_from_mask(mask) -> list[int] | None:
    """从二值化mask中提取bounding box"""
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        return None
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    return [int(x_min), int(y_min), int(x_max), int(y_max)]


def save_global_comparison(save_dir, pid, idx, orig_full, deg_full, bbox_deg, score=None):
    """保存全局对比图"""
    ow, oh = orig_full.size
    dw, dh = deg_full.size

    if dw == 0 or dh == 0:
        return None

    ratio_x = ow / dw
    ratio_y = oh / dh

    x1, y1, x2, y2 = bbox_deg
    # 反推原图坐标用于绘制
    bbox_orig = (int(x1 * ratio_x), int(y1 * ratio_y), int(x2 * ratio_x), int(y2 * ratio_y))
    bbox_orig = (
        max(0, bbox_orig[0]), max(0, bbox_orig[1]),
        min(ow, bbox_orig[2]), min(oh, bbox_orig[3])
    )

    # 可视化缩放逻辑
    max_display_width = 1200
    scale_o = min(1.0, max_display_width / ow)
    scale_d = min(1.0, max_display_width / dw)

    new_w_o, new_h_o = int(ow * scale_o), int(oh * scale_o)
    new_w_d, new_h_d = int(dw * scale_d), int(dh * scale_d)

    target_h = min(new_h_o, new_h_d)
    if target_h == 0:
        target_h = 1

    final_w_o = int(new_w_o * (target_h / new_h_o))
    final_w_d = int(new_w_d * (target_h / new_h_d))

    img_o_resized = orig_full.resize((final_w_o, target_h), Image.Resampling.LANCZOS)
    img_d_resized = deg_full.resize((final_w_d, target_h), Image.Resampling.LANCZOS)

    # 计算缩放后的Box坐标
    sx_o = final_w_o / ow
    sy_o = target_h / oh
    box_o_scaled = (
        int(bbox_orig[0] * sx_o), int(bbox_orig[1] * sy_o),
        int(bbox_orig[2] * sx_o), int(bbox_orig[3] * sy_o)
    )

    sx_d = final_w_d / dw
    sy_d = target_h / dh
    box_d_scaled_local = (
        int(bbox_deg[0] * sx_d), int(bbox_deg[1] * sy_d),
        int(bbox_deg[2] * sx_d), int(bbox_deg[3] * sy_d)
    )

    gap = 10
    canvas_w = final_w_o + final_w_d + gap
    canvas_h = target_h
    canvas = Image.new('RGB', (canvas_w, canvas_h), color='white')
    canvas.paste(img_o_resized, (0, 0))
    offset_x = final_w_o + gap
    canvas.paste(img_d_resized, (offset_x, 0))

    draw = ImageDraw.Draw(canvas)

    # Draw on Original (Green)
    draw.rectangle(box_o_scaled, outline='green', width=4)
    draw.text((box_o_scaled[0], max(0, box_o_scaled[1]-20)), f"Region #{idx} (Ref)", fill='green')

    # Draw on Degraded (Red)
    box_d_scaled_global = (
        box_d_scaled_local[0] + offset_x, box_d_scaled_local[1],
        box_d_scaled_local[2] + offset_x, box_d_scaled_local[3]
    )
    draw.rectangle(box_d_scaled_global, outline='red', width=4)
    score_txt = f"BBox" if score is None else f"Score: {score:.4f}"
    draw.text((box_d_scaled_global[0], max(0, box_d_scaled_global[1]-20)), f"Region #{idx} | {score_txt}", fill='red')

    draw.line([(final_w_o, 0), (final_w_o, canvas_h)], fill='gray', width=2)

    filename = f"{pid}_{idx}_bbox_compare.jpg"
    path = os.path.join(save_dir, filename)
    canvas.save(path, quality=90)
    return filename


@torch.no_grad()
def process_folder_batch(folder, sa2va_model, tokenizer, sa2va_prompts_dict, batch_size=8):
    """处理单个文件夹（批量推理）"""
    meta_file = os.path.join(folder, "metadata.json")
    if not os.path.exists(meta_file):
        return {"status": "skipped", "reason": "no metadata"}

    with open(meta_file, 'r', encoding='utf-8') as f:
        records = json.load(f)

    valid = [r for r in records if r.get("status") == "success" and r.get("degraded_image")]
    if not valid:
        return {"status": "skipped", "reason": "no valid records"}

    compare_dir = os.path.join(folder, "sa2va_bbox_compare")
    os.makedirs(compare_dir, exist_ok=True)

    # 收集任务
    tasks = []
    for r in valid:
        pid = r["id"]
        deg_path = r["degraded_image"]
        ori_path = r["original_image"]

        if not os.path.exists(deg_path) or not os.path.exists(ori_path):
            continue

        # 获取SA2VA Prompt
        prompt_candidate = None
        if isinstance(sa2va_prompts_dict.get(pid), dict):
            prompt_candidate = sa2va_prompts_dict[pid].get("sa2va_prompt")
        elif isinstance(sa2va_prompts_dict.get(pid), str):
            prompt_candidate = sa2va_prompts_dict[pid]

        if not prompt_candidate:
            prompt_candidate = r.get("instruction_used", "")

        txt = prompt_candidate.lower().strip(".")
        if not txt:
            continue

        tasks.append({
            "pid": pid,
            "deg_path": deg_path,
            "ori_path": ori_path,
            "prompt": txt,
            "record": r
        })

    if not tasks:
        return {"status": "skipped", "reason": "no tasks"}

    # 批量推理SA2VA
    all_masks = []
    print(f"   🚀 Running SA2VA on {len(tasks)} items...")

    for i in range(0, len(tasks), batch_size):
        batch = tasks[i:i+batch_size]
        for t in batch:
            try:
                # 输入原图
                img = Image.open(t["ori_path"]).convert("RGB")

                prompt_tpl = "<image>Could you please segment the region described by: '{}'? Please respond with interleaved segmentation masks for the corresponding parts."
                q = prompt_tpl.format(t["prompt"])

                ret = sa2va_model.predict_forward(
                    image=img,
                    text=q,
                    past_text='',
                    mask_prompts=None,
                    tokenizer=tokenizer
                )

                masks = ret.get('prediction_masks', [])
                if not masks:
                    print(f"   ⚠️ No mask for {t['pid']}")

                all_masks.append(masks)

                # 立即释放中间变量，防止 GPU 显存累积
                del img, ret

            except Exception as e:
                print(f"   ❌ Error processing {t['pid']}: {e}")
                all_masks.append([])

        # 每个 batch 结束后清理 GPU 缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 处理坐标映射和可视化
    modified = False
    for t, masks in zip(tasks, all_masks):
        pid = t["pid"]
        record = t["record"]

        if not masks or len(masks) == 0:
            continue

        # 加载图像
        orig_img = Image.open(t["ori_path"]).convert("RGB")
        deg_img = Image.open(t["deg_path"]).convert("RGB")

        ow, oh = orig_img.size
        dw, dh = deg_img.size

        if ow == 0 or oh == 0:
            continue

        scale_x = dw / ow
        scale_y = dh / oh

        # 处理第一个mask
        m = masks[0]
        m_arr = m[0] if m.ndim == 3 else m

        # 获取原图bbox
        bbox_orig = get_bbox_from_mask(m_arr)
        if not bbox_orig:
            continue

        x1, y1, x2, y2 = bbox_orig

        if x1 >= x2 or y1 >= y2:
            continue

        # 映射到退化图坐标
        bbox_deg = (
            int(x1 * scale_x), int(y1 * scale_y),
            int(x2 * scale_x), int(y2 * scale_y)
        )

        # 边界钳制
        bbox_deg = (
            max(0, bbox_deg[0]), max(0, bbox_deg[1]),
            min(dw, bbox_deg[2]), min(dh, bbox_deg[3])
        )

        if bbox_deg[0] >= bbox_deg[2] or bbox_deg[1] >= bbox_deg[3]:
            continue

        # 保存可视化
        save_global_comparison(
            compare_dir, pid, 0,
            orig_img, deg_img,
            bbox_deg, score=None
        )

        # 填充到eval_gt
        if "eval_gt" not in record:
            record["eval_gt"] = {}
        if "task_3_evaluate" not in record["eval_gt"]:
            record["eval_gt"]["task_3_evaluate"] = {}

        record["eval_gt"]["task_3_evaluate"]["bbox"] = list(bbox_deg)
        modified = True

        # 立即释放图片对象
        del orig_img, deg_img

    # 保存更新后的metadata
    if modified:
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

    return {"status": "completed", "count": len(tasks), "modified": modified}


def fill_bbox_to_eval_gt(sa2va_model_path: str, force: bool = False, batch_size: int = 8):
    """主函数：填充bbox到eval_gt"""
    degraded_root = CONFIG["paths"].get("degraded_root") or CONFIG["paths"]["output_root"]

    print(f"[Step 1.2] 扫描退化数据: {degraded_root}")
    print(f"[Step 1.2] SA2VA Model: {sa2va_model_path}")

    # 加载模型
    try:
        sa2va_model, tokenizer = get_sa2va_model(sa2va_model_path)
    except Exception as e:
        print(f"❌ SA2VA模型加载失败: {e}")
        return

    stats = {"total": 0, "success": 0, "failed": 0, "skipped": 0}

    folders = [d for d in os.listdir(degraded_root) if os.path.isdir(os.path.join(degraded_root, d))]

    for img_id in tqdm(folders, desc="处理图像文件夹"):
        img_dir = os.path.join(degraded_root, img_id)

        # 读取sa2va_prompts.json
        sa2va_prompts_file = os.path.join(img_dir, "sa2va_prompts.json")
        sa2va_prompts_dict = {}
        if os.path.exists(sa2va_prompts_file):
            try:
                with open(sa2va_prompts_file, 'r', encoding='utf-8') as f:
                    sa2va_prompts_dict = json.load(f)
            except:
                pass

        # 检查是否需要处理
        if not force:
            meta_file = os.path.join(img_dir, "metadata.json")
            if os.path.exists(meta_file):
                try:
                    with open(meta_file, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)

                    # 检查是否所有成功记录都有bbox
                    all_have_bbox = True
                    for item in metadata:
                        if item.get("status") == "success":
                            if "eval_gt" not in item or \
                               "task_3_evaluate" not in item["eval_gt"] or \
                               item["eval_gt"]["task_3_evaluate"].get("bbox") is None:
                                all_have_bbox = False
                                break

                    if all_have_bbox:
                        stats["skipped"] += 1
                        continue
                except:
                    pass

        try:
            result = process_folder_batch(
                img_dir, sa2va_model, tokenizer,
                sa2va_prompts_dict, batch_size
            )

            if result["status"] == "completed":
                stats["total"] += result["count"]
                if result.get("modified"):
                    stats["success"] += result["count"]
            elif result["status"] == "skipped":
                stats["skipped"] += 1

        except Exception as e:
            print(f"   ❌ {img_id} 处理失败: {e}")
            stats["failed"] += 1

    print(f"\n[Step 1.2] 完成")
    print(f"   总样本: {stats['total']}")
    print(f"   成功填充: {stats['success']}")
    print(f"   跳过: {stats['skipped']}")
    print(f"   失败: {stats['failed']}")

    # 任务完成后卸载模型，释放 GPU 显存
    unload_sa2va_model()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="/mnt/shared-storage-user/liwenzhe/SCI-QEdit/src/configs/api_config.json")
    parser.add_argument("--sa2va_model", type=str,
                        default="/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--ByteDance--Sa2VA-InternVL3-8B")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from configs.default_config import load_config_from_file
    load_config_from_file(args.config)

    fill_bbox_to_eval_gt(args.sa2va_model, args.force, args.batch_size)

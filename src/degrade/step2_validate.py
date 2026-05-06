# degrade/step2_validate.py

import os
import json
import random
import threading
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from configs.default_config import CONFIG
from utils.manifest_manager import update_image_status, batch_update_statuses, load_manifest

# 【核心重构 v6】三轴评估：可执行性(F) × 可察觉性(D) × 可还原性(R)
# IUA 退化-原图对构造核心约束：
#   编辑结果无论是”科学上错误”还是”视觉上损坏”均可接受
#   关键是：专家能察觉到异常，且能从上下文/知识推断出原始正确状态
PLAN_SELECTION_PROMPT_TPL = (
    "### Role & Objective\n"
    "You are a **Scientific Image IUA Benchmark Constructor**. Your task is to select the **ONE** best editing plan from the provided candidates for operation type '{op_type}' based on the ATTACHED IMAGE.\n"
    "The goal is to construct a benchmark pair (Degraded Image <-> Original Image) where the degradation represents a **Scientific Logical Error** that is detectable and restorable.\n\n"

    "### Evaluation Framework (The FDRS Criteria)\n"
    "Evaluate candidates against the following four axes. A valid plan MUST pass ALL of them.\n\n"

    "1. **Axis F: Visual Feasibility (Hard Constraint)**\n"
    "   - **Context:** Imagine an AI painter who can draw/erase shapes perfectly but **CANNOT read or write text**.\n"
    "   - **F1 (Locate):** Can the target be located by visual cues (shape, color, position) alone?\n"
    "   - **F2 (Execute):** Can the change be executed with painting strokes (no text/symbol rendering)?\n"
    "   - **Zero Tolerance:** Any plan touching text characters, axis labels, atom symbols, or formula strings is **INVALID**.\n\n"

    "2. **Axis D: Detectable Anomaly**\n"
    "   - **D1 (Noticeable):** Is the error obvious to a trained expert (not a 1-pixel change)?\n"
    "   - **D2 (Descriptable):** Can the expert explicitly name/describe the specific element that differs?\n"
    "   - **D3 (Scientific Nature):** Is it a **Scientific Logical Error** (e.g., physical impossibility, data inconsistency) rather than purely aesthetic?\n\n"

    "3. **Axis R: Restorable Original (Critical)**\n"
    "   - **Requirement:** The correct original state must be recoverable from the degraded image.\n"
    "   - **Mechanism:** Restoration must be possible via **Visual Context** (e.g., intersecting curves), **Domain Knowledge** (e.g., Kirchhoff's laws), or **Caption/Legend**.\n"
    "   - **Rejection:** If none of these mechanisms allow reconstruction, discard.\n\n"

    "4. **Axis S: Substantive Loss**\n"
    "   - **S1 (Core Info):** Does the edit alter a key element conveying core scientific information?\n"
    "   - **S2 (Misleading):** Would the edit cause a reader to draw an **incorrect conclusion**?\n\n"

    "### Final Selection Logic\n"
    "1. **Filter:** Discard any candidate failing Axis F, D, R, or S.\n"
    "2. **Select:** From the remaining candidates, choose the one creating the **most severe** scientific logical error.\n"
    "3. **Fallback:** If no candidates meet ALL criteria, output **NONE**.\n\n"

    "--- YOUR TASK ---\n"
    "Examine the attached image now. Use it to verify F1, D1, R1 against visual evidence.\n"
    "Operation Type: {op_type}\n"
    "Candidates:\n{candidates_str}\n\n"

    "Output ONLY: an integer index (e.g., 0, 1, 2) or the word NONE. No explanation."
)

def format_candidate_list(plans: List[Dict]) -> str:
    """将计划列表格式化为 Prompt 可读的字符串，包含位置信息以支持视觉定位"""
    lines = []
    for i, p in enumerate(plans):
        # 提取位置字段（SWAP 用 location_a/b，其他用 location）
        if p.get('operation_type') == 'SWAP':
            loc = f"A={p.get('location_a', 'N/A')} | B={p.get('location_b', 'N/A')}"
        else:
            loc = p.get('location', 'N/A')
            # 若 location 是坐标列表，转为简洁字符串
            if isinstance(loc, list):
                loc = f"coords {loc}"
        line = (
            f"[{i}] Target: '{p.get('target_description', 'N/A')}' | "
            f"Location: {loc} | "
            f"Change: '{p.get('original_value', 'N/A')} -> {p.get('wrong_value', 'N/A')}' | "
            f"Inst: {p.get('surgical_instruction', '')}"
        )
        lines.append(line)
    return "\n".join(lines)

def run_step2(chat_backend, workdir_root, force=False):
    """
    【编辑前优选】Step 2: Global Selection per Operation Type
    【重构策略】：
    1. 扫描阶段：将所有图片的所有操作类型任务展平到一个列表中 (tasks)。
    2. 推理阶段：一次性调用 generate_batch 处理所有任务。
    3. 后处理阶段：将结果按图片聚合、截断并保存。
    """
    root = workdir_root
    if not os.path.exists(root):
        print(f"[Step 2] 工作目录不存在：{root}")
        return

    manifest = load_manifest()
    input_dir = CONFIG["paths"]["input_images"]
    
    # 定义操作类型优先级 (VISUAL GEOMETRY FIRST)
    OP_TYPES = ["MODIFY", "REMOVE", "SWAP", "ADD"] 
    max_samples = CONFIG.get("strategy", {}).get("max_final_samples", 8)

    print("[Step 2] 正在扫描并构建按类型分组的候选集...")

    tasks = []
    file_buffers = {}
    skipped_count = 0

    for img_id in os.listdir(root):
        dir_path = os.path.join(root, img_id)
        s1_file = os.path.join(dir_path, "step1_plans.json")
        if not os.path.exists(s1_file):
            continue
            
        s2_output_file = os.path.join(dir_path, "step2_validated.json")
        
        # 断点续跑检查
        if not force and os.path.exists(s2_output_file):
            if manifest["images"].get(img_id, {}).get("steps", {}).get("2", {}).get("status") == "success":
                skipped_count += 1
                continue
        
        # 加载原图路径
        orig_img_path = None
        possible_orig_paths = [
            os.path.join(input_dir, f"{img_id}.png"),
            os.path.join(input_dir, f"{img_id}.jpg"),
        ]
        orig_img_path = next((p for p in possible_orig_paths if os.path.exists(p)), None)

        if not orig_img_path:
            update_image_status(img_id, 2, "failed", {"error": "Original image not found"})
            continue
        
        try:
            with open(s1_file, 'r', encoding='utf-8') as f:
                all_plans = json.load(f)
        except Exception as e:
            update_image_status(img_id, 2, "failed", {"error": str(e)})
            continue
            
        if not all_plans:
            continue

        file_buffers[img_id] = {
            "output_file": s2_output_file,
            "img_id": img_id
        }

        # --- 核心逻辑：按操作类型聚类 ---
        groups = {op: [] for op in OP_TYPES}
        for p in all_plans:
            op = p.get('operation_type', 'MODIFY')
            if op in groups:
                groups[op].append(p)
            else:
                groups['MODIFY'].append(p)
        
        # 为每个非空的组创建扁平化任务
        for op_type, candidates in groups.items():
            if not candidates:
                continue
            
            # 预采样防止 Context 过长
            if len(candidates) > 15:
                candidates = random.sample(candidates, 15)
            
            candidates_str = format_candidate_list(candidates)
            prompt = PLAN_SELECTION_PROMPT_TPL.format(op_type=op_type, candidates_str=candidates_str)
            
            tasks.append({
                "img_id": img_id,
                "op_type": op_type,
                "candidates": candidates,
                "prompt": prompt,
                "image_path": orig_img_path
            })

    if skipped_count > 0:
        print(f"   ℹ️ 已跳过 {skipped_count} 个已完成的任务。")

    if not tasks:
        print("[Step 2] 无待优选任务。")
        for img_id in file_buffers:
             if os.path.exists(file_buffers[img_id]["output_file"]):
                 current_status = manifest["images"].get(img_id, {}).get("steps", {}).get("2", {}).get("status")
                 if current_status != "success":
                     update_image_status(img_id, 2, "success", {"note": "Verified from existing file"})
        return

    print(f"[Step 2] 构建了 {len(tasks)} 个优选任务 (覆盖 {len(file_buffers)} 张图)，开始全局对比选择...")

    # 一步到位：直接标记为 processing
    batch_update_statuses([(img_id, "processing", None) for img_id in file_buffers], 2)

    # === 预计算每张图的任务总数 ===
    total_per_img = {}
    for t in tasks:
        total_per_img[t["img_id"]] = total_per_img.get(t["img_id"], 0) + 1

    _img_locks = {img_id: threading.Lock() for img_id in file_buffers}
    _global_lock = threading.Lock()
    final_results_per_image = {img_id: [] for img_id in file_buffers}
    _completed_count = {img_id: 0 for img_id in total_per_img}
    _success_count = [0]
    _fail_count = [0]

    def _flush_and_finalize(img_id: str, output_file: str):
        """在 _img_locks[img_id] 持有状态下调用：写文件，若所有任务完成则更新 manifest。"""
        plans_now = final_results_per_image[img_id]
        if len(plans_now) > max_samples:
            order_map = {op: i for i, op in enumerate(OP_TYPES)}
            plans_now = sorted(
                plans_now,
                key=lambda x: order_map.get(x.get('operation_type'), 99)
            )[:max_samples]
            final_results_per_image[img_id] = plans_now

        try:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(plans_now, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"   ⚠️ 写文件失败 {img_id}: {e}")

        _completed_count[img_id] += 1
        if _completed_count[img_id] == total_per_img.get(img_id, 0):
            final_plans = final_results_per_image[img_id]
            status = "success" if final_plans else "failed"
            update_image_status(img_id, 2, status, {
                "plans_count": len(final_plans),
                "discarded_count": total_per_img.get(img_id, 0) - len(final_plans),
                "method": "LLM_Visual_Grounded_v4",
            })

    def _discard_task(img_id: str, op_type: str, output_file: str, reason: str):
        """丢弃某操作类型，仅更新计数和 manifest（不写入任何计划）。"""
        with _img_locks[img_id]:
            _completed_count[img_id] += 1
            if _completed_count[img_id] == total_per_img.get(img_id, 0):
                final_plans = final_results_per_image[img_id]
                # 若已有其他操作类型的结果，仍写入文件（避免丢失）
                if final_plans:
                    try:
                        os.makedirs(os.path.dirname(output_file), exist_ok=True)
                        with open(output_file, 'w', encoding='utf-8') as f:
                            json.dump(final_plans, f, indent=2, ensure_ascii=False)
                    except Exception as e:
                        print(f"   ⚠️ 写文件失败 {img_id}: {e}")
                status = "success" if final_plans else "failed"
                update_image_status(img_id, 2, status, {
                    "plans_count": len(final_plans),
                    "discarded_count": total_per_img.get(img_id, 0) - len(final_plans),
                    "method": "LLM_Visual_Grounded_v4",
                })

    def on_result(idx, resp):
        import re as _re
        task = tasks[idx]
        img_id = task["img_id"]
        op_type = task["op_type"]
        candidates = task["candidates"]
        output_file = file_buffers[img_id]["output_file"]

        # 🔒 防御空候选
        if not candidates:
            print(f"   ❌ {img_id} [{op_type}]: 候选列表为空，跳过。")
            with _global_lock:
                _fail_count[0] += 1
            _discard_task(img_id, op_type, output_file, "empty candidates")
            return

        resp_stripped = resp.strip().upper()

        # 检查是否为 NONE（LLM 判定无可行方案）
        if _re.search(r'\bNONE\b', resp_stripped):
            print(f"   🚫 {img_id} [{op_type}]: LLM 判定无可行方案，丢弃该操作类型。")
            with _global_lock:
                _fail_count[0] += 1
            _discard_task(img_id, op_type, output_file, "NONE from LLM")
            return

        # 尝试解析整数索引（支持两位数 10-14）
        try:
            m = _re.search(r'\d+', resp.strip())
            if not m:
                raise ValueError("响应中未找到数字")
            selected_idx = int(m.group())
            if not (0 <= selected_idx < len(candidates)):
                raise ValueError(f"索引 {selected_idx} 超出范围 [0, {len(candidates)-1}]")

            best_plan = candidates[selected_idx]
            best_plan['selection_reason'] = f"LLM selected index {selected_idx} for '{op_type}'"
            best_plan['impact_score'] = 'AUTO'
            with _global_lock:
                _success_count[0] += 1

        except Exception as e:
            # 解析失败 → 直接丢弃，不 fallback 到 candidates[0]
            print(f"   ⚠️ {img_id} [{op_type}]: 响应解析失败（{e}），丢弃（响应: '{resp.strip()[:30]}'）。")
            with _global_lock:
                _fail_count[0] += 1
            _discard_task(img_id, op_type, output_file, f"parse error: {e}")
            return

        # ── 追加计划并写文件 ──
        with _img_locks[img_id]:
            final_results_per_image[img_id].append(best_plan)
            _flush_and_finalize(img_id, output_file)

    prompts = [t["prompt"] for t in tasks]
    images_list = [[t["image_path"]] for t in tasks]

    try:
        chat_backend.generate_batch(prompts, images_list, on_result=on_result,
                                    temperature=0.0, max_new_tokens=10)
    except Exception as e:
        print(f"\n❌ [Step 2] 批量推理失败：{e}")
        batch_update_statuses([(img_id, "failed", {"error": str(e)}) for img_id in file_buffers], 2)
        return

    success_imgs = sum(1 for img_id in file_buffers if final_results_per_image[img_id])
    print(f"\n[Step 2] 优选完成：成功 {_success_count[0]} 类，失败/降级 {_fail_count[0]} 类。")
    print(f"\n✅ [Step 2] 全部完成。采用 **视觉逻辑优先 (Visual-Logic First)** 策略。")
    print(f"📌 {success_imgs} 张图现在拥有精选计划。")
    print(f"🚀 下一步请运行 Step 3 进行实际图像编辑。")
# src/utils/mainfest_manager
import os
import json
import threading
from configs.default_config import CONFIG

LOCK = threading.Lock()

def load_manifest():
    path = CONFIG["paths"]["global_manifest"]
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print("⚠️ Manifest corrupted, resetting...")
            return {"images": {}, "summary": {"total": 0, "completed_steps": {}}}
    return {"images": {}, "summary": {"total": 0, "completed_steps": {}}}

def save_manifest(data):
    path = CONFIG["paths"]["global_manifest"]
    with LOCK:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

def batch_update_statuses(updates: list, step):
    """
    批量更新图像状态 —— 一次读/改/写 替代 N 次读/改/写。

    Args:
        updates: [(image_id, status, details), ...]  details 可为 None
        step:    步骤编号或字符串，与 update_image_status 保持一致
    """
    if not updates:
        return
    step_key = str(step) if str(step).startswith("step_") else f"step_{step}"
    path = CONFIG["paths"]["global_manifest"]

    with LOCK:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except Exception:
                data = {"images": {}, "summary": {"total": 0, "completed_steps": {}}}
        else:
            data = {"images": {}, "summary": {"total": 0, "completed_steps": {}}}

        for image_id, status, details in updates:
            if image_id not in data["images"]:
                data["images"][image_id] = {"steps": {}}
            data["images"][image_id]["steps"][step_key] = {
                "status": status,
                "details": details or {}
            }

        # 只统计一次，而不是每次写入都重新扫描全表
        data["summary"]["completed_steps"][step_key] = sum(
            1 for img in data["images"].values()
            if img.get("steps", {}).get(step_key, {}).get("status") == "success"
        )

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


def update_image_status(image_id: str, step: any, status: str, details: dict = None):
    step_key = str(step) if str(step).startswith("step_") else f"step_{step}"
    
    with LOCK:
        path = CONFIG["paths"]["global_manifest"]
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except:
                data = {"images": {}, "summary": {"total": 0, "completed_steps": {}}}
        else:
            data = {"images": {}, "summary": {"total": 0, "completed_steps": {}}}
        
        if image_id not in data["images"]:
            data["images"][image_id] = {"steps": {}}
        
        data["images"][image_id]["steps"][step_key] = {
            "status": status,
            "details": details or {}
        }
        
        if status == 'success':
            current_count = data["summary"]["completed_steps"].get(step_key, 0)
            # 避免重复计数（如果之前已经是 success）
            if data["images"][image_id]["steps"].get(step_key, {}).get("status") != "success" or image_id not in data["images"]:
                 # 简单起见，这里只做覆盖更新，统计逻辑可在最后统一跑一次或依赖外部脚本
                 pass 
            data["summary"]["completed_steps"][step_key] = len([
                img for img in data["images"].values() 
                if img.get("steps", {}).get(step_key, {}).get("status") == "success"
            ])
            
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
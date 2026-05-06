import os
import sys
import json
import threading
from pathlib import Path
from PIL import Image
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
from collections import defaultdict

# 确保路径正确
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from configs.default_config import CONFIG
from models.factory import get_chat_backend
from utils.manifest_manager import load_manifest, update_image_status, save_manifest
from utils.json_parser import safe_json_parse

class BasePromptGenerator:
    def __init__(self, step_name: str, output_filename: str, prompt_template: str):
        self.step_name = step_name
        self.output_filename = output_filename
        self.prompt_template = prompt_template
        self.chat_backend = None

    def format_prompt(self, record: Dict[str, Any]) -> str:
        """格式化 Prompt，子类可重写"""
        try:
            return self.prompt_template.format(**record)
        except KeyError as e:
            return f"Error: Missing key {e} in record."

    def prepare_images(self, record: Dict[str, Any], folder_path: str) -> Optional[List[str]]:
        """
        返回图片路径列表（不加载 PIL 对象）。
        ApiChat._call_single 支持路径字符串，会在调用时按需加载并立即释放。

        返回:
          - List[str]: 路径列表（可为空列表，表示纯文本任务）
          - None: 图片缺失，该任务无法处理
        """
        p_orig = record.get("original_image")
        p_deg = record.get("degraded_image")

        # 纯文本任务
        if not p_orig and not p_deg:
            return []

        paths = []
        for p in [p for p in [p_orig, p_deg] if p]:
            if not os.path.isabs(p):
                p = os.path.join(folder_path, p)
            if os.path.exists(p):
                paths.append(p)

        # 预期有图但一张都没找到，视为严重错误
        if len(paths) == 0:
            return None

        return paths

    def process_response(self, response: str, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        解析模型响应。
        正常：返回业务数据字典。
        异常：返回含 'error' 字段的字典。
        """
        try:
            data = safe_json_parse(response, expected_type='dict')
            data['id'] = record.get('id')

            if 'original_image' in record:
                data['image_paths'] = {
                    "original": record['original_image'],
                    "degraded": record['degraded_image']
                }

            data.pop('error', None)
            data.pop('status', None)
            return data
        except Exception as e:
            return {
                "id": record.get('id'),
                "error": f"Parse Failed: {str(e)}",
                "raw_response": response[:500] if response else "Empty Response",
                "status": "parse_failed"
            }

    def _create_error_result(self, record: Dict[str, Any], error_msg: str) -> Dict[str, Any]:
        """生成标准的错误结果占位符"""
        base = {
            "id": record.get('id'),
            "error": f"Generation Failed: {error_msg}",
            "status": "failed"
        }
        if 'original_image' in record:
            base['image_paths'] = {"original": record['original_image'], "degraded": record['degraded_image']}

        if hasattr(self, 'output_filename') and 'mcq' in self.output_filename:
            base.update({
                "edit_status": "UNKNOWN",
                "question": "Error during generation",
                "options": {"A": "Error", "B": "Error", "C": "Error", "D": "Unable to determine"},
                "correct_option_key": "D"
            })
        elif hasattr(self, 'output_filename') and ('dino' in self.output_filename or 'sa2va' in self.output_filename):
            base['prompt'] = ""

        return base

    def _collect_tasks(self, output_root: str, force: bool) -> Tuple[List[Dict], int]:
        """扫描所有文件夹，扁平化为全局任务列表。"""
        global_tasks = []
        skipped_count = 0

        exclude_dirs = {"image_dataset", "save_steps", "__pycache__", "logs"}
        if not os.path.exists(output_root):
            return [], 0

        folders = sorted([d for d in os.listdir(output_root)
                   if os.path.isdir(os.path.join(output_root, d)) and d not in exclude_dirs])

        print(f"[{self.step_name}] Scanning {len(folders)} folders...")

        for img_id in tqdm(folders, desc="Scanning Folders", leave=False):
            folder_path = os.path.join(output_root, img_id)
            meta_file = os.path.join(folder_path, "metadata.json")
            output_file = os.path.join(folder_path, self.output_filename)

            if not os.path.exists(meta_file):
                continue

            existing_data = {}
            if os.path.exists(output_file):
                try:
                    with open(output_file, 'r', encoding='utf-8') as f:
                        existing_data = json.load(f)
                except Exception:
                    existing_data = {}

            try:
                with open(meta_file, 'r', encoding='utf-8') as f:
                    records = json.load(f)
            except Exception:
                update_image_status(img_id, self.step_name, "failed", details={"error": "meta_read"})
                continue

            has_pending = False
            for r in records:
                if r.get("status") != "success" or not r.get("instruction_used"):
                    continue

                plan_id = r["id"]
                needs_processing = False

                if plan_id not in existing_data:
                    needs_processing = True
                else:
                    result = existing_data[plan_id]
                    if result.get("error"):
                        needs_processing = True
                    elif force:
                        needs_processing = True

                if needs_processing:
                    has_pending = True
                    global_tasks.append({
                        "img_id": img_id,
                        "folder_path": folder_path,
                        "plan_id": plan_id,
                        "record": r,
                        "output_file": output_file
                    })

            if not has_pending:
                all_success = True
                if existing_data:
                    for v in existing_data.values():
                        if v.get("error"):
                            all_success = False
                            break

                if all_success and existing_data:
                    skipped_count += 1
                    update_image_status(img_id, self.step_name, "success", details={"note": "completed"})
                elif not existing_data:
                    update_image_status(img_id, self.step_name, "success", details={"note": "no_tasks"})
                else:
                    update_image_status(img_id, self.step_name, "success", details={"note": "completed"})
            else:
                update_image_status(img_id, self.step_name, "pending")

        return global_tasks, skipped_count

    def run(self, output_root: str, force: bool = False):
        manifest = load_manifest()

        # 1. 收集所有待处理任务
        global_tasks, skipped = self._collect_tasks(output_root, force)

        if skipped > 0 and not force:
            print(f"   ℹ️ Skipped {skipped} folders (fully completed).")

        if not global_tasks:
            print(f"\n✅ [{self.step_name}] No new tasks to process.")
            save_manifest(manifest)
            return

        print(f"   📊 [{self.step_name}] Found {len(global_tasks)} tasks.")

        # 2. 初始化后端
        if self.chat_backend is None:
            print("📦 Initializing VLM Backend...")
            self.chat_backend = get_chat_backend()

        # 3. 构建推理数据
        # 【关键优化】传路径字符串而非 PIL 对象，ApiChat._call_single 按需加载并立即释放
        all_prompts = []
        all_images = []       # 存路径列表，不预加载 PIL 对象
        valid_task_refs = []
        skipped_tasks_local = []

        print("   🔄 Preparing tasks (lazy image loading)...")
        for task in tqdm(global_tasks, desc="Preparing", leave=False):
            r = task["record"]
            folder_path = task["folder_path"]

            prompt = self.format_prompt(r)
            imgs = self.prepare_images(r, folder_path)   # 返回路径列表或 None

            if imgs is None:
                skipped_tasks_local.append((task, "Image file missing or unreadable"))
                continue

            all_prompts.append(prompt)
            all_images.append(imgs if imgs else [])
            valid_task_refs.append(task)

        # 4. 统计每个 folder 的总任务数（用于判断何时写文件）
        total_per_folder: Dict[str, int] = {}
        for task in valid_task_refs:
            img_id = task["img_id"]
            total_per_folder[img_id] = total_per_folder.get(img_id, 0) + 1
        for task, _ in skipped_tasks_local:
            img_id = task["img_id"]
            total_per_folder[img_id] = total_per_folder.get(img_id, 0) + 1

        # 5. 线程安全的 per-folder 结果缓冲
        _folder_locks = {img_id: threading.Lock() for img_id in total_per_folder}
        _folder_results: Dict[str, Dict[str, Dict]] = {img_id: {} for img_id in total_per_folder}
        _folder_completed: Dict[str, int] = {img_id: 0 for img_id in total_per_folder}
        stats = defaultdict(int)
        _stats_lock = threading.Lock()

        def _save_folder(img_id: str):
            """将 folder 的结果合并写入文件（由锁保护，只调用一次）"""
            folder_results = _folder_results[img_id]
            target_task = next((t for t in global_tasks if t["img_id"] == img_id), None)
            if not target_task:
                return

            output_file = target_task["output_file"]
            existing_data = {}
            if os.path.exists(output_file):
                try:
                    with open(output_file, 'r', encoding='utf-8') as f:
                        existing_data = json.load(f)
                except:
                    pass

            final_data = {**existing_data, **folder_results}
            try:
                os.makedirs(os.path.dirname(output_file), exist_ok=True)
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(final_data, f, indent=2, ensure_ascii=False)

                error_count = sum(1 for v in folder_results.values() if v.get("error"))
                total_count = len(folder_results)
                if error_count == total_count:
                    status = "failed"
                elif error_count > 0:
                    status = "partial_success"
                else:
                    status = "success"

                update_image_status(img_id, self.step_name, status,
                                    details={"processed": total_count, "errors": error_count})
            except Exception as e:
                print(f"   ❌ Failed to save {output_file}: {e}")
                update_image_status(img_id, self.step_name, "failed", details={"error": str(e)})

        # 6. 处理本地跳过的任务（如缺图）
        for task, err_msg in skipped_tasks_local:
            img_id = task["img_id"]
            plan_id = task["plan_id"]
            result = self._create_error_result(task["record"], err_msg)
            with _folder_locks[img_id]:
                _folder_results[img_id][plan_id] = result
                _folder_completed[img_id] += 1
                with _stats_lock:
                    stats["SKIPPED_LOCAL_ERROR"] += 1
                if _folder_completed[img_id] == total_per_folder[img_id]:
                    _save_folder(img_id)

        # 7. on_result 回调：每个任务完成时立即处理并保存
        # 【关键优化】与 degrade 相同：结果不在内存堆积，完成一个保存一个
        def on_result(idx: int, resp: str):
            task = valid_task_refs[idx]
            img_id = task["img_id"]
            plan_id = task["plan_id"]
            record = task["record"]

            if resp and resp.startswith("ERROR:"):
                result = self._create_error_result(record, resp)
            else:
                result = self.process_response(resp or "", record)

            with _folder_locks[img_id]:
                _folder_results[img_id][plan_id] = result
                _folder_completed[img_id] += 1
                with _stats_lock:
                    if result.get("error"):
                        stats["PARSE_ERROR"] += 1
                    else:
                        status_key = result.get("edit_status", result.get("status", "SUCCESS"))
                        stats[status_key] += 1

                # 该 folder 所有任务完成时立即写文件
                if _folder_completed[img_id] == total_per_folder[img_id]:
                    _save_folder(img_id)

        # 8. 执行批量推理（图片路径懒加载 + on_result 动态保存）
        if valid_task_refs:
            print(f"   🚀 Executing Batch Inference ({len(valid_task_refs)} items)...")
            self.chat_backend.generate_batch(
                all_prompts,
                all_images,       # 路径列表，ApiChat 按需加载
                on_result=on_result,
                temperature=0.2,
                max_tokens=600
            )

        save_manifest(manifest)

        # 9. 打印统计
        total_processed = sum(stats.values())
        if total_processed > 0:
            print("\n" + "="*70)
            print(f"📊 [{self.step_name}] SUMMARY")
            print("="*70)
            print(f"Total: {total_processed}")
            for k, v in sorted(stats.items(), key=lambda x: x[1], reverse=True):
                pct = v / total_processed * 100
                print(f"  {k:<25}: {v:>6} ({pct:5.1f}%)")
            print("="*70)

        print(f"✅ [{self.step_name}] Finished!")

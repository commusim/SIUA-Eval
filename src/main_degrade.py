#!/usr/bin/env python3
import argparse
import sys
import os
import glob
from datetime import datetime
import json
# 添加 src 到路径
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import load_config_from_file, CONFIG
from models.factory import get_chat_backend, get_edit_backend
from degrade import step0_analyze, step1_plan, step2_validate, step3_edit
from utils.manifest_manager import load_manifest, save_manifest

def get_image_list():
    """从配置中获取输入图片列表（支持多种格式）"""
    input_dir = CONFIG["paths"]["input_images"]
    
    # 使用花括号匹配多种扩展名，注意：模式字符串中不能有空格
    patterns = [
        "*.png",
        "*.jpg",
        "*.jpeg",
        "*.bmp",
        "*.gif",
        "*.tiff"
    ]
    
    # 合并所有格式的文件列表
    image_list = []
    for pattern in patterns:
        image_list.extend(glob.glob(os.path.join(input_dir, pattern)))

    return image_list

# def get_image_list(mapping_file_path):
#     """
#     【核心修改】直接从 JSON 映射文件中提取 new_absolute_path 列表。
#     """
#     if not os.path.exists(mapping_file_path):
#         raise FileNotFoundError(f"❌ 找不到映射文件：{mapping_file_path}")
    
#     print(f"📖 正在解析映射文件：{mapping_file_path}")
    
#     with open(mapping_file_path, 'r', encoding='utf-8') as f:
#         data = json.load(f)
    
#     image_paths = []
#     skipped_count = 0
    
#     for item in data:
#         # 1. 获取路径
#         path = item.get('new_filename')
        
#         if not path:
#             skipped_count += 1
#             continue
#         image_path = os.path.join(CONFIG["paths"]["input_images"], path)
#         # 2. 验证文件是否真实存在 (防止 JSON 中有路径但文件被删除的情况)
#         if not os.path.exists(image_path):
#             print(f"⚠️  警告：文件不存在，已跳过：{image_path}")
#             skipped_count += 1
#             continue
            
#         image_paths.append(image_path)
    
#     print(f"✅ 成功加载 {len(image_paths)} 张图片路径 (跳过 {skipped_count} 个无效项)")
#     return image_paths


def main():
    parser = argparse.ArgumentParser(description="🚀 SCI-QEdit 高性能退化流水线 (配置驱动版)")
    
    # --- [新增] 核心参数：指定配置文件路径 ---
    parser.add_argument("--config", type=str, default="/mnt/shared-storage-user/liwenzhe/SCI-QEdit/src/configs/api_config.json", 
                        help="指向自定义 JSON 配置文件的路径 (例如：/path/to/my_config.json)。若不填，使用内置默认配置。")
    
    parser.add_argument("--step", type=int, choices=[0, 1, 2, 3], default=1, 
                        help="执行特定步骤 (0:分析, 1:计划, 2:质检, 3:编辑)")
    parser.add_argument("--force", action="store_true", 
                        help="强制重新运行（覆盖现有结果）")
    
    args = parser.parse_args()

    try:
        load_config_from_file(args.config)
    except Exception as e:
        print(f"\n❌ 配置加载失败：{e}")
        sys.exit(1)


    print("="*60)
    print(f"🔬 SCI-QEdit 流水线启动 - 步骤 {args.step}")
    print(f"⚙️ 配置文件: {CONFIG['config_path']}")
    print(f"📂 输入目录: {CONFIG['paths']['input_images']}")
    print(f"📁 工作目录: {CONFIG['paths']['workdir_root']}")
    print(f"📤 输出目录: {CONFIG['paths']['degraded_root']}")
    print("="*60)
    image_list = get_image_list()
    # image_list = get_image_list("/mnt/shared-storage-user/liwenzhe/data_edit/filtered_dataset_output/source_mapping.json")
    # 初始化 Manifest
    manifest = load_manifest()
    manifest["summary"]["total"] = len(image_list)
    save_manifest(manifest)

    try:
        if args.step == 0:
            backend = get_chat_backend()
            step0_analyze.run_step0(image_list, backend, args.force)
        elif args.step == 1:
            backend = get_chat_backend()
            step1_plan.run_step1(backend, args.force)
        elif args.step == 2:
            backend = get_chat_backend()
            # 使用 CONFIG 配置自动获取工作目录
            step2_validate.run_step2(backend, workdir_root=CONFIG["paths"]["workdir_root"], force=args.force)
        elif args.step == 3:
            backend = get_edit_backend()
            step3_edit.run_step3(
                edit_backend=backend,              # 第一个参数 (或者用关键字)
                workdir_root=CONFIG["paths"]["workdir_root"],
                output_root=CONFIG["paths"]["degraded_root"],
                force=args.force
            )
        
        print("\n✅ 流水线执行完成！")
        print(f"📌 结果已保存至: {CONFIG['paths']['degraded_root']}")
        print(f"📌 详细进度: global_manifest.json")
        
    except Exception as e:
        print(f"\n❌ 执行出错：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
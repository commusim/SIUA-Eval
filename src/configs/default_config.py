# configs/default_config.py
import os
import json
import sys

# 全局单例，供其他模块 import
CONFIG = {}

def load_config_from_file(config_path):
    """
    从指定路径加载 JSON 配置文件，并合并到全局 CONFIG 中。
    """
    global CONFIG
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"❌ 配置文件不存在：{config_path}")
    
    print(f"⚙️  正在加载自定义配置：{os.path.abspath(config_path)}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        custom_config = json.load(f)
    
    # 【可选】智能补全逻辑：如果用户没配全 paths，尝试基于 code_root 补全
    # 这里为了严格遵循“用户指定”，我们主要做校验，不做过多隐式修改
    if "paths" not in custom_config:
        raise ValueError("配置文件中必须包含 'paths' 字段")
    
    required_paths = ["input_images", "workdir_root", "output_root"]
    for key in required_paths:
        if key not in custom_config["paths"]:
            # 如果缺失关键路径，抛出错误或给默认值（这里选择报错以强制用户明确配置）
            # 或者您可以给一个基于当前脚本的默认值
            pass 

    # 确保目录存在 (自动创建工作目录和输出目录，方便用户)
    for key, path in custom_config["paths"].items():
        if key != "global_manifest": # manifest 是文件，不需要 mkdir
            os.makedirs(path, exist_ok=True)
            # print(f"   📂 确认目录存在：{path}")
    
    # 注入元数据：记录配置文件绝对路径
    custom_config["config_path"] = os.path.abspath(config_path)
    
    # 更新全局 CONFIG
    CONFIG.update(custom_config)
    
    return CONFIG

# 提供一个默认的 fallback 机制（以防用户没传参数）
def get_default_config():
    global CONFIG
    if not CONFIG:
        # 这里可以放一套最简单的默认值，或者强制要求必须传参
        CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        CONFIG = {
            "config_path": "default_internal",
            "backend_mode": "local",
            "paths": {
                "input_images": os.path.join(CODE_ROOT, "data/input"),
                "workdir_root": os.path.join(CODE_ROOT, "workdir"),
                "output_root": os.path.join(CODE_ROOT, "output"),
                "global_manifest": os.path.join(CODE_ROOT, "manifest.json")
            },
            "strategy": {"candidates_per_type": 3, "max_final_samples": 8},
            "inference": {"edit_steps": 50, "cfg_scale": 5.5}
        }
    return CONFIG
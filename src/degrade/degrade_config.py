# config.py
import os

CONFIG = {
    # 路径
    "global_output_root": "./benchmark_dataset_surgical",
    "global_workdir_root": "./workdir_surgical",
    
    # 模型配置 (根据实际部署情况修改)
    # 本地模式示例
    "vl_model_path": "/mnt/shared-storage-user/liwenzhe/models/share_model/model--Qwen--Qwen3-VL-8B-Instruct",
    "edit_model_path": "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--Qwen-Qwen-Image-Edit-2511",
    
    # 如果使用 API，取消注释并填写
    # "vl_api_url": "http://localhost:8000/v1",
    # "vl_api_key": "your-key",
    # "vl_model_name": "qwen-vl",
    
    # 策略
    "candidates_per_type": 3,
    "max_final_samples": 8,
    
    # 推理参数
    "max_new_tokens": 2048,
    "temperature": 0.8,
    "top_p": 0.9
}

os.makedirs(CONFIG["global_output_root"], exist_ok=True)
os.makedirs(CONFIG["global_workdir_root"], exist_ok=True)
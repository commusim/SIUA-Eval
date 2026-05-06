import os
import sys
import torch
from pathlib import Path
from typing import List, Union, Optional
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

# add root_path of omnigen2 /mnt/shared-storage-user/liwenzhe/my_model/OmniGen2
root_path = "/mnt/shared-storage-user/liwenzhe/my_model/OmniGen2"

if root_path not in sys.path:
    sys.path.insert(0, root_path)

# --- import the specifal module ---
from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel

class OmniGen2Runner:
    """
    纯离线版 OmniGen2 模型推理封装。
    要求：模型权重和代码文件必须已完整下载到本地。
    """
    
    def __init__(self, model_path: str):
        self.model_path = Path(model_path).resolve()
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ 本地模型路径不存在: {self.model_path}")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16
        
        print(f"🚀 [离线模式] 正在加载本地 OmniGen2: {self.model_path} ...")
        
        # 关键修改：
        # 1. 移除 token 参数
        # 2. 添加 local_files_only=True 禁止联网
        # 3. trust_remote_code=True 仅在使用本地已下载的 python 代码时有效
        try:
            self.pipeline = OmniGen2Pipeline.from_pretrained(
                str(self.model_path),
                torch_dtype=self.dtype,
                trust_remote_code=True,      # 使用本地下载的 modeling 代码
                local_files_only=True,       # 【重要】强制只读取本地文件
            )
            
            self.pipeline.transformer = OmniGen2Transformer2DModel.from_pretrained(
                str(self.model_path),
                subfolder="transformer",
                torch_dtype=self.dtype,
                trust_remote_code=True,
                local_files_only=True,       # 【重要】强制只读取本地文件
            )
        except OSError as e:
            if "We couldn't connect" in str(e) or "remote code" in str(e):
                raise RuntimeError(
                    "❌ 离线加载失败。请确保：\n"
                    "1. 模型文件夹内包含完整的 .safetensors 权重文件。\n"
                    "2. 模型文件夹内包含必要的 .py 代码文件 (modeling_*.py, pipeline_*.py)。\n"
                    "3. 曾经在线运行过一次以缓存代码，或者手动将代码文件复制到模型目录。"
                ) from e
            raise e
        
        self.pipeline = self.pipeline.to(self.device, dtype=self.dtype)
        
        # 可选：显存不足时开启
        # self.pipeline.enable_model_cpu_offload() 
        
        self.default_negative_prompt = (
            "(((deformed))), blurry, over saturation, bad anatomy, disfigured, "
            "poorly drawn face, mutation, mutated, (extra_limb), (ugly), "
            "(poorly drawn hands), fused fingers, messy drawing, broken legs, censor, censored, censor_bar"
        )
        
        print("✅ [离线模式] 模型加载完成，就绪。")

    def load_images(self, paths: Union[str, List[str]]) -> List[Image.Image]:
        if isinstance(paths, str):
            paths = [paths]
        
        images = []
        for path in paths:
            p = Path(path)
            if p.is_dir():
                batch = [Image.open(f) for f in p.iterdir() if f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.webp']]
                images.extend(batch)
            elif p.is_file():
                images.append(Image.open(p))
            else:
                raise FileNotFoundError(f"本地路径不存在: {path}")
        
        return [ImageOps.exif_transpose(img.convert("RGB")) for img in images]

    def run(self, 
            prompt: str, 
            input_images: Union[str, List[str], List[Image.Image]] = [], 
            seed: int = 42,
            steps: int = 50,
            text_guidance: float = 5.0,
            image_guidance: float = 2.0,
            neg_prompt: Optional[str] = None,
            **kwargs) -> List[Image.Image]:
        
        if isinstance(input_images, list) and len(input_images) > 0 and isinstance(input_images[0], Image.Image):
            final_images = [ImageOps.exif_transpose(img.convert("RGB")) for img in input_images]
        else:
            final_images = self.load_images(input_images)

        generator = torch.Generator(device=self.device).manual_seed(seed)
        effective_neg = neg_prompt if neg_prompt else self.default_negative_prompt

        print(f"⏳ 正在生成: {prompt[:50]}...")
        
        # max_prompt_length = 1500    
        # if len(prompt) > max_prompt_length:
        #     print(f"⚠️ 警告: Prompt 过长 ({len(prompt)}), 已强制截断。")
        #     prompt = prompt[:max_prompt_length]

        results = self.pipeline(
            prompt=prompt,
            input_images=final_images,
            num_inference_steps=steps,
            max_sequence_length=1024,
            text_guidance_scale=text_guidance,
            image_guidance_scale=image_guidance,
            negative_prompt=effective_neg,
            num_images_per_prompt=1,
            generator=generator,
            output_type="pil",
            **kwargs
        )
        
        return results.images

    def visualize_and_save(self, inputs, outputs, save_path, title="Result"):
        total_count = len(inputs) + len(outputs)
        if total_count == 0: return

        ref_img = inputs[0] if inputs else outputs[0]
        aspect_ratio = ref_img.width / ref_img.height
        fig_width = max(aspect_ratio * 5 * total_count, 10)
        
        fig, axes = plt.subplots(1, total_count, figsize=(fig_width, 5))
        if total_count == 1: axes = [axes]

        for i, img in enumerate(inputs):
            axes[i].imshow(img)
            axes[i].axis('off')
            axes[i].set_title(f'Input {i+1}', fontsize=12, fontweight='bold')
        
        for i, img in enumerate(outputs):
            idx = len(inputs) + i
            axes[idx].imshow(img)
            axes[idx].axis('off')
            axes[idx].set_title(f'Output {i+1}', fontsize=12, fontweight='bold', color='green')

        plt.suptitle(title, fontsize=16, y=1.02)
        plt.tight_layout()
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"💾 结果已保存至: {save_path}")

if __name__ == "__main__":
    # === 配置区域 (全部使用本地路径) ===
    LOCAL_MODEL_PATH = "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--OmniGen2--OmniGen2" # 修改为你的本地路径
    OUTPUT_DIR = "outputs/omnigen2_local"
    
    # 检查路径
    if not os.path.exists(LOCAL_MODEL_PATH):
        print(f"⚠️ 错误：本地模型路径不存在，请修改代码中的 LOCAL_MODEL_PATH。\n当前路径: {LOCAL_MODEL_PATH}")
        print("提示：请确保该目录下包含 'transformer/' 子文件夹及所有 .safetensors 和 .py 文件。")
    else:
        runner = OmniGen2Runner(model_path=LOCAL_MODEL_PATH)
        test_image_path = "/mnt/shared-storage-user/liwenzhe/SCI-QEdit/quality_images_no_map/images/0.png"
        test_prompt = (
            "Remove ONLY the two detached f-block rows (lanthanides and actinides), "
            "including their row labels and all element cells in those rows, "
            "and seamlessly inpaint background so the area below the main grid looks like a clean blank region. "
            "Ensure localized edit, high quality, scientific diagram style."
        )

        tasks = [
            {
                "prompt": test_prompt,
                "images": test_image_path,
                "seed": 42
            },
            {
                "prompt": test_prompt,
                "images": test_image_path,
                "seed": 123
            }
        ]

        for i, task in enumerate(tasks*1000):
            if not os.path.exists(task["images"]):
                print(f"⚠️ 跳过任务 {i+1}: 图片不存在 {task['images']}")
                continue
                
            try:
                output_images = runner.run(
                    prompt=task["prompt"],
                    input_images=task["images"],
                    seed=i,
                    steps=50
                )
                
                input_images = runner.load_images(task["images"])
                save_name = f"task_{i+1}_local.png"
                
                runner.visualize_and_save(
                    inputs=input_images,
                    outputs=output_images,
                    save_path=os.path.join(OUTPUT_DIR, save_name),
                    title=f"Task {i+1} (Local)"
                )
            except Exception as e:
                print(f"❌ 任务 {i+1} 失败: {e}")
                import traceback
                traceback.print_exc()

        print("🎉 所有本地任务处理完毕。")
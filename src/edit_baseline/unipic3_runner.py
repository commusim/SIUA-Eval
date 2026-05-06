import os
import sys
import torch
import argparse
from pathlib import Path
from typing import List, Union, Optional
from PIL import Image
from tqdm import tqdm
from datetime import datetime


# add root_path of unipic3 /mnt/shared-storage-user/liwenzhe/my_model/UniPic-3
root_path = "/mnt/shared-storage-user/liwenzhe/my_model/UniPic-3"

if root_path not in sys.path:
    sys.path.insert(0, root_path)


from qwen_image_edit.pipeline_qwenimage_edit import QwenImageEditPipeline

# Diffusers 和 Transformers 导入
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageTransformer2DModel, AutoencoderKLQwenImage
from transformers import AutoModel, AutoTokenizer, Qwen2VLProcessor
from peft import PeftModel


class UniPic3Runner:
    """
    UniPic-3 图像编辑模型 Runner。
    完全符合 SCI-QEdit 评测系统接口规范。
    """

    def __init__(self, 
                 model_path: str, 
                 transformer_path: Optional[str] = None,
                 lora_path: Optional[str] = None,
                 device_map: str = "auto",
                 dtype: torch.dtype = torch.bfloat16,
                 offline: bool = True,
                 **kwargs):
        """
        初始化模型。

        Args:
            model_path: 模型基础路径 (包含 scheduler, text_encoder, vae 等子文件夹)。
            transformer_path: 可选的独立 Transformer 权重路径 (优先于 model_path 中的 transformer)。
            lora_path: 可选的 LoRA 权重路径。
            device_map: 设备映射策略 ("auto", "cuda:0", etc.)。
            dtype: 计算精度 (默认 bfloat16)。
            offline: 是否强制离线模式。
            **kwargs: 其他未使用的参数 (为了兼容工厂模式)。
        """
        self.model_path = Path(model_path).resolve()
        self.transformer_source = transformer_path if transformer_path else str(self.model_path)
        self.device_map = device_map
        self.dtype = dtype
        self.offline = offline
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ 模型路径不存在: {self.model_path}")

        print(f"🚀 [{'离线' if offline else '在线'}模式] 正在加载 UniPic-3...")
        print(f"   基础路径: {self.model_path}")
        if transformer_path:
            print(f"   Transformer: {self.transformer_source}")
        if lora_path:
            print(f"   LoRA: {lora_path}")

        # 1. 加载 Scheduler
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(self.model_path), subfolder='scheduler',
            local_files_only=offline
        )

        # 2. 加载 Text Encoder
        print("   📝 加载 Text Encoder (Qwen-VL)...")
        self.text_encoder = AutoModel.from_pretrained(
            str(self.model_path), subfolder='text_encoder',
            device_map=device_map, torch_dtype=dtype,
            local_files_only=offline
        )

        # 3. 加载 Tokenizer & Processor
        print("   🔤 加载 Tokenizer & Processor...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), subfolder='tokenizer',
            local_files_only=offline
        )
        self.processor = Qwen2VLProcessor.from_pretrained(
            str(self.model_path), subfolder='processor',
            local_files_only=offline
        )

        # 4. 加载 Transformer
        print("   🔄 加载 Transformer...")
        self.transformer = QwenImageTransformer2DModel.from_pretrained(
            self.transformer_source, subfolder='transformer',
            device_map=device_map, torch_dtype=dtype,
            local_files_only=offline
        )

        # 5. 加载 LoRA (如果有)
        if lora_path:
            print("   🎨 加载 LoRA 权重...")
            self.transformer = PeftModel.from_pretrained(self.transformer, lora_path)

        # 6. 加载 VAE
        print("   📼 加载 VAE...")
        self.vae = AutoencoderKLQwenImage.from_pretrained(
            str(self.model_path), subfolder='vae',
            torch_dtype=dtype,
            local_files_only=offline
        ).to(self.transformer.device)

        # 7. 构建 Pipeline
        self.pipe = QwenImageEditPipeline(
            scheduler=self.scheduler,
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            processor=self.processor,
            transformer=self.transformer
        )
        
        # 可选：显存优化
        # self.pipe.enable_model_cpu_offload()
        
        print("✅ UniPic-3 模型加载完成，就绪。")

    def load_images(self, paths: Union[str, List[str]]) -> List[Image.Image]:
        """内部工具：统一加载图片"""
        if isinstance(paths, str):
            paths = [paths]
        
        images = []
        for p in paths:
            path_obj = Path(p)
            if not path_obj.exists():
                raise FileNotFoundError(f"图片不存在: {p}")
            img = Image.open(path_obj).convert("RGB")
            images.append(img)
        return images

    def run(
        self,
        prompt: str,
        input_images: Union[str, List[str]],
        seed: int = 42,
        steps: int = 50,
        true_cfg_scale: float = 4.0,
        height: int = 1024,
        width: int = 1024,
        negative_prompt: str = " ",
        save_dir: Optional[str] = None,
        **kwargs
    ) -> List[Image.Image]:
        """
        执行图像编辑 (SCI-QEdit 标准接口)。

        Args:
            prompt: 编辑指令。
            input_images: 输入图像路径 (字符串或列表)。支持批量输入。
            seed: 随机种子。
            steps: 推理步数。
            true_cfg_scale: CFG 引导比例。
            height/width: 输出分辨率。
            negative_prompt: 负向提示词。
            save_dir: 如果提供，将结果保存到此目录。
            **kwargs: 其他参数。

        Returns:
            List[Image.Image]: 编辑后的图像列表。
        """
        # 1. 加载输入图像
        img_list = self.load_images(input_images)
        num_images = len(img_list)
        
        # 2. 准备生成器 (为每张图生成不同的种子变体，或者使用相同种子)
        # 这里为了复现性，如果是列表输入，我们使用 seed + index 作为每张图的种子
        generators = [
            torch.Generator(device=self.pipe.device).manual_seed(seed + i) 
            for i in range(num_images)
        ]

        print(f"⏳ 正在处理 {num_images} 张图像...")
        
        results = []
        negative_prompt = negative_prompt or " "

        # 3. 循环推理 (UniPic/Qwen-Edit 通常一次处理一张图以保证显存安全)
        # 如果显存足够大，可以尝试 batch 处理，但此处采用稳健的单张循环
        for i, (img, generator) in enumerate(tqdm(zip(img_list, generators), total=num_images)):
            try:
                output = self.pipe(
                    images=[img],
                    height=height,
                    width=width,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps,
                    true_cfg_scale=true_cfg_scale,
                    generator=generator
                )
                
                res_img = output.images[0]
                results.append(res_img)

                # 可选：保存中间结果
                if save_dir:
                    Path(save_dir).mkdir(parents=True, exist_ok=True)
                    if isinstance(input_images, list):
                        fname = Path(input_images[i]).stem
                    else:
                        fname = Path(input_images).stem
                    
                    out_path = Path(save_dir) / f"{fname}_edited_seed{seed+i}.png"
                    res_img.save(out_path)

            except Exception as e:
                print(f"\n❌ 第 {i+1} 张图像处理失败: {e}")
                # 可以选择抛出异常或返回空列表，这里选择跳过并打印错误
                # 为了符合接口严格性，如果全部失败应抛出，部分失败可返回部分结果
                continue

        if not results:
            raise RuntimeError("所有图像处理均失败。")
            
        print(f"✅ 成功生成 {len(results)} 张图像。")
        return results


# ==========================================
# SCI-QEdit 注册与测试入口
# ==========================================

def register_to_sci_qedit():
    """
    将此模型注册到 SCI-QEdit 系统。
    在 run_sci_edit_task.py 的 register_builtin_runners() 中调用此函数或直接复制逻辑。
    """
    try:
        # 假设 run_sci_edit_task.py 中有 RunnerFactory
        from run_sci_edit_task import RunnerFactory 
        
        def init_unipic3(args):
            return UniPic3Runner(
                model_path=args.model_path,
                transformer_path=getattr(args, 'transformer', None),
                lora_path=getattr(args, 'lora', None),
                offline=True
            )

        RunnerFactory.register("unipic3", UniPic3Runner, init_func=init_unipic3)
        print("✅ UniPic3Runner 已注册到 SCI-QEdit 系统 (名称: unipic3)")
        
    except ImportError:
        print("⚠️ 未在 SCI-QEdit 环境中运行，跳过注册步骤。")


if __name__ == "__main__":
    #  standalone 测试模式
    parser = argparse.ArgumentParser(description="UniPic3 Standalone Test")
    parser.add_argument("--model_path", type=str, required=True, help="模型根目录路径")
    parser.add_argument("--image", type=str, required=True, help="输入图片路径")
    parser.add_argument("--prompt", type=str, default="Remove the background.", help="编辑提示词")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--output", type=str, default="test_unipic3_output.png")
    
    args = parser.parse_args()

    # 初始化
    runner = UniPic3Runner(model_path=args.model_path)

    # 运行
    results = runner.run(
        prompt=args.prompt,
        input_images=args.image,
        seed=args.seed,
        steps=args.steps,
        save_dir="./test_outputs"
    )

    # 保存最终结果
    if results:
        results[0].save(args.output)
        print(f"💾 测试结果已保存至: {args.output}")
    

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QwenImageEditPlus Runner for SCI-QEdit Edit Baseline

基于 diffusers.QwenImageEditPlusPipeline，接口与其他 Runner 保持一致。
支持多图输入编辑。
模型路径: Qwen/Qwen-Image-Edit-2511
"""

import os
import sys
import torch
import argparse
from pathlib import Path
from typing import List, Union, Optional
from PIL import Image, ImageOps
from diffusers import QwenImageEditPlusPipeline

class QwenImageEditPlusRunner:
    """
    封装 Qwen-Image-Edit-2511 模型推理。
    特点：支持多图输入 (image list)，使用 true_cfg_scale 进行引导。
    """
    
    def __init__(self, model_path: str, device: str = "cuda", **kwargs):
        self.model_path = Path(model_path).resolve()
        self.device = device
        self.dtype = torch.bfloat16
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ 模型路径不存在: {self.model_path}")

        print(f"🚀 加载 Qwen-Image-Edit-2511: {self.model_path} ...")
        
        # 加载 Pipeline
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            str(self.model_path),
            torch_dtype=self.dtype,
            local_files_only=True, # 强制离线模式
        ).to(device)
        
        # 设置进度条
        self.pipe.set_progress_bar_config(disable=None)
        
        print("✅ Qwen-Image-Edit-2511 加载完成。")

    def load_images(self, paths: Union[str, List[str]]) -> List[Image.Image]:
        """统一图片加载与预处理"""
        if isinstance(paths, str):
            paths = [paths]
        
        images = []
        for path in paths:
            p = Path(path)
            if p.is_file():
                img = Image.open(p).convert("RGB")
                img = ImageOps.exif_transpose(img)
                images.append(img)
            else:
                raise FileNotFoundError(f"图片不存在: {path}")
        return images

    def run(
        self,
        prompt: str,
        input_images: Union[str, List[str], List[Image.Image]],
        seed: int = 42,
        steps: int = 40,
        guidance_scale: float = 1.0,
        true_cfg_scale: float = 4.0,
        negative_prompt: Optional[str] = " ",
        num_images_per_prompt: int = 1,
        **kwargs,
    ) -> List[Image.Image]:
        """
        执行推理。
        
        Args:
            prompt: 编辑提示词。
            input_images: 支持单图路径、多图路径列表或 PIL 图片列表。
            true_cfg_scale: Qwen 特有的 CFG 引导系数 (默认 4.0)。
            guidance_scale: 常规引导系数 (默认 1.0)。
        """
        # 1. 统一处理输入图片
        if isinstance(input_images, list) and len(input_images) > 0 and isinstance(input_images[0], Image.Image):
            final_images = [ImageOps.exif_transpose(img.convert("RGB")) for img in input_images]
        else:
            final_images = self.load_images(input_images)

        # 2. 设置随机种子
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # 3. 构建输入字典 (参考官方示例结构)
        print(f"⏳ Qwen-Edit 推理中: {prompt[:50]}...")
        
        # 显存清理（防止长循环累积）
        torch.cuda.empty_cache()
        
        with torch.inference_mode():
            result = self.pipe(
                image=final_images,          # 支持传入 List[PIL.Image]
                prompt=prompt,
                generator=generator,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                true_cfg_scale=true_cfg_scale, # 关键参数：控制编辑强度
                negative_prompt=negative_prompt,
                num_images_per_prompt=num_images_per_prompt,
                **kwargs
            )
        
        # 4. 返回结果
        return result.images

    def visualize_and_save(self, inputs, outputs, save_path, title="Result"):
        """复用之前的可视化逻辑"""
        import matplotlib.pyplot as plt
        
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
    # === 1. 参数解析 ===
    parser = argparse.ArgumentParser(description="Test QwenImageEditPlusRunner")
    parser.add_argument("--model_path", type=str, default="/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--Qwen-Qwen-Image-Edit-2511")
    parser.add_argument("--image", type=str, default="demo/BMMR_00065_add_2.png", help="输入图片路径")
    parser.add_argument("--prompt", type=str, default="Delete the bidirectional arrow spanning across both electrodes.")
    parser.add_argument("--output", type=str, default="demo/test_output.png")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0, help="Qwen特有的编辑引导系数")
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--visualize", action="store_true", help="是否生成可视化对比图")
    
    args = parser.parse_args()
    
    # === 2. 运行逻辑 ===
    try:
        # 检查输入文件
        if not os.path.exists(args.image):
            print(f"❌ 错误：输入图片不存在: {args.image}")
            sys.exit(1)

        # 初始化 Runner (修复了类名不一致的问题)
        runner = QwenImageEditPlusRunner(model_path=args.model_path)
        
        # 执行推理 (移除了不存在的 max_pixels 参数)
        results = runner.run(
            prompt=args.prompt,
            input_images=args.image,
            steps=args.steps,
            seed=args.seed,
            true_cfg_scale=args.true_cfg_scale,
            guidance_scale=args.guidance_scale
        )
        
        # 保存原始结果
        results[0].save(args.output)
        print(f"✅ 原始图片已保存: {args.output}")
        
        # 可视化对比 (如果开启了 --visualize)
        if args.visualize:
            input_imgs = runner.load_images(args.image)
            viz_path = args.output.replace('.png', '_viz.png')
            runner.visualize_and_save(
                inputs=input_imgs,
                outputs=results,
                save_path=viz_path,
                title=f"Qwen Edit (Steps={args.steps}, CFG={args.true_cfg_scale})"
            )
            
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen-Image-Edit Runner for SCI-QEdit Edit Baseline

基于 diffusers.QwenImageEditPlusPipeline，接口与其他 Runner 保持一致。
模型路径: Qwen/Qwen-Image-Edit-2511
"""

import os
import torch
import argparse
from pathlib import Path
from typing import List, Union, Optional
from PIL import Image, ImageOps

from diffusers import QwenImageEditPlusPipeline


class QwenImageEditRunner:
    """
    封装 Qwen-Image-Edit-2511 模型推理。
    特点：支持多图输入 (image list)，使用 true_cfg_scale 进行引导。
    支持可选 LoRA 权重加载。
    """

    def __init__(
        self,
        model_path: str,
        trained_weights: Optional[str] = None,
        device: str = "cuda",
        **kwargs
    ):
        self.model_path = Path(model_path).resolve()
        self.trained_weights = Path(trained_weights).resolve() if trained_weights else None
        self.device = device
        self.dtype = torch.bfloat16

        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ 模型路径不存在: {self.model_path}")

        print(f"🚀 加载 Qwen-Image-Edit-2511: {self.model_path} ...")

        # 加载 Pipeline
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            str(self.model_path),
            torch_dtype=self.dtype,
            local_files_only=True,
        ).to(device)

        # 加载 LoRA 权重（如果提供）
        if self.trained_weights:
            if not self.trained_weights.exists():
                raise FileNotFoundError(f"❌ 训练权重文件不存在: {self.trained_weights}")
            print(f"🎨 加载 LoRA 权重: {self.trained_weights} ...")
            self.pipe.load_lora_weights(str(self.trained_weights))
            print("✅ LoRA 权重加载完成。")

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
        # 统一处理输入图片
        if isinstance(input_images, list) and len(input_images) > 0 and isinstance(input_images[0], Image.Image):
            final_images = [ImageOps.exif_transpose(img.convert("RGB")) for img in input_images]
        else:
            final_images = self.load_images(input_images)

        generator = torch.Generator(device=self.device).manual_seed(seed)

        print(f"⏳ Qwen-Edit 推理中: {prompt[:60]}...")
        torch.cuda.empty_cache()

        with torch.inference_mode():
            result = self.pipe(
                image=final_images,
                prompt=prompt,
                generator=generator,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                true_cfg_scale=true_cfg_scale,
                negative_prompt=negative_prompt,
                num_images_per_prompt=num_images_per_prompt,
                **kwargs
            )

        return result.images

    def unload(self):
        """释放显存"""
        del self.pipe
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test QwenImageEditRunner")
    parser.add_argument("--model_path", type=str, default="/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--Qwen-Qwen-Image-Edit-2511")
    parser.add_argument("--trained_weights", type=str, default=None)
    parser.add_argument("--image", type=str, required=True, help="输入图片路径")
    parser.add_argument("--prompt", type=str, default="Remove the background.")
    parser.add_argument("--output", type=str, default="test_output.png")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--guidance_scale", type=float, default=1.0)

    args = parser.parse_args()

    runner = QwenImageEditRunner(
        model_path=args.model_path,
        trained_weights=args.trained_weights,
        device="cuda"
    )

    results = runner.run(
        prompt=args.prompt,
        input_images=args.image,
        steps=args.steps,
        seed=args.seed,
        true_cfg_scale=args.true_cfg_scale,
        guidance_scale=args.guidance_scale
    )

    results[0].save(args.output)
    print(f"✅ 保存至: {args.output}")

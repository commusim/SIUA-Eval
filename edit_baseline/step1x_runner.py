#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step1X-Edit Runner for SCI-QEdit Edit Baseline

基于 diffusers.Step1XEditPipeline，接口与其他 Runner 保持一致。
模型路径: models--stepfun-ai--Step1X-Edit-v1p2
"""

import torch
from pathlib import Path
from typing import List, Union
from PIL import Image
from diffusers import Step1XEditPipeline
from diffusers.utils import load_image


class Step1XRunner:
    def __init__(self, model_path: str, device: str = "cuda", **kwargs):
        self.model_path = Path(model_path).resolve()
        self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ 模型路径不存在: {self.model_path}")

        print(f"🚀 加载 Step1X-Edit: {self.model_path} ...")
        self.pipe = Step1XEditPipeline.from_pretrained(
            str(self.model_path),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(device)
        print("✅ Step1X-Edit 加载完成。")

    def run(
        self,
        prompt: str,
        input_images: Union[str, List[str]],
        seed: int = 42,
        steps: int = 50,
        guidance_scale: float = 6.0,
        **kwargs,
    ) -> List[Image.Image]:
        # 取第一张图作为编辑底图
        img_path = input_images[0] if isinstance(input_images, list) else input_images
        image = load_image(str(img_path)).convert("RGB")
        orig_size = image.size

        generator = torch.Generator(device=self.device).manual_seed(seed)
        print(f"⏳ Step1X-Edit 推理中: {prompt[:60]}...")

        result = self.pipe(
            prompt=prompt,
            image=image,
            generator=generator,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            **kwargs,
        ).images[0]

        # 还原原图尺寸
        if result.size != orig_size:
            result = result.resize(orig_size, Image.LANCZOS)

        return [result]

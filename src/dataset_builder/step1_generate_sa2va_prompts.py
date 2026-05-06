#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1.1: 生成SA2VA Prompts

使用VLM对比原图和退化图，生成针对原图的referring expression
保存到 sa2va_prompts.json
"""

import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from PIL import Image

# 添加项目路径
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from dataset_builder.base_prompt_generator import BasePromptGenerator
from configs.default_config import CONFIG, load_config_from_file

# 配置
STEP_NAME = "step_sa2va_prompts"
OUTPUT_FILENAME = "sa2va_prompts.json"

# SA2VA Prompt模板
PROMPT_TEMPLATE = (
    "Input Format: You are provided with two images: [Image 1: Original Scientific Chart], [Image 2: Modified/Degraded Chart].\n\n"
    "Role: Expert in Visual Grounding and Scientific Image Forensics.\n"
    "Task: \n"
    "1. Compare Image 1 and Image 2 to identify the EXACT region that has been altered (modified, removed, or swapped).\n"
    "2. Generate a precise 'referring expression' (noun phrase) that uniquely locates this region **WITHIN IMAGE 1 (The Original)**.\n\n"
    "Critical Rules:\n"
    "1. **ANCHOR TO IMAGE 1**: Your description MUST describe the visual appearance of the target object AS IT EXISTS IN IMAGE 1. \n"
    "   - Even if the object is removed in Image 2, describe what it looks like in Image 1 (e.g., 'the vertical y-axis line', 'the blue data curve').\n"
    "   - Do NOT describe the empty space or the modified state in Image 2.\n"
    "2. **VISUAL SPECIFICITY**: Use concrete visual anchors present in Image 1 (color, shape, text content, spatial position). \n"
    "   - Good: 'the y-axis label text showing Pressure (Pa) on the left'\n"
    "   - Bad: 'the missing text', 'the changed area'\n"
    "3. **NO ACTION VERBS**: Output ONLY a noun phrase. Strictly forbid verbs like 'remove', 'change', 'swap', 'delete'. Describe the OBJECT, not the ACTION.\n"
    "4. **INSTRUCTION ALIGNMENT**: Use the 'Reference Instruction' to confirm which specific element to focus on if multiple differences exist.\n"
    "5. **COORDINATE CONSISTENCY**: The description must allow a grounding model to draw a tight bounding box around this object in Image 1.\n\n"
    "Reference Instruction (Context): \"{instruction_used}\"\n\n"
    "Examples:\n"
    "- [Scenario: Y-Axis Unit Changed Pa->J] -> Output: 'the y-axis unit label text reading Pressure (Pa) on the left vertical axis'\n"
    "- [Scenario: Entire Y-Axis Removed] -> Output: 'the entire vertical y-axis system including the line, tick marks, and label on the left side'\n"
    "- [Scenario: Legend Entry Deleted] -> Output: 'the legend entry box for the Control Group located at the top of the legend'\n"
    "- [Scenario: X/Y Labels Swapped] -> Output: 'the x-axis label text originally displaying Time values'\n\n"
    "Output ONLY the referring expression (noun phrase). No punctuation at the end."
)


class SA2VAPromptGenerator(BasePromptGenerator):
    def __init__(self):
        super().__init__(STEP_NAME, OUTPUT_FILENAME, PROMPT_TEMPLATE)

    def format_prompt(self, record: Dict[str, Any]) -> str:
        """格式化Prompt"""
        instruction = record.get('instruction_used', 'No instruction provided')
        return self.prompt_template.format(instruction_used=instruction)

    def prepare_images(self, record: Dict[str, Any], folder_path: str) -> Optional[List[str]]:
        """
        返回原图和退化图的路径（不预加载 PIL 对象）。
        ApiChat._call_single 支持路径字符串，会按需加载并立即释放。
        返回: [orig_path, deg_path]
        """
        p_orig = record.get("original_image")
        p_deg = record.get("degraded_image")

        if not p_orig or not p_deg:
            return None

        if not os.path.isabs(p_orig):
            p_orig = os.path.join(folder_path, p_orig)
        if not os.path.isabs(p_deg):
            p_deg = os.path.join(folder_path, p_deg)

        if not os.path.exists(p_orig) or not os.path.exists(p_deg):
            return None

        return [p_orig, p_deg]

    def process_response(self, response: str, record: Dict[str, Any]) -> Dict[str, Any]:
        """处理VLM响应"""
        clean_resp = response.strip().strip('."\'')

        if not clean_resp:
            # Fallback: 使用指令中的关键名词
            clean_resp = record.get("instruction_used", "")

        return {
            "id": record.get("id"),
            "original_instruction": record.get("instruction_used"),
            "sa2va_prompt": clean_resp,
            "grounding_target_image_type": "original"
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 1.1: Generate SA2VA Prompts")
    parser.add_argument("--config", type=str, default="/mnt/shared-storage-user/liwenzhe/SCI-QEdit/src/configs/api_config.json")
    parser.add_argument("--output_root", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    load_config_from_file(args.config)
    output_root = args.output_root if args.output_root else CONFIG["paths"]["degraded_root"]

    print("="*70)
    print("🚀 Step 1.1: SA2VA Prompt Generation (Original-Anchor Strategy)")
    print(f"📂 Output: {output_root}")
    print("="*70)

    generator = SA2VAPromptGenerator()
    generator.run(output_root, force=args.force)

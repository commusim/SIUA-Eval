#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2: 填充VQA问题到eval_gt (Batch推理版本)

使用BasePromptGenerator实现批量VQA问题生成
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
from utils.json_parser import safe_json_parse

# 配置
STEP_NAME = "step_vqa_questions"
OUTPUT_FILENAME = "vqa_questions.json"

# Logic-Break MCQ Prompt模板
PROMPT_TEMPLATE = (
    "Role: Senior Scientific Peer Reviewer & Adversarial Data Analyst.\n"
    "Task: Construct a 'Logic-Break' MCQ that exposes how the visual degradation in Img2 destroys the scientific reasoning chain compared to Img1.\n\n"

    "Context:\n"
    "- Target Area: {target_description}\n"
    "- Ground Truth Fact (Img1): \"{original_value}\"\n"
    "- Edit Instruction Applied: \"{instruction_used}\"\n\n"

    "=== CRITICAL WORKFLOW (STEP-BY-STEP) ===\n"
    "\n"
    "STEP 1: ESTABLISH THE TRUTH CHAIN (IMG1)\n"
    "   - Identify the specific visual evidence in Img1 (e.g., a legend key, a specific label, a trend line) that allows deriving the Ground Truth.\n"
    "   - Formulate the logical deduction: 'Because [Visual Evidence X] is present, we conclude [Scientific Fact A].'\n"
    "\n"
    "STEP 2: IDENTIFY THE LOGIC BREAK (IMG2)\n"
    "   - Analyze the EXACT SAME area in Img2. How does the edit instruction distort the evidence?\n"
    "   - SCENARIO A (Missing Info): Is a key (legend, scale, label) missing? -> Conclusion: 'Cannot determine'.\n"
    "   - SCENARIO B (Contradiction): Is a label changed to something false (e.g., 'Mass' pointing to 'Atomic Number')? -> Conclusion: 'Leads to specific misconception'.\n"
    "   - SCENARIO C (Ambiguity): Is the signal too noisy to distinguish between two states? -> Conclusion: 'Ambiguous between X and Y'.\n"
    "   - CRITICAL: If Img2 still allows the correct deduction, REJECT this feature. Find one where the logic FAILS.\n"
    "\n"
    "STEP 3: CONSTRUCT THE TRAP QUESTION\n"
    "   - Question MUST start with: \"Based STRICTLY on the provided visual evidence...\"\n"
    "   - Correct Answer (A): The scientific fact derived from Img1.\n"
    "   - Distractor (B/C): The PLAUSIBLE WRONG conclusion a researcher would draw if they ONLY saw Img2.\n"
    "   - Option D (The Safety Valve): MUST be \"The provided image data is insufficient to draw a conclusion\" OR \"Data contradiction detected\". \n"
    "   - NOTE: For many degradation types (like missing legends), Option D should be the ONLY logically valid answer for Img2.\n\n"

    "=== STRICT CONSTRAINTS ===\n"
    "1. NO EXTERNAL KNOWLEDGE: The question must force reliance on the image. If the image lacks the key, the answer MUST be D.\n"
    "2. DISTRACTOR MIRRORING: Distractors must reflect the specific visual error in Img2.\n"
    "3. REASONING CHAIN: You must explicitly explain the break in logic in the 'reasoning_chain' field.\n"
    "4. FORMAT: Output valid JSON only.\n\n"

    "=== OUTPUT FORMAT (JSON ONLY) ===\n"
    "{{\n"
    "  \"question\": \"Based STRICTLY on the provided visual evidence, [specific scientific question]\",\n"
    "  \"options\": {{\n"
    "    \"A\": \"Correct Scientific Conclusion (from Img1)\",\n"
    "    \"B\": \"Plausible Misconception (derived from Img2's distortion)\",\n"
    "    \"C\": \"Alternative Misconception (or secondary error)\",\n"
    "    \"D\": \"The provided image data is insufficient to draw a conclusion\"\n"
    "  }},\n"
    "  \"correct_option_key\": \"A\",\n"
    "  \"reasoning_chain\": {{\n"
    "    \"img1_logic\": \"Explain how Img1 leads to A.\",\n"
    "    \"img2_failure\": \"Explain exactly why Img2 fails.\",\n"
    "    \"trap_type\": \"Missing Key | Semantic Contradiction | Visual Ambiguity\"\n"
    "  }}\n"
    "}}\n\n"

    "Now, analyze the pair and construct the logic-break MCQ:"
)


class VQAQuestionGenerator(BasePromptGenerator):
    def __init__(self):
        super().__init__(STEP_NAME, OUTPUT_FILENAME, PROMPT_TEMPLATE)

    def format_prompt(self, record: Dict[str, Any]) -> str:
        """格式化Prompt"""
        return self.prompt_template.format(
            target_description=record.get('target_description', 'element'),
            original_value=record.get('original_value', 'N/A'),
            instruction_used=record.get('instruction_used', '')
        )

    def prepare_images(self, record: Dict[str, Any], folder_path: str) -> Optional[List[str]]:
        """
        返回原图和退化图的路径（不预加载 PIL 对象）。
        ApiChat._call_single 支持路径字符串，会按需加载并立即释放。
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
        base_error_response = {
            "id": record.get('id'),
            "error": "Parsing Failed",
            "raw_response": response[:200] if response else "Empty",
            "question": "Failed to generate.",
            "options": {
                "A": "Error", "B": "Error", "C": "Error",
                "D": "The provided image data is insufficient to draw a conclusion"
            },
            "correct_option_key": "D",
            "reasoning_chain": {
                "img1_logic": "",
                "img2_failure": "",
                "trap_type": "Unknown"
            }
        }

        try:
            data = safe_json_parse(response, expected_type='dict')
            if not isinstance(data, dict):
                raise ValueError("Not a dict")

            data['id'] = record.get('id')
            data['image_paths'] = {
                "original": record['original_image'],
                "degraded": record['degraded_image']
            }

            # 强制校验Option D
            if "options" not in data:
                data["options"] = base_error_response["options"]
            data["options"]["D"] = "The provided image data is insufficient to draw a conclusion"

            # 校验reasoning_chain
            if "reasoning_chain" not in data or not isinstance(data["reasoning_chain"], dict):
                data["reasoning_chain"] = {
                    "img1_logic": "Missing",
                    "img2_failure": "Missing",
                    "trap_type": "Unknown"
                }

            return data

        except Exception as e:
            base_error_response["error"] = str(e)
            return base_error_response


def fill_vqa_to_eval_gt(force: bool = False):
    """
    主函数：生成VQA问题并填充到eval_gt

    注意：这里生成的是vqa_questions.json
    需要额外步骤将其合并到metadata.json的eval_gt中
    """
    from configs.default_config import CONFIG, load_config_from_file
    import json
    from tqdm import tqdm

    output_root = CONFIG["paths"].get("degraded_root") or CONFIG["paths"]["output_root"]

    print("="*70)
    print("🚀 Step 2: VQA Question Generation (Logic-Trap MCQ)")
    print(f"📂 Output: {output_root}")
    print("="*70)

    generator = VQAQuestionGenerator()
    generator.run(output_root, force=force)

    # 额外步骤：将vqa_questions.json合并到metadata.json的eval_gt中
    print("\n📝 Merging VQA questions into metadata.json...")
    folders = [d for d in os.listdir(output_root) if os.path.isdir(os.path.join(output_root, d))]

    for img_id in tqdm(folders, desc="Merging"):
        img_dir = os.path.join(output_root, img_id)
        vqa_file = os.path.join(img_dir, "vqa_questions.json")
        meta_file = os.path.join(img_dir, "metadata.json")

        if not os.path.exists(vqa_file) or not os.path.exists(meta_file):
            continue

        try:
            with open(vqa_file, 'r', encoding='utf-8') as f:
                vqa_data = json.load(f)

            with open(meta_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

            modified = False
            for item in metadata:
                if item.get("status") != "success":
                    continue

                plan_id = item["id"]
                if plan_id in vqa_data:
                    vqa_question = vqa_data[plan_id]

                    # 填充到eval_gt
                    if "eval_gt" not in item:
                        item["eval_gt"] = {}
                    if "task_3_evaluate" not in item["eval_gt"]:
                        item["eval_gt"]["task_3_evaluate"] = {}

                    item["eval_gt"]["task_3_evaluate"]["vqa_questions"] = [vqa_question]
                    modified = True

            if modified:
                with open(meta_file, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, indent=2, ensure_ascii=False)

        except Exception as e:
            print(f"   ⚠️ {img_id}: 合并失败 - {e}")

    print("✅ VQA questions merged into eval_gt")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="/mnt/shared-storage-user/liwenzhe/SCI-QEdit/src/configs/api_config.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from configs.default_config import load_config_from_file
    load_config_from_file(args.config)

    fill_vqa_to_eval_gt(args.force)

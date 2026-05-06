import os
import json
import torch
import random
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText
from diffusers import QwenImageEditPlusPipeline

# ================= 配置中心 =================
CONFIG = {
    "global_output_root": "./image_dataset_destructive",
    "global_workdir_root": "./save_steps_destructive",
    
    # 模型路径 (保持不变)
    "vl_model_id": "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--OpenGVLab--InternVL3_5-8B-HF",
    "edit_model_id": "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--Qwen-Qwen-Image-Edit-2511",
    
    # 策略调整：减少数量，追求极致质量
    "candidates_per_type": 3,  # 每种高破坏性类型生成 3 个
    "max_final_samples": 6,    # 最终只保留最致命的 6 个
    
    "max_new_tokens": 2048,
    "temperature": 1.1,        # 提高温度，鼓励更疯狂、更具破坏性的逻辑跳跃
    "top_p": 0.98
}

os.makedirs(CONFIG["global_output_root"], exist_ok=True)
os.makedirs(CONFIG["global_workdir_root"], exist_ok=True)

# ================= 全局模型单例 (保持不变) =================
_MODELS = {}

def get_qwen_vl_model():
    if "vl" not in _MODELS:
        print("🔄 [系统] 正在加载 VL 模型 (Qwen3-VL)...")
        processor = AutoProcessor.from_pretrained(CONFIG["vl_model_id"], trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            CONFIG["vl_model_id"],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        _MODELS["vl"] = (model, processor)
        print("✅ VL 模型加载完成。")
    return _MODELS["vl"]

def get_qwen_image_edit_model():
    if "image_edit" not in _MODELS:
        print("🔄 [系统] 正在加载图像编辑模型...")
        pipeline = QwenImageEditPlusPipeline.from_pretrained(
            CONFIG["edit_model_id"], 
            torch_dtype=torch.bfloat16
        ).to("cuda")
        _MODELS["image_edit"] = pipeline
        print("✅ 编辑模型已加载至 CUDA。")
    return _MODELS["image_edit"]

# ================= 辅助推理函数 (保持不变) =================
def run_vl_inference(image: Image.Image, prompt_text: str, use_sampling=False):
    model, processor = get_qwen_vl_model()
    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt_text}
        ]
    }]
    text_prompt = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_prompt], images=[image], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs, 
            max_new_tokens=CONFIG["max_new_tokens"], 
            do_sample=use_sampling, 
            temperature=CONFIG["temperature"] if use_sampling else 0.0,
            top_p=CONFIG["top_p"] if use_sampling else 1.0
        )
    return processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

def safe_json_parse(output_str, expected_type='dict'):
    output_str = output_str.replace("```json", "").replace("```", "").strip()
    if expected_type == 'dict':
        start, end = output_str.find("{"), output_str.rfind("}") + 1
    else:
        start, end = output_str.find("["), output_str.rfind("]") + 1
    if start != -1 and end != -1:
        try:
            return json.loads(output_str[start:end])
        except Exception:
            pass
    raise ValueError("未找到有效的 JSON 格式")

# ================= 核心类：逻辑毁灭版 (深度优化) =================

class SingleImageDegradationAgent:
    def __init__(self, image_path: str):
        self.image_path = os.path.abspath(image_path)
        self.image_id = os.path.splitext(os.path.basename(image_path))[0]
        self.workdir = os.path.join(CONFIG["global_workdir_root"], self.image_id)
        self.output_dir = os.path.join(CONFIG["global_output_root"], self.image_id)
        os.makedirs(self.workdir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        self.image = Image.open(self.image_path).convert("RGB")
        
        self.cache_s0 = os.path.join(self.workdir, "stage0_logic_nodes.json")
        self.cache_s1 = os.path.join(self.workdir, "stage1_destruction_plans.json")
        self.cache_s15 = os.path.join(self.workdir, "stage15_validated.json")
        self.metadata_path = os.path.join(self.output_dir, "metadata.json")

    def run_stage0(self):
        """
        Stage 0: 寻找"逻辑阿喀琉斯之踵"
        目标：不再识别"这是什么"，而是识别"如果改了这个，哪个科学结论会崩塌"
        """
        if os.path.exists(self.cache_s0):
            with open(self.cache_s0, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        print(f"   🧐 [阶段 0] 正在解构科学推理链条，寻找致命弱点...")
        
        prompt = (
            "Role: Senior Scientific Peer Reviewer specializing in Logical Fallacies.\n"
            "Task: Analyze the image to identify 'Critical Logic Anchors'. \n"
            "A 'Critical Logic Anchor' is NOT just a label. It is an element that HOLDS THE SCIENTIFIC ARGUMENT TOGETHER. \n"
            "If this element is falsified, swapped, or removed, the entire conclusion must become PHYSICALLY IMPOSSIBLE, DIMENSIONALLY INCONSISTENT, or CAUSALLY REVERSED.\n\n"
            "Step 1: State the Core Scientific Claim of this image in one sentence.\n"
            "Step 2: Identify 5-8 Critical Logic Anchors. For EACH, provide:\n"
            "  - 'element': What is it visually? (e.g., 'X-axis label', 'Peak value annotation').\n"
            "  - 'logical_function': CRITICAL. What role does it play in the reasoning? (e.g., 'Defines the time scale for reaction rate', 'Establishes the threshold for phase transition', 'Links the blue curve to Catalyst A').\n"
            "  - 'location': Precise spatial description.\n"
            "  - 'original_content': Exact text/value.\n"
            "  - 'collapse_scenario': If this were changed to [Wrong Value], exactly which scientific law or logical deduction would be violated? (Be specific: e.g., 'Violates conservation of energy', 'Makes the slope negative implying anti-gravity').\n\n"
            "Output Format: Valid JSON object with keys 'core_claim' and 'anchors' (list). No markdown."
        )

        try:
            output = run_vl_inference(self.image, prompt)
            data = safe_json_parse(output, expected_type='dict')
            with open(self.cache_s0, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return data
        except Exception as e:
            print(f"   ⚠️ 阶段 0 失败：{e}")
            return {"error": str(e), "core_claim": "Unknown", "anchors": []}

    def run_stage1(self, analysis_data):
        """
        Stage 1: 生成"多样性逻辑毁灭"计划
        策略：提供谬误灵感库作为参考，鼓励 LLM 自由组合与创新，拒绝模板化。
        """
        if os.path.exists(self.cache_s1):
            with open(self.cache_s1, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        if "error" in analysis_data or not analysis_data.get("anchors"):
            return []

        print(f"   ✍️ [阶段 1] 正在构思多样化逻辑陷阱 (参考谬误库，拒绝模板化)...")
        
        anchors_str = json.dumps(analysis_data["anchors"], ensure_ascii=False)
        core_claim = analysis_data.get("core_claim", "Scientific Claim")
        n = CONFIG["candidates_per_type"] * 3 # 增加单次生成数量，以便后续筛选多样性

        # 【关键优化】谬误灵感库 (作为参考，而非限制)
        fallacy_inspiration = (
            "You may consider (but are NOT limited to) the following types of logical fallacies for inspiration:\n"
            "1. **Dimensional Mismatch**: Changing units to incompatible dimensions (e.g., Time -> Mass).\n"
            "2. **Causal Reversal**: Swapping cause and effect labels (e.g., Reactant <-> Product).\n"
            "3. **Threshold Paradox**: Shifting critical values to physically impossible ranges (e.g., Boiling point at -100°C).\n"
            "4. **Sign/Slope Inversion**: Flipping positive/negative trends or slopes contrary to theory.\n"
            "5. **Definition Contradiction**: Redefining a standard term to mean its opposite (e.g., 'Exothermic' means absorbing heat).\n"
            "6. **Contextual Absurdity**: Introducing an element that contradicts the specific experimental setup (e.g., Adding 'Oxygen' label to a vacuum chamber diagram).\n"
            "7. **Statistical Impossibility**: Changing error bars or significance markers to imply certainty where there is none, or vice versa.\n\n"
            "**CRITICAL INSTRUCTION**: Do NOT simply copy these examples. Analyze the specific scientific context of the provided image and invent the MOST DEVASTATING, UNIQUE, and CONTEXT-SPECIFIC logical error possible. The best error is one that looks plausible at a glance but collapses the entire scientific argument upon closer inspection."
        )

        all_candidates = []
        
        # 单次生成所有候选，依靠 LLM 的多样性能力
        print(f"      -> 正在生成 {n} 个多样化的毁灭方案...")
        
        prompt = (
            f"Context: {core_claim}\nAvailable Logic Anchors: {anchors_str}\n\n"
            f"Task: Generate exactly {n} DISTINCT 'Surgical Editing Plans'. Each plan must introduce a FUNDAMENTAL SCIENTIFIC ERROR that breaks the logical consistency of the image.\n\n"
            f"{fallacy_inspiration}\n\n"
            "⚠️ CRITICAL CONSTRAINTS (VIOLATION = REJECTION):\n"
            "1. **DIVERSITY IS KEY**: Ensure all {n} plans are distinct in their logic. Do not repeat the same type of error (e.g., don't make all of them unit changes). Mix different fallacy types.\n"
            "2. **CONTEXTUAL RELEVANCE**: The error MUST be tailored to the specific content of this image. A generic error (like changing '5.0' to '5.1') is FORBIDDEN.\n"
            "3. **FATAL IMPACT**: The modification must render the core claim FALSE, UNREADABLE, or PHYSICALLY IMPOSSIBLE.\n"
            "4. **VISUAL STEALTH**: The edit must look professionally typeset (same font/size), making the error subtle but logically fatal.\n"
            "5. **NO TRIVIAL CHANGES**: Forbidden: Purely visual changes (color/font style), minor precision tweaks, or fixing typos.\n\n"
            "Output Format:\n"
            "Return a JSON list of objects with keys:\n"
            "  - 'fallacy_type': A brief name for the logical error used (e.g., 'Dimensional Mismatch', 'Causal Swap').\n"
            "  - 'target_description': The specific anchor targeted.\n"
            "  - 'location': Spatial anchor.\n"
            "  - 'original_value': Current content.\n"
            "  - 'wrong_value': The new, logically catastrophic value.\n"
            "  - 'surgical_instruction': Imperative command. Must explicitly state: 'Replace [Original] with [Wrong] ensuring exact font match. The result implies [Specific Paradox].'\n"
            "  - 'logic_explanation': One sentence explaining WHY this specific change breaks the science in this context.\n\n"
            "Output ONLY a valid JSON list. No markdown."
        )
        
        try:
            output = run_vl_inference(self.image, prompt, use_sampling=True)
            plans = safe_json_parse(output, expected_type='list')
            
            valid_count = 0
            seen_logics = set() # 用于去重，确保多样性
            
            for plan in plans:
                instruction = plan.get('surgical_instruction', '').lower()
                original = str(plan.get('original_value', '')).lower()
                wrong = str(plan.get('wrong_value', '')).lower()
                logic_exp = plan.get('logic_explanation', '').lower()
                fallacy_type = plan.get('fallacy_type', 'Unknown')
                
                # 【代码级防御】多样性与质量检查
                
                # 1. 检查是否真的改变了语义
                if original == wrong or (len(original) > 3 and wrong in original and len(wrong) < len(original)):
                    continue
                
                # 2. 检查是否包含弱逻辑关键词 (样式修改)
                if any(k in instruction for k in ["color", "font style", "brightness", "shade"]):
                    if "replace" not in instruction and "change" not in instruction:
                        continue
                
                # 3. 多样性检查：避免逻辑解释高度重复
                # 简单哈希去重：如果逻辑解释太相似，跳过
                logic_hash = hash(logic_exp[:50]) # 取前50字符哈希
                if logic_hash in seen_logics:
                    # print(f"         ⚠️ 丢弃重复逻辑：{fallacy_type}")
                    continue
                seen_logics.add(logic_hash)

                # 4. 确保有具体的逻辑解释
                if not logic_exp or len(logic_exp) < 10:
                    continue

                plan['operation_type'] = fallacy_type # 映射为 operation_type 以便后续处理
                plan['id'] = f"{self.image_id}_{fallacy_type.lower().replace(' ', '_')}_{valid_count}"
                plan['status'] = 'pending'
                
                # 负向提示词优化
                plan['negative_prompt'] = (
                    "blurry text, font mismatch, size difference, color change, distorted background, "
                    "handwritten style, comic font, red circle, arrow, highlight, watermark, low resolution, "
                    "spelling error (unless part of the unit change), visible cut marks, artifact"
                )
                
                all_candidates.append(plan)
                valid_count += 1
            
            print(f"         ✅ 生成 {valid_count}/{n} 个多样化且通过自检的方案。")

        except Exception as e:
            print(f"      ⚠️ 生成失败：{e}")
            import traceback
            traceback.print_exc()

        with open(self.cache_s1, 'w', encoding='utf-8') as f:
            json.dump(all_candidates, f, indent=2, ensure_ascii=False)
        
        # 统计分布
        type_counts = {}
        for c in all_candidates:
            t = c['operation_type']
            type_counts[t] = type_counts.get(t, 0) + 1
        print(f"   ✅ 共生成 {len(all_candidates)} 个候选计划。逻辑类型分布：{type_counts}")
        return all_candidates
    
    def run_stage15(self, candidates):
        """Stage 1.5: 反事实验证 (Counterfactual Validation)"""
        if os.path.exists(self.cache_s15):
            with open(self.cache_s15, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        print(f"   🔍 [阶段 1.5] 正在进行反事实验证 (Would this break the science?)...")
        valid = []
        
        val_prompt_tpl = (
            "Role: Hostile Scientific Adversary.\n"
            "Task: Determine if the proposed edit creates a CATASTROPHIC LOGICAL FAILURE.\n\n"
            "Plan: Type={type}, Target={target}, Change: '{orig}' -> '{wrong}'.\n"
            "Instruction: {inst}\n\n"
            "Question: If a researcher saw this modified image, would they immediately conclude that the data is PHYSICALLY IMPOSSIBLE or LOGICALLY CONTRADICTORY based on domain knowledge?\n"
            "Criteria for YES:\n"
            "1. Dimensional Mismatch (e.g., Time = kg).\n"
            "2. Causal Reversal (Effect causes Cause).\n"
            "3. Threshold Violation (Phenomenon occurs at impossible conditions).\n"
            "Criteria for NO (Reject):\n"
            "1. Minor precision change (5.0 -> 5.1).\n"
            "2. Synonym swap (Big -> Large).\n"
            "3. Visual style change only.\n"
            "4. Removing non-critical info.\n\n"
            "Answer ONLY 'YES' (Fatal Error) or 'NO' (Trivial/Safe)."
        )
        
        for item in tqdm(candidates, desc="验证中", leave=False):
            summary = val_prompt_tpl.format(
                type=item['operation_type'],
                target=item['target_description'],
                orig=item['original_value'],
                wrong=item['wrong_value'],
                inst=item['surgical_instruction']
            )
            try:
                resp = run_vl_inference(self.image, summary)
                if "YES" in resp.upper():
                    item['status'] = 'validated_fatal'
                    valid.append(item)
                else:
                    print(f"      🗑️ 丢弃非致命错误：{item['wrong_value']}")
            except:
                pass
        
        # 均衡采样
        final_valid = []
        if len(valid) > CONFIG["max_final_samples"]:
            print(f"   ⚖️ 致命错误过多，均衡采样...")
            modes = list(set([v['operation_type'] for v in valid]))
            per_mode = max(1, CONFIG["max_final_samples"] // len(modes))
            random.shuffle(valid)
            for m in modes:
                subset = [v for v in valid if v['operation_type'] == m]
                final_valid.extend(subset[:per_mode])
            # 补齐
            if len(final_valid) < CONFIG["max_final_samples"]:
                pool = [v for v in valid if v not in final_valid]
                final_valid.extend(pool[:CONFIG["max_final_samples"] - len(final_valid)])
        else:
            final_valid = valid

        with open(self.cache_s15, 'w', encoding='utf-8') as f:
            json.dump(final_valid, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ 最终保留 {len(final_valid)} 个致命逻辑错误样本。")
        return final_valid

    def run_stage2(self, valid_candidates):
        """Stage 2: 执行手术刀级编辑"""
        if not valid_candidates:
            return []
        
        print(f"   🎨 [阶段 2] 正在执行高精度逻辑篡改...")
        pipeline = get_qwen_image_edit_model()

        completed_ids = set()
        final_records = []
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                completed_ids = {r['id'] for r in data if r.get('status') == 'success'}
                final_records = data
        
        new_records = []
        for item in tqdm(valid_candidates, desc="编辑中", leave=False):
            if item['id'] in completed_ids:
                continue
            
            try:
                # 【关键优化】Prompt 强调"专业伪装"
                base_instruction = item["surgical_instruction"]
                enhanced_prompt = (
                    f"{base_instruction} "
                    f"The modification must be visually indistinguishable from the original professional typesetting. "
                    f"Use the EXACT same font family, font weight, font size, and color as the surrounding text. "
                    f"Do not alter any other part of the image. The error must look like a legitimate (but wrong) scientific publication."
                )
                
                neg_prompt = item.get("negative_prompt", "")

                output_image = pipeline(
                    prompt=enhanced_prompt,
                    negative_prompt=neg_prompt,
                    image=self.image,
                    num_inference_steps=50,
                    true_cfg_scale=5.5,
                    generator=torch.Generator(device="cuda").manual_seed(42)
                ).images[0]
                
                out_filename = f"{item['id']}.png"
                out_path = os.path.join(self.output_dir, out_filename)
                output_image.save(out_path, format="PNG")
                
                record = {
                    "id": item['id'],
                    "original_image": self.image_path,
                    "degraded_image": os.path.abspath(out_path),
                    "operation_mode": item['operation_type'],
                    "target_description": item['target_description'],
                    "location": item['location'],
                    "original_value": item['original_value'],
                    "wrong_value": item['wrong_value'],
                    "instruction_used": enhanced_prompt,
                    "status": "success",
                    "logic_impact": f"This change creates a {item['operation_type']} error, rendering the core claim invalid."
                }
                new_records.append(record)
                
                current_all = final_records + new_records
                with open(self.metadata_path, 'w', encoding='utf-8') as f:
                    json.dump(current_all, f, indent=2, ensure_ascii=False)
                    
            except Exception as e:
                print(f"   ❌ 编辑失败：{e}")
                import traceback
                traceback.print_exc()
        
        return final_records + new_records

    def run(self):
        print(f"\n🚀 启动【逻辑毁灭级】退化流程：{self.image_id}")
        print("="*70)
        
        analysis = self.run_stage0()
        if "error" in analysis or not analysis.get("anchors"):
            print(f"⛔ 跳过：无法识别关键逻辑锚点。")
            return None

        candidates = self.run_stage1(analysis)
        if not candidates:
            print(f"⛔ 跳过：未生成毁灭性计划。")
            return None

        valid_candidates = self.run_stage15(candidates)
        if not valid_candidates:
            print(f"⛔ 跳过：所有计划均未通过反事实验证 (不够致命)。")
            return None

        results = self.run_stage2(valid_candidates)
        success_count = len([r for r in results if r.get('status') == 'success'])
        print(f"✅ {self.image_id} 处理完成。成功制造 {success_count} 个致命逻辑错误。")
        return results

# ================= 主入口 =================
def process_single_image(image_path: str):
    if not os.path.exists(image_path):
        print(f"❌ 文件不存在：{image_path}")
        return
    
    # 预加载模型
    get_qwen_vl_model()
    get_qwen_image_edit_model()
    
    agent = SingleImageDegradationAgent(image_path)
    return agent.run()

if __name__ == "__main__":
    img_paths = [
        "/mnt/shared-storage-user/liwenzhe/SCI-QEdit/quality_images_no_map/images/0.png",
        # 添加更多测试图片
    ]
    
    for img_path in img_paths:
        process_single_image(img_path)
import os
import json
import threading
from utils.json_parser import safe_json_parse
from utils.manifest_manager import update_image_status, batch_update_statuses, load_manifest
from configs.default_config import CONFIG
# 【最终版】Stage 0 Prompt: 寻找“非文字类”视觉实例的逻辑阿喀琉斯之踵
# 目标：识别图像中 ALL 非文字的视觉元素（包括抽象图表和具体实物），
# 找出那些“一旦其视觉状态被错误修改，就会导致科学逻辑崩溃”的关键实例。
# 核心原则：
# 1. NON-TEXT VISUALS ONLY: 只要是画出来的、拍出来的、渲染出来的视觉对象都算。唯独排除纯文本标签。
# 2. LOGICAL COLLAPSE: 修改该实例必须导致科学原理违反或因果链断裂。
# 3. RECOVERABILITY: 这种逻辑错误必须是专家可识别的，从而保证原图可恢复。
# 【关键约束】输出 JSON 的 Key 必须严格保持为：
# context, targets -> [category, description, location, original_content, significance]
PROMPT_ANALYZE = (
    "Role: Senior Scientific Image Forensic Expert specializing in Visual-Logical Dependencies.\n"
    "Task: Analyze the provided scientific image to identify 'Critical Visual Logic Anchors'.\n"
    "A 'Critical Visual Logic Anchor' is a visual element (Geometric Structure OR Functional Text) whose form or content defines the scientific logic.\n"
    "\n"
    "━━━ LOGICAL COHERENCE & RECOVERABILITY GATE (Apply FIRST to every candidate anchor) ━━━\n"
    "Before listing any anchor, ask these three questions. If ANY answer is NO, discard the anchor:\n"
    "  Q1. FUNDAMENTAL: Is this element (a visual shape like a curve/arrow OR a functional text like 'D/A', 'Input') a core logic carrier? (Exclude generic labels like 'Figure 1' or 'Voltmeter').\n"
    "  Q2. CONTRADICTION: If you alter this element (e.g., invert a curve, swap an arrow direction, OR change 'D/A' to 'A/D'), does it create a FUNDAMENTAL SCIENTIFIC CONTRADICTION with the surrounding context?\n"
    "  Q3. RECOVERABILITY: Can a domain expert detect this error and restore the correct state PURELY from surrounding visual evidence (topology, trends, connections) without outside knowledge?\n"
    "Only anchors that pass Q1 + Q2 + Q3 are valid.\n"
    "→ NOTE: Prioritize visual/geometric elements. Only select text if it acts as a functional switch (e.g., logic gates, signal flow) where changing the text breaks the system logic.\n\n"

    "SCOPE OF VALID TARGETS:\n"
    "- PRIORITY 1 (Visual Salience): Any distinct visual element that conveys information through shape, color, position, or density. This includes but is not limited to: curves, bars, data points, arrows, connectors, structural shapes, shaded regions, or distinct graphical objects.\n"
    "- PRIORITY 2 (Functional Text): Text that acts as a logic gate or parameter defining the physics (e.g., 'D/A' vs 'A/D', 'AC' vs 'DC', 'Inlet' vs 'Outlet').\n"
    "- EXCLUDE UNCONDITIONALLY: Generic descriptive labels (e.g., 'Power Supply', 'Mouse', 'Control'), axis tick labels, figure numbers, and standard atom symbols (N, O) unless they define a specific reaction path visually.\n"
    "\n"
    "CRITICAL RULES:\n"
    "1. **VISUAL FORM IS PRIMARY**: Most targets should be geometric. The scientific argument is carried by shape, slope, topology, and connectivity.\n"
    "2. **TEXT AS LOGIC SWITCH**: Text is only a target if it functions like a visual component (e.g., a label on a chip determining signal flow). If changing the text is just a 'renaming' (captioning), it is NOT a target.\n"
    "3. **LOGICAL COLLAPSE TEST**: 'If I alter this, does the narrative break?'\n"
    "   Examples that PASS: Inverting a saturation curve, reversing a flow arrow, changing 'D/A' to 'A/D' in a feedback loop (creates logic error), removing a ground connection.\n"
    "   Examples that FAIL: Changing 'N' to 'C' (ambiguous), changing 'Fig 1' to 'Fig 2', changing 'Voltage' to 'Volts' (unit label).\n"
    "4. **CONTEXTUAL RECOVERY**: The error must be obvious from the image itself (e.g., the arrow points IN but the text says OUT; the curve goes UP but the trend should be decay).\n\n"

    "--- HYBRID VISUAL-LOGICAL REASONING MODE ---\n"
    "Infer scientific logic from: curve geometry, arrow topology, structural morphology, AND functional text logic.\n\n"

    "Step 1: State the Core Scientific Claim in one sentence.\n"
    "Step 2: Apply the Logical Coherence Gate to find 4-8 valid anchors. "
    "For each, map the visual form (or functional text) to the scientific law it encodes.\n\n"

    "Required Output Format:\n"
    "Return a JSON object with:\n"
    "- 'context': The Core Scientific Claim.\n"
    "- 'targets': A list of anchor objects. "
    "Each object MUST have these EXACT keys:\n"
    "  1. 'category': Choose from [Data Visualization, Biological/Chemical Entity, "
    "Mechanical/Instrument Component, Flow/Relation Indicator, Structural Region, Functional Text] ONLY.\n"
    "  2. 'description': '<Visual shape/form OR Functional Text> which encodes <Scientific function>'. "
    "Describe the visual appearance or the specific text content first; the scientific role second.\n"
    "  3. 'location': Rich natural language spatial description. "
    "Format: '[region] + [neighbor context] + [appearance/text cue] (approx. [x_min, y_min, x_max, y_max] in 0-1000 scale)'.\n"
    "  4. 'original_content': Describe the current VISUAL STATE. "
    "For visual elements: use geometry, color, connectivity. "
    "For functional text: quote the specific text string (e.g., 'D/A').\n"
    "  5. 'significance': 'If <Visual/Text Change> happens, it violates <Scientific Principle>. "
    "Recovery is possible by <Visual/Logical Restoration Logic derived from context>'.\n\n"
    "Output JSON only. No markdown."
)

def run_step0(image_paths, chat_backend, force=False):
    tasks = []
    manifest = load_manifest()
    
    for path in image_paths:
        img_id = os.path.splitext(os.path.basename(path))[0]
        cache = os.path.join(CONFIG["paths"]["workdir_root"], img_id, "step0_analysis.json")
        
        # 检查缓存和 Manifest
        if not force and os.path.exists(cache):
            if manifest["images"].get(img_id, {}).get("steps", {}).get("0", {}).get("status") == "success":
                continue
        
        tasks.append((path, img_id, cache))

    if not tasks:
        print("[Step 0] 所有任务已完成。")
        return

    # 批量写入 pending（1次IO 替代 N次IO）
    batch_update_statuses([(img_id, "pending", None) for _, img_id, _ in tasks], 0)

    print(f"[Step 0] 收集到 {len(tasks)} 个任务，开始批量推理...")
    prompts = [PROMPT_ANALYZE] * len(tasks)
    # 直接传路径，由模型内部按需加载图像（避免一次性占用大量内存）
    images_list = [[p] for p, _, _ in tasks]

    # 批量写入 processing（1次IO 替代 N次IO）
    batch_update_statuses([(img_id, "processing", None) for _, img_id, _ in tasks], 0)

    # 线程安全计数器
    _lock = threading.Lock()
    _counts = [0, 0]  # [success_count, fail_count]

    def on_result(idx, resp):
        """每个任务完成时立即保存，实现动态保存 + 断点续跑"""
        path, img_id, cache = tasks[idx]
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        try:
            if resp.startswith("ERROR:"):
                raise ValueError(resp)
            data = safe_json_parse(resp, 'dict')

            targets = data.get('targets', [])
            # 若锚点为空（如纯化学结构图，LLM 判断无适合视觉编辑的元素），标记为不适用
            if not targets:
                raise ValueError("图像无有效视觉锚点（可能为纯文字/符号类图像），跳过退化流程")

            with open(cache, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            update_image_status(img_id, 0, "success", {"targets_count": len(targets)})
            with _lock:
                _counts[0] += 1
        except Exception as e:
            update_image_status(img_id, 0, "failed", {"error": str(e)})
            with open(cache, 'w') as f:
                json.dump({"error": str(e)}, f)
            with _lock:
                _counts[1] += 1

    chat_backend.generate_batch(prompts, images_list, on_result=on_result, temperature=0.0)

    print(f"[Step 0] 完成。成功：{_counts[0]}, 失败：{_counts[1]}")
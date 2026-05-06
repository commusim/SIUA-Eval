# degrade/step1_plan.py

import os
import json
import threading
from utils.json_parser import safe_json_parse
from utils.manifest_manager import update_image_status, batch_update_statuses, load_manifest
from configs.default_config import CONFIG

# ================= 操作类型配置（视觉逻辑优先）=================
OPS_CONFIG = [
    {
        "type": "MODIFY",
        "desc": "Visually alter GEOMETRY, TRENDS, MORPHOLOGY, or FUNCTIONAL TEXT of an existing element to introduce a detectable error whose correct state is restorable.",
        "constraint":
            "1. VISUAL TARGET PRIORITY: Primary targets are SHAPE, SLOPE, or STRUCTURE. Secondary targets are FUNCTIONAL TEXT (e.g., values, logic switches like 'ON/OFF') that change scientific meaning.\n"
            "   - Trend Reversal: Convert a rising curve to a falling one (violates positive correlation).\n"
            "   - Morphological Distortion: Deform an organelle/structure into a shape that violates known biology/physics.\n"
            "   - Directional Paradox: Reverse the visual direction of arrows in a unidirectional flow.\n"
            "   - Value Contradiction: Change a number label to contradict the visual magnitude (e.g., small bar labeled '100').\n"
            "2. LOCAL SCOPE: Modify only the target element's visual form. Leave all surrounding context intact.\n"
            "3. IUA DETECTABILITY: The modified element must be noticeably wrong — a domain expert examining the image would identify the anomaly without being told where it is.\n"
            "4. IUA RESTORABILITY: The correct original state must be inferable from AT LEAST ONE of:\n"
            "   - Visual context: other elements in the image constrain the original (e.g., a parallel control curve, spatial symmetry, connected structure).\n"
            "   - Domain knowledge: a scientific law specifies what the correct state must be (e.g., monotonic dose-response, conservation of topology).",
    },
    {
        "type": "REMOVE",
        "desc": "Surgically erase a CRITICAL VISUAL SEGMENT that breaks structural connectivity or logical completeness in a detectable and restorable way.",
        "constraint":
            "1. PARTIAL ERASURE ONLY — target a SEGMENT, not an entire object:\n"
            "   - Remove one connecting arrow (not the whole diagram).\n"
            "   - Erase only the peak portion of a curve (not the full curve).\n"
            "   - Excise one sub-structure from a larger entity (not the whole cell/molecule).\n"
            "2. NO GLOBAL DESTRUCTION: Do NOT remove entire axes, whole figures, or any region larger than ~15% of image area.\n"
            "3. INPAINTING REQUIREMENT: The erased area MUST be filled with texture consistent with the immediate surroundings (e.g., grid lines must continue, background color must match). Do NOT leave blank white/black holes unless the original background was plain.\n"
            "4. IUA DETECTABILITY: The missing segment must be noticeable — the resulting structure looks incomplete or logically broken to a domain expert.\n"
            "5. IUA RESTORABILITY: The removed element must be reconstructible from AT LEAST ONE of:\n"
            "   - Visual context: the remaining structure implies what was there (e.g., two dangling endpoints imply a connector; symmetric flanks imply a peak).\n"
            "   - Domain knowledge: the type of diagram requires that element to be present (e.g., a pathway must be connected; a closed loop must be closed).",
    },
    {
        "type": "SWAP",
        "desc": "Exchange the visual content at TWO distinct spatial locations to create a functional or logical contradiction that experts can detect and restore.",
        "constraint":
            "1. FUNCTIONAL MISMATCH: The two swapped elements must have clearly distinct scientific roles:\n"
            "   - Swap the curve shapes of two groups with opposite experimental outcomes.\n"
            "   - Exchange the visual content of two anatomically distinct regions.\n"
            "   - Swap the source-node and sink-node icons in a directional flow diagram.\n"
            "2. TWO-LOCATION SCHEMA: Use 'location_a' for the FIRST element and 'location_b' for the SECOND. Do NOT use a single 'location' field for SWAP.\n"
            "3. VISUAL SPECIFICITY: Both elements must be described purely by their geometric/structural form — size, shape, fill color, orientation. No text labels.\n"
            "4. IUA DETECTABILITY: The swapped positions must create a visually obvious functional mismatch — the contradiction should be apparent from the image alone.\n"
            "5. IUA RESTORABILITY: The original assignment must be recoverable from AT LEAST ONE of:\n"
            "   - Visual context: spatial position or neighboring elements imply which content belongs where.\n"
            "   - Domain knowledge: the functional role of each position is constrained by scientific rules (e.g., input nodes receive arrows, output nodes send them).",
    },
    {
        "type": "ADD",
        "desc": "Insert a visual element (marker, shape, structure, or line) that creates a LOGICAL CONTRADICTION or SCIENTIFIC ANOMALY based on the context of the original image.",
        "constraint":
            "1. CONTEXT-AWARE ANOMALY: The added element must contradict the specific scientific logic of the image:\n"
            "   - If the image is a Chart/Graph: Add a data point in a 'forbidden zone' (e.g., negative concentration, or violating a conservation trend).\n"
            "   - If the image is a Diagram/Schematic: Add a connection or component that breaks the flow (e.g., a short-circuit, a feedback loop causing instability, or a rogue arrow).\n"
            "   - If the image is a Micrograph/Photo: Add a structure that shouldn't exist in that environment (e.g., a vacuole in a blood vessel, or a lesion in healthy tissue).\n"
            "2. EXECUTION FEASIBILITY (Keep it Simple): The added element must be geometrically simple enough for an editing model to draw (e.g., a dot, a simple blob, a straight line, a basic geometric shape). Avoid complex textures or detailed objects (like 'add a whole mitochondria') that might cause hallucinations.\n"
            "3. VISUAL CONSISTENCY: The new element must adopt the visual style of the existing image (same color palette, stroke width, or staining style) so that the error is logical, not stylistic.\n"
            "4. IUA DETECTABILITY: The error must be a 'Wrong Presence'. An expert looks at the image and thinks: 'This object/point exists here, but physically/biologically it CANNOT be here.'\n"
            "5. IUA RESTORABILITY: The restoration is unique and obvious: The element is an intruder. Removing it restores the logical consistency of the scene."
    },
]


# ================= 各操作类型的 Few-Shot 示例（跨学科，避免偏向电路图）=================
# 每种操作类型使用来自不同科学领域的示例，防止 LLM 输出风格被单一领域带偏
# ⚠️ 所有字段均为纯视觉描述，不含文本标签或轴数值引用
FEW_SHOT_EXAMPLES = {
    # 领域：药理学曲线图 (MODIFY)
    "MODIFY": (
        "'operation_type': 'MODIFY',\n"
        "'target_description': 'The treated-group fluorescence intensity curve in the upper panel, "
        "which rises steeply from the lower-left and plateaus at high intensity across the right half of the plot area',\n"
        "'gt_wrong_description': 'The curve is redrawn with a sharp downward slope in its right half, "
        "falsely implying the treatment becomes cytotoxic rather than sustaining accumulated efficacy',\n"
        "'location': 'The upper panel of the figure, where the treated-group fluorescence intensity "
        "curve occupies most of the plot area from the left edge to the right edge, "
        "positioned above the baseline and below the top axis boundary "
        "(approx. [120, 80, 860, 420] on a 0-1000 scale)',\n"
        "'original_value': 'a smoothly rising sigmoid curve that reaches near-maximum intensity and flattens "
        "into a horizontal plateau across the right half of the panel',\n"
        "'wrong_value': 'a curve that rises to approximately 60% of panel height then falls sharply back "
        "toward the baseline in the right half of the panel',\n"
        # 修复点：确保换行符 \n 被正确包含，而不是被拼接掉
        "'surgical_instruction': 'In the specified region, redraw the curve so that after peaking at 60% height, "
        "it descends steeply back to the baseline. Ensure the line seamlessly connects to the rising segment on the left "
        "and maintains the exact same stroke width, color, and smoothness as the original plot.',\n"
        # 修复点：转义了内部的单引号 \'
        "'gt_restoration_instruction': 'Restore the flat plateau shape of the treated curve across its "
        "right half; first-order drug accumulation kinetics require a non-decreasing efficacy profile "
        "(dE/dt >= 0 after saturation), and the plateau height must match the asymptotic level visible "
        "in the steeply rising left-half segment of the same curve.'"
    ),
    
    # 领域：细胞信号通路图 (REMOVE)
    "REMOVE": (
        "'operation_type': 'REMOVE',\n"
        "'target_description': 'The solid downward-pointing arrow connecting the upper kinase activation "
        "box to the lower effector box in the central column of the signaling pathway diagram',\n"
        "'gt_wrong_description': 'The causal connector between kinase activation and effector response is "
        "severed, creating a gap that implies the signaling cascade is interrupted and the downstream effector is not activated',\n"
        # 修复点：统一了字符串拼接方式，防止换行符丢失
        "'location': 'The central column of the signaling pathway diagram, "
        "in the vertical gap between the kinase activation box above and the effector box below, "
        "flanked by upstream input nodes on the left and downstream output branches on the right "
        "(approx. [380, 310, 460, 430] on a 0-1000 scale)',\n"
        "'original_value': 'a solid black vertical arrow with a filled triangular arrowhead pointing "
        "downward, spanning the gap between the bottom edge of the kinase box and the top edge of the effector box',\n"
        "'wrong_value': 'a clean empty gap between the two boxes, with the background texture matching the surrounding area, and no connector visible',\n"
        "'surgical_instruction': 'Cleanly remove the black arrow shaft and arrowhead located between the kinase box and the effector box. Inpaint the area with the background color/texture consistent with the surrounding inter-box space, ensuring no trace of the arrow remains.',\n"
        "'gt_restoration_instruction': 'Restore the solid downward arrow to enforce signal transduction causality. The restoration is constrained by the visual pattern of the diagram: other pathways in the figure use identical vertical arrows to denote activation, and the gap between the boxes is too large to be a design choice, implying a missing connector.'"
    ),

    # 领域：细胞组分占比饼图（SWAP）
    "SWAP": (
        "'operation_type': 'SWAP',\n"
        "'target_description': 'The percentage text labels located inside the large dark-blue sector and the tiny yellow sector',\n"
        # 修复点：双引号必须双重转义 \\\" 才能在 JSON 中显示为 \"
        "'gt_wrong_description': 'The tiny yellow sliver is labeled with \\\"60%\\\", while the massive dark-blue wedge is labeled with \\\"5%\\\", creating a direct contradiction between the visual area and the annotated value',\n"
        "'location_a': 'The text label centered within the large dark-blue sector in the upper-left quadrant (approx. [250, 300, 300, 350] on a 0-1000 scale)',\n"
        "'location_b': 'The text label centered within the tiny yellow sector in the bottom-right (approx. [620, 620, 640, 640] on a 0-1000 scale)',\n"
        "'original_value': 'Label A (in large blue area): text \\\"60%\\\"; Label B (in small yellow area): text \\\"5%\\\"',\n"
        "'wrong_value': 'Label A (in large blue area): text \\\"5%\\\"; Label B (in small yellow area): text \\\"60%\\\"',\n"
        "'surgical_instruction': 'Swap the text content of the two labels. Overwrite the text inside the large dark-blue wedge to read \\\"5%\\\". Overwrite the text inside the tiny yellow sliver to read \\\"60%\\\". Keep the font style and color identical to the original.',\n"
        "'gt_restoration_instruction': 'Restore the label \\\"60%\\\" to the large sector and \\\"5%\\\" to the small sector. The error is detectable because a sector occupying ~5% of the visual area cannot geometrically represent 60% of the total, violating the principle of proportional representation in pie charts.'"
    ),

    # 领域：热力学循环图 (ADD)
    "ADD": (
        "'operation_type': 'ADD',\n"
        "'target_description': 'A new process path connecting the end of the expansion stroke back to the start, "
        "bypassing the compression phase in the P-V diagram',\n"
        "'gt_wrong_description': 'The added path creates a figure-eight crossing loop that implies the system "
        "returns to the initial state with higher pressure than physically possible without work input, "
        "violating the conservation of energy in a closed cycle',\n"
        "'location': 'The central region of the P-V diagram, specifically the empty space between the "
        "top-right expansion endpoint and the bottom-left compression start point, cutting across the existing cycle loop "
        "(approx. [300, 300, 700, 700] on a 0-1000 scale)',\n"
        "'original_value': 'empty white background within the cycle loop, with no connecting lines between the expansion end and compression start',\n"
        "'wrong_value': 'a solid red curve with an arrowhead pointing from the top-right endpoint directly to the bottom-left start point, "
        "creating a shortcut across the cycle',\n"
        "'surgical_instruction': 'Draw a solid red curve with an arrowhead that connects the top-right corner of the existing cycle "
        "directly to the bottom-left corner, cutting across the center of the loop. The line style should match the existing process lines, "
        "creating a visual shortcut that bypasses the standard return path.',\n"
        "'gt_restoration_instruction': 'Remove the red shortcut curve connecting the expansion end to the compression start; "
        "in a valid thermodynamic cycle, the system cannot return to the initial state without undergoing a specific compression process "
        "(usually along the bottom or side of the loop) to reject heat and consume work, rather than taking a direct path through the forbidden zone.'"
    ),
}

# ================= 【新增】谬误灵感库 (针对视觉实例) =================
FALLACY_INSPIRATION_BLOCK = (
    "\n--- IUA BENCHMARK CONSTRUCTION GUIDELINES ---\n"
    "Every plan you generate must produce an image that satisfies TWO properties:\n"
    "  (D) DETECTABLE: A domain expert examining the degraded image can identify that something is wrong.\n"
    "  (R) RESTORABLE: The expert can infer the correct original state from visual context OR domain knowledge.\n\n"
    "Patterns that reliably achieve both D and R (Use these as mental templates):\n"
    "1. TREND INVERSION (MODIFY): Flip a curve's slope, invert a vector field direction.\n"
    "   D: The inverted trend contradicts the expected scientific outcome.\n"
    "   R: The correct direction is constrained by the axis scale, parallel curves, or physical law.\n\n"
    "2. CRITICAL SEGMENT REMOVAL (REMOVE — partial only):\n"
    "   Target a 'load-bearing' piece: a connector arrow, a curve peak, one bond in a chain.\n"
    "   D: The remaining structure looks incomplete or disconnected.\n"
    "   R: The two dangling endpoints, symmetric flanks, or surrounding topology imply exactly one correct missing piece.\n"
    "   NOTE: Fill the erased area cleanly (inpainting) — do not leave a 'file corruption' hole.\n\n"
    "3. FUNCTIONAL SWAP (SWAP): Exchange two elements with opposite scientific roles.\n"
    "   D: The swapped positions create an obvious functional mismatch (e.g., input vs output).\n"
    "   R: Spatial position or graph topology specifies which content belongs where.\n\n"
    "4. LOGICAL IMPOSSIBILITY (ADD): Insert a visual element that creates a DIRECT VIOLATION of natural laws or system logic.\n"
    "   - NOT just a visual outlier (e.g., a red dot in a blue cluster) — that's just noise.\n"
    "   - BUT a logical paradox: e.g., a 'shortcut' arrow in a thermodynamic cycle (perpetual motion), a feedback loop causing infinite gain, or a biological structure appearing in the wrong tissue (e.g., chloroplast in a neuron).\n"
    "   D: The added element creates a 'forbidden state' that no expert would accept as valid data.\n"
    "   R: The element is the SOLE anomaly; removing it restores the physical validity of the scene.\n\n"
    "AVOID plans where R fails (The 'So What?' Test):\n"
    "   - Adding a random element that has no scientific meaning (e.g., a random blob in empty space).\n"
    "   - Removing an element whose original form cannot be inferred (no symmetry, no law).\n"
    "   - Modifying a detail so subtle (1-pixel, 3% size change) that the expert would not notice.\n"
    "-----------------------------------------------\n\n"
)

def run_step1(chat_backend, force=False):
    workdir = CONFIG["paths"]["workdir_root"]
    if not os.path.exists(workdir): return

    input_dir = CONFIG["paths"]["input_images"]

    def _find_img_path(img_id: str):
        """查找原图路径，支持 .png / .jpg"""
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(input_dir, f"{img_id}{ext}")
            if os.path.exists(p):
                return p
        return None

    # ── 扫盘校准：以磁盘文件为准，修正 manifest 中状态不一致的记录 ──────────
    manifest = load_manifest()
    calibration_updates = []
    for img_id in os.listdir(workdir):
        s1_path = os.path.join(workdir, img_id, "step1_plans.json")
        if not os.path.exists(s1_path):
            continue
        try:
            with open(s1_path, 'r', encoding='utf-8') as f:
                existing_plans = json.load(f)
            if isinstance(existing_plans, list) and len(existing_plans) > 0:
                disk_status = manifest["images"].get(img_id, {}).get("steps", {}).get("step_1", {}).get("status")
                if disk_status != "success":
                    calibration_updates.append((img_id, "success", {"plans_count": len(existing_plans), "calibrated_from_disk": True}))
        except Exception:
            pass
    if calibration_updates:
        batch_update_statuses(calibration_updates, 1)
        print(f"[Step 1] 扫盘校准：{len(calibration_updates)} 个已有计划文件写回 manifest。")
        manifest = load_manifest()  # 重新加载，确保后续逻辑使用最新状态
    # ────────────────────────────────────────────────────────────────────────

    all_tasks = []
    file_mapping = {}
    pending_ids = set()

    for img_id in os.listdir(workdir):
        dir_path = os.path.join(workdir, img_id)
        s0_file = os.path.join(dir_path, "step0_analysis.json")
        s1_file = os.path.join(dir_path, "step1_plans.json")

        if not os.path.exists(s0_file): continue

        # 跳过条件：直接扫盘，文件存在且内容有效非空则跳过，不依赖 manifest 状态
        if not force and os.path.exists(s1_file):
            try:
                with open(s1_file, 'r', encoding='utf-8') as f:
                    _existing = json.load(f)
                if isinstance(_existing, list) and len(_existing) > 0:
                    continue
            except Exception:
                pass  # 文件损坏，重新处理

        with open(s0_file, 'r', encoding='utf-8') as f:
            analysis = json.load(f)
        if "error" in analysis: continue

        file_mapping[img_id] = (s1_file, analysis)
        targets_str = json.dumps(analysis.get("targets", []), ensure_ascii=False)
        context = analysis.get("context", "")

        # 查找原图，用于规划时给 LLM 提供视觉上下文
        img_path = _find_img_path(img_id)

        # 收集 img_id，稍后批量写 pending（避免 N 次 IO）
        pending_ids.add(img_id)

        for op in OPS_CONFIG:
            op_type = op["type"]
            op_desc = op["desc"]
            constraint = op["constraint"]
            few_shot = FEW_SHOT_EXAMPLES.get(op_type, FEW_SHOT_EXAMPLES["MODIFY"])

            prompt = (
                f"Context: {context}\nAvailable Critical Visual Logic Anchors (from Step 0): {targets_str}\n\n"
                f"{FALLACY_INSPIRATION_BLOCK}"
                f"Generate exactly {CONFIG['strategy']['candidates_per_type']} DISTINCT plans for operation type: **{op_type}** to corrupt the image with a scientifically illogical but visually plausible error.\n\n"
                f"Definition: {op_desc}\n\n"
                "⚠️ CRITICAL CONSTRAINTS (VIOLATION = IMMEDIATE REJECTION):\n"
                f"1. {constraint}\n"
                "2. **VISUAL & FUNCTIONAL CONTENT RULE**: \n"
                "   - PRIMARY FOCUS: Geometric elements (curves, bars, arrows, structures).\n"
                "   - SECONDARY FOCUS (Functional Text): You MAY target text ONLY if it acts as a LOGIC SWITCH (e.g., 'D/A', 'AC/DC', 'Input/Output', '5V'). Changing this text changes the system physics.\n"
                "   - EXCLUDED: Purely descriptive labels (e.g., 'Voltmeter', 'Figure 1', 'Mouse'). Changing these is just renaming, not a scientific error.\n"
                "   - ALL descriptions must focus on visual form (shape, topology, connectivity, color, texture) or the specific functional text content.\n"
                "3. **LOCATION — Natural Language String with Embedded Coordinates**:\n"
                "   'location' MUST be a natural language string an image-editing model can use to find the target.\n"
                "   Include: (a) which panel/region; (b) neighboring visual landmarks; (c) a distinctive appearance anchor.\n"
                "   Append coordinates as supplementary reference: '(approx. [x_min, y_min, x_max, y_max] on a 0-1000 scale)'.\n"
                "   - For MODIFY / REMOVE / ADD: single 'location' string.\n"
                "   - For SWAP: 'location_a' string for the first element, 'location_b' string for the second.\n"
                "4. **LOGIC BREAKER FEASIBILITY GATE — APPLY BEFORE WRITING ANY PLAN**:\n"
                "   Imagine the image-editing model is a skilled painter who sees shapes and colors perfectly.\n"
                "   Ask: 'If I alter this element (shape OR functional text), does the scientific narrative collapse?'\n"
                "   - PASS: Inverting a curve (violates trend), erasing a connector (breaks circuit), changing 'D/A' to 'A/D' (breaks logic flow).\n"
                "   - FAIL: Changing 'N' to 'C' (ambiguous), changing 'Voltmeter' to 'Ammeter' (label only), changing 'Fig 1' to 'Fig 2'.\n"
                "   If the plan fails to create a LOGIC ERROR, DISCARD it.\n"
                "5. **IUA QUALITY GATE — APPLY TO EVERY PLAN**:\n"
                "   (D) DETECTABLE: Is the error obvious to an expert? (No 1-pixel shifts).\n"
                "   (R) RESTORABLE: Can the original be recovered from visual context (symmetry, connected endpoints) or scientific law (monotonicity)?\n"
                "   'gt_restoration_instruction' MUST explicitly state the visual or logical evidence used for recovery.\n"
                "6. **TARGET ANCHORING**:\n"
                "   'target_description' must include: (a) visual appearance; (b) spatial position; (c) neighbor relationship; (d) scientific role.\n"
                "   GOOD: 'The red sigmoid curve... rising steeply...', 'The text label D/A located inside the feedback loop box...'.\n"
                f"✅ FEW-SHOT EXAMPLE for {op_type} (Follow this EXACT style, adapt to the actual image):\n"
                f"{few_shot}\n\n"
                "Output Format:\n"
                "Return ONLY a valid JSON list of objects (no extra fields, no markdown).\n"
                "  For MODIFY / REMOVE / ADD — EXACTLY these 8 keys:\n"
                "    'operation_type', 'target_description', 'gt_wrong_description', 'location',\n"
                "    'original_value', 'wrong_value', 'surgical_instruction', 'gt_restoration_instruction'\n"
                "  For SWAP — EXACTLY these 9 keys (NO 'location' field):\n"
                "    'operation_type', 'target_description', 'gt_wrong_description', 'location_a', 'location_b',\n"
                "    'original_value', 'wrong_value', 'surgical_instruction', 'gt_restoration_instruction'\n"
                "  'surgical_instruction': 2–3 imperative sentences, ≤80 words total. Must cover:\n"
                "    (1) Identify the visual target by color, shape, and spatial position (not text labels);\n"
                "    (2) State the exact visual transformation to apply (what changes and how);\n"
                "    (3) Describe the expected final appearance so the editing model can verify the result.\n"
                "NO TEXT EXPLANATIONS. ONLY JSON."
            )

            all_tasks.append({"img_id": img_id, "op_type": op_type, "prompt": prompt, "img_path": img_path})

    if not all_tasks:
        print("[Step 1] 无新任务。")
        return

    # 批量写 pending（1次IO 替代 N次IO）
    batch_update_statuses([(img_id, "pending", None) for img_id in pending_ids], 1)

    print(f"[Step 1] 收集到 {len(all_tasks)} 个任务，开始批量推理...")
    # 批量写 processing（1次IO 替代 N次IO）
    batch_update_statuses([(t["img_id"], "processing", None) for t in all_tasks], 1)

    prompts = [t["prompt"] for t in all_tasks]
    # 每个规划任务携带原图，让 LLM 结合视觉判断而非纯靠文字描述
    images_list = [[t["img_path"]] if t.get("img_path") else None for t in all_tasks]
    img_provided = sum(1 for x in images_list if x)
    print(f"[Step 1] 图像输入：{img_provided}/{len(all_tasks)} 个任务携带原图"
          f"{'（其余降级为纯文本模式）' if img_provided < len(all_tasks) else ''}")

    # 计算每张图片的总任务数，用于判断是否全部完成
    total_per_img = {}
    for t in all_tasks:
        total_per_img[t["img_id"]] = total_per_img.get(t["img_id"], 0) + 1

    # 每张图片的独立锁 + 动态结果缓冲
    # 初始化时预读已有的 s1_file 内容，防止重跑时覆盖已有计划
    _img_locks = {img_id: threading.Lock() for img_id in total_per_img}
    _completed_count = {img_id: 0 for img_id in total_per_img}
    _results_buffer = {}
    for img_id in total_per_img:
        s1_path, _ = file_mapping[img_id]
        try:
            with open(s1_path, 'r', encoding='utf-8') as f:
                _results_buffer[img_id] = json.load(f)
            if not isinstance(_results_buffer[img_id], list):
                _results_buffer[img_id] = []
        except Exception:
            _results_buffer[img_id] = []

    def on_result(idx, resp):
        """每个任务完成时立即追加保存，实现动态存储 + 断点续跑"""
        task = all_tasks[idx]
        img_id = task["img_id"]
        s1_file, _ = file_mapping[img_id]

        # 解析本次任务的结果
        new_plans = []
        try:
            if not resp.startswith("ERROR:"):
                plans = safe_json_parse(resp, 'list')
                for i, p in enumerate(plans):
                    p['operation_type'] = task["op_type"]
                    p['id'] = f"{img_id}_{task['op_type'].lower()}_{i}"
                    new_plans.append(p)
        except Exception as e:
            print(f"  ⚠️ 解析 {task['op_type']} 计划失败: {e}")

        # 线程安全地更新缓冲并写文件
        with _img_locks[img_id]:
            # 去重：已有相同 id 的计划不重复写入
            existing_ids = {p.get('id') for p in _results_buffer[img_id]}
            added = [p for p in new_plans if p.get('id') not in existing_ids]
            _results_buffer[img_id].extend(added)
            _completed_count[img_id] += 1

            # 动态写入：每次有任务完成就更新磁盘文件
            try:
                os.makedirs(os.path.dirname(s1_file), exist_ok=True)
                with open(s1_file, 'w', encoding='utf-8') as f:
                    json.dump(_results_buffer[img_id], f, indent=2, ensure_ascii=False)
            except Exception as e:
                print(f"  ⚠️ 写入 {img_id} 失败: {e}")

            # 所有操作类型任务完成时更新 manifest 状态
            if _completed_count[img_id] == total_per_img[img_id]:
                update_image_status(img_id, 1, "success",
                                    {"plans_count": len(_results_buffer[img_id])})

    chat_backend.generate_batch(prompts, images_list, on_result=on_result, temperature=0.8)

    total_plans = sum(len(v) for v in _results_buffer.values())
    print(f"[Step 1] 完成。共生成 {total_plans} 个有效计划。")
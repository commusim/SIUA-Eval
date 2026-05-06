import os
import io
import json
import base64
import time
import re
import requests
from PIL import Image
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# IUA-v2: Image Usability Assessment for Pixel-Level Scientific Diagram Editing
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an IUA (Image Usability Assessment) verifier specializing in **Scientific Image Correction**.
Your goal is to filter images for a benchmark where AI must **correct errors** or **evolve** the image.
Acceptable images must be **scientifically meaningful**, **structurally editable**, and **visually sparse enough** to allow for local modifications.

━━━  HARD REJECT RULES (Immediate Disqualification) ━━━
If the image matches ANY of the following, return JSON immediately. Set all scores to 0.

1.  **Trivial or Uneditable Static Entities**:
    -   **Too Simple:** A single benzene ring, a simple water molecule (H2O), or basic shapes.
    -   **Uneditable/Photo:** A photo of a crystal, a blurry microscopic image of a cell, or a 3D rendering.
    -   *Reasoning*: We need schematic diagrams, not photos or trivial doodles.

2.  **All Statistical Charts & Data Visualizations**:
    -   **Scope:** Bar charts, line graphs, pie charts, scatter plots, heatmaps, histograms.
    -   *Reasoning*: These represent data trends, not structural logic. You cannot "edit" a data point logically in a way that creates a scientific error; you can only change the data value.

3.  **Pure Data Listings & Tables**:
    -   Grids, rows, columns of numbers/text.

4.  **Text-Heavy / Caption-Dependent (The "Self-Explanatory" Test)**:
    -   Diagrams where the logic is hidden in the text, or where the image is meaningless without reading a caption or legend.
    -   *Reasoning*: For the AI to correct the image, the logic must be visually encoded. If a human cannot understand the mechanism just by looking at the image, it is rejected.

5.  **Low Resolution**: < 256x256 pixels.

6.  **Overly Complex / Visual Hairball (The "Untangle" Test)**:
    -   Images where elements are too dense, overlapping, or fused to be distinguished as separate entities.
    -   *Examples:* Surface-rendered proteins (like a 3D blob), complex neural network graphs with overlapping nodes, "hairball" interaction maps.
    -   *Reasoning*: These are impossible to "degrade" locally (e.g., you cannot change "one atom" in a solid blob). We need distinct, separable elements.

━━━  SCORING DIMENSIONS (The "Editability" Test) ━━━
Only evaluate if the image passes the Hard Reject filters.

[A] S1: Scientific Logic (Mechanism vs. Structure)
**Definition:** Does the image depict a clear scientific concept that is not just data?
-   **Score 1 (Pass):**
    -   **Mechanism:** Flowcharts, signaling pathways, experimental setups (shows flow/interaction).
    -   **Structure:** Complex chemical structures (drug candidates), circuit diagrams, geometric proofs (shows distinct parts).
-   **Score 0 (Fail):** Simple stats, trivial shapes.

[B] S2: Visual Granularity (The "Separability" Test)
**Definition:** Are the visual elements distinct and separable?
-   **Score 1 (High Granularity):** Elements (atoms, boxes, arrows) are clearly distinct. You can point to one element without touching the others. (e.g., Ball-and-stick models, distinct boxes in a flowchart).
-   **Score 0 (Low Granularity):** Elements are fused or overlapping. (e.g., Space-filling models, surface meshes).

[C] S3: Correction Potential (The "Error" Test)
**Definition:** Is the structure complex enough that an AI could make a "logical error" in reconstructing it?
-   **Score 1 (High Potential):** Complex topology (rings, branches, loops).
    -   *Examples:* A molecule with stereochemistry, a multi-loop circuit.
-   **Score 0 (Low Potential):** A straight line, a single circle.

[U4a] D1: Logical Consistency
-   **Score 1:** The visual flow or chemical valency looks plausible/correct.

[U4b] D2: Spatial Validity
-   **Score 1:** Hierarchy and grouping are visually distinct.

[U4c] D3: Visual Syntax Consistency
-   **Score 1:** Consistent use of lines, bonds, and colors.
"""

USER_PROMPT = """\
Analyze the image step-by-step:
1.  **Check Hard Rejects:** Is it a chart/graph? A table? A photo? A "hairball" 3D model? Or does it need text to understand? If yes -> REJECT.
2.  **Check S1 (Logic):** Is it a mechanism or a complex structure?
3.  **Check S2 (Granularity):** Are the elements distinct and separable (not fused together)?
4.  Return ONLY a JSON object.

{
  "reason": "Short reason (e.g., 'Pass: Clear mechanism', 'Pass: Complex molecule with distinct bonds', 'Hard Reject: Visual Hairball - fused 3D model', 'Hard Reject: Line Graph', 'Hard Reject: Microscopy photo')",
  "scores": {
    "A": 0,
    "B": 0,
    "C": 0,
    "D": 0,
    "U4a": 0,
    "U4b": 0,
    "U4c": 0
  }
}
"""

# ── 默认配置 ───────────────────────────────────────────────────────────────────
DEFAULT_API_BASE = "http://35.220.164.252:3888/v1"
DEFAULT_API_KEY  = "sk-e9ZhjMt6at9axUWTloLJSmizxKLb6JKFtiahk4KULHeUdtso"
DEFAULT_MODEL    = "doubao-seed-1-6-vision-250815"
DEFAULT_WORKERS  = 50
DEFAULT_TIMEOUT  = 60
SCORE_KEYS       = ("A", "B", "C", "D", "U4a", "U4b", "U4c")
MAX_IMAGE_SIDE   = 1600


def _parse_vlm_response(content: str) -> Dict:
    """ 强化解析器：处理空内容、Markdown 包装、推理前缀，并重算 D """
    content = content.strip()
    print(content)
    # import pdb; pdb.set_trace()
    # 空内容（思考模型 max_tokens 不足时内部推理耗尽，content 为空）
    if not content:
        return {
            "is_suitable": False,
            "reason": "empty_content",
            "scores": {k: 0 for k in SCORE_KEYS},
            "anchor_count": 0,
        }

    # 清理 Markdown 包装
    if content.startswith("```json"):
        content = content[7:-3].strip()
    elif content.startswith("```"):
        content = content[3:-3].strip()

    _fail = lambda r: {
        "is_suitable": False,
        "reason": r,
        "scores": {k: 0 for k in SCORE_KEYS},
        "anchor_count": 0,
    }

    res = None
    try:
        res = json.loads(content)
    except json.JSONDecodeError:
        # 回退：找 "reason" 关键字前最后一个 { 作为 JSON 起点
        # 避免推理前缀文本中的 {} 干扰
        try:
            r_idx = content.rfind('"reason"')
            start = content.rfind("{", 0, r_idx) if r_idx != -1 else content.rfind("{")
            end   = content.rfind("}") + 1
            if start != -1 and end > start:
                res = json.loads(content[start:end])
        except Exception:
            pass

    if res is None:
        return _fail("parse_failed")

    def _to_bit(x):
        if isinstance(x, bool):   return 1 if x else 0
        if isinstance(x, (int, float)): return 1 if x > 0.5 else 0 # 修复点：兼容 1, 2, 0.8
        if isinstance(x, str):
            return 1 if x.strip().lower() in ("1", "true", "yes", "ok", "pass") else 0
        return 0

    scores_raw = res.get("scores", {})
    if not isinstance(scores_raw, dict):
        scores_raw = {}

    u4a = _to_bit(scores_raw.get("U4a"))
    u4b = _to_bit(scores_raw.get("U4b"))
    u4c = _to_bit(scores_raw.get("U4c"))
    d_computed = 1 if (u4a == 1 and u4b == 1 and u4c == 1) else 0

    scores = {
        "A":   _to_bit(scores_raw.get("A")),
        "B":   _to_bit(scores_raw.get("B")),
        "C":   _to_bit(scores_raw.get("C")),
        "D":   d_computed,
        "U4a": u4a,
        "U4b": u4b,
        "U4c": u4c,
    }

    # 修复核心逻辑：必须同时具备 A, B, C, D (去掉了 OR)
    is_suitable = scores["A"] == 1 and scores["B"] == 1 and scores["C"] == 1 and scores["D"] == 1
    
    # 修复点：从 JSON 中提取 reason，如果提取不到，用字段级的 reason
    reason = str(res.get("reason", "No reason provided"))[:120]
    
    # 修复点：Hard Reject 关键词检查（双重保险）
    reject_keywords = ["chart", "graph", "hairball", "photo", "table", "text-heavy", "blurry"]
    if any(kw in reason.lower() for kw in reject_keywords):
        return _fail(f"hard_reject_detected: {reason}")

    anchor_count = sum(scores[k] for k in ("A", "B", "C", "D"))

    return {"is_suitable": is_suitable, "reason": reason,
            "scores": scores, "anchor_count": anchor_count}


def _call_single(args) -> Tuple[int, Dict, Dict]:
    """
    处理单个 item：图像编码 + API 调用 + 解析。
    与 api_models.py 保持一致的线程任务签名。
    返回 (idx, item, result)。
    """
    idx, item, api_base, api_key, model, timeout = args

    _fail = lambda r: {
        "is_suitable": False, "reason": r,
        "scores": {k: 0 for k in SCORE_KEYS}, "anchor_count": 0,
    }

    # ── 1. 图像编码 ──────────────────────────────────────────────────────────
    path = item.get("new_absolute_path") or item.get("image_path", "")
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            if max(img.size) > MAX_IMAGE_SIDE:
                ratio = MAX_IMAGE_SIDE / max(img.size)
                img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            del img, buf
    except Exception as e:
        return idx, item, _fail(f"encode_error: {e}")

    # ── 2. API 调用（含重试）────────────────────────────────────────────────
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": USER_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]},
        ],
        "max_tokens": 4000,
        "temperature": 0.0,
    }
    del b64

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    url = api_base.rstrip("/") + "/chat/completions"

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"].strip()
                return idx, item, _parse_vlm_response(content)
            elif resp.status_code in (429, 500, 503):
                time.sleep(2 ** attempt)
            else:
                return idx, item, _fail(f"http_{resp.status_code}")
        except requests.Timeout:
            if attempt == 2:
                return idx, item, _fail("timeout")
            time.sleep(2)
        except Exception as e:
            return idx, item, _fail(str(e)[:60])

    return idx, item, _fail("max_retry_exceeded")


def run_llm_filter(
    mapping: List[Dict],
    api_base: str = DEFAULT_API_BASE,
    api_key: str = DEFAULT_API_KEY,
    model: str = DEFAULT_MODEL,
    max_workers: int = DEFAULT_WORKERS,
    timeout: int = DEFAULT_TIMEOUT,
    verbose: bool = True,
) -> Tuple[List[Dict], Dict]:
    """
    IUA-v2 筛选器，使用 ThreadPoolExecutor 分块并发，与 api_models.py 保持一致的模式。
    chunk_size = max_workers * 3，每批完成后 GC 释放图像内存。
    """
    total   = len(mapping)
    results = [None] * total

    if verbose:
        print(f"\n[IUA-v2] 输入 {total} 条，并发={max_workers}，模型={model}")

    tasks = [
        (i, mapping[i], api_base, api_key, model, timeout)
        for i in range(total)
    ]

    with tqdm(total=total, desc="IUA-v2 Filtering", disable=not verbose) as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(_call_single, task): task[0]
                for task in tasks
            }
            for future in as_completed(future_to_idx):
                try:
                    idx, item, result = future.result()
                    results[idx] = (item, result)
                except Exception as e:
                    idx = future_to_idx[future]
                    results[idx] = (mapping[idx], {
                        "is_suitable": False, "reason": f"Err:{e}",
                        "scores": {k: 0 for k in SCORE_KEYS}, "anchor_count": 0,
                    })
                pbar.update(1)

    # ── 后处理统计 ────────────────────────────────────────────────────────────
    passed: List[Dict] = []
    error_count  = 0
    anchor_sum   = 0
    score_totals = {k: 0 for k in SCORE_KEYS}
    reject_reasons: Dict[str, int] = {}

    for entry in results:
        if entry is None:
            continue
        item, res = entry

        item["_llm_suitable"]     = res["is_suitable"]
        item["_llm_reason"]       = res["reason"]
        item["_llm_scores"]       = res["scores"]
        item["_llm_anchor_count"] = res["anchor_count"]

        for k in SCORE_KEYS:
            score_totals[k] += res["scores"].get(k, 0)

        if res["is_suitable"]:
            passed.append(item)
            anchor_sum += res["anchor_count"]
        else:
            error_count += 1
            key = res["reason"][:40]
            reject_reasons[key] = reject_reasons.get(key, 0) + 1

    pass_rate = f"{len(passed) / total * 100:.1f}%" if total else "0%"
    stats = {
        "input_count":        total,
        "passed_count":       len(passed),
        "rejected_count":     error_count,
        "pass_rate":          pass_rate,
        "avg_score":          round(anchor_sum / len(passed) / 4, 2) if passed else 0,
        "score_pass_rates":   {k: f"{score_totals[k]/total*100:.1f}%" for k in SCORE_KEYS},
        "top_reject_reasons": sorted(reject_reasons.items(), key=lambda x: -x[1])[:10],
    }

    if verbose:
        print(f" IUA-v2 过滤：{total} → {len(passed)} 通过（{pass_rate}），拒绝 {error_count}")
        print(" 各维度通过率: " +
              " | ".join(f"{k}={stats['score_pass_rates'][k]}" for k in SCORE_KEYS))
        if reject_reasons:
            print(" Top 拒绝原因：")
            for reason, cnt in stats["top_reject_reasons"]:
                print(f"   [{cnt:3d}] {reason}")

    return passed, stats

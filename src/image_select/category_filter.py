import io
import json
import base64
import time
import re
import requests
from PIL import Image
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ── 默认配置 ────────────────────────────────────────────────────────────────
DEFAULT_API_BASE = "http://35.220.164.252:3888/v1"
DEFAULT_API_KEY  = "sk-e9ZhjMt6at9axUWTloLJSmizxKLb6JKFtiahk4KULHeUdtso"
DEFAULT_MODEL    = "doubao-seed-1-6-vision-250815"
DEFAULT_WORKERS  = 50
DEFAULT_TIMEOUT  = 60
MAX_IMAGE_SIDE   = 1600

# ── 目标分类标签 (10 类) ────────────────────────────────────────────────────
# 这里定义了所有允许的类别，模型必须从中选择一个
TARGET_LABELS = [
    "mathematics",
    "physics",
    "chemistry",
    "biology",
    "medicine",
    "engineering",
    "computer_science",
    "geography",
    "history",
    "social_science"
]

SYSTEM_PROMPT = f"""
You are a strict image classifier. 
Your task is to classify the input image into exactly one of the following categories:

{json.dumps(TARGET_LABELS, indent=2)}

Rules:
1. Choose the most appropriate category based on the visual content.
2. Output ONLY a valid JSON object.
3. Do not output any text other than the JSON.
"""

USER_PROMPT = """
Classify this image.
"""

def _parse_category(text: str) -> str:
    """
    极其严格的解析逻辑：
    1. 提取 JSON
    2. 检查 category 字段是否在白名单中
    3. 不在白名单则强制归为 other
    """
    text = text.strip()
    print(text)
    # 1. 清洗 Markdown
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text).rstrip("```").strip()
    
    # 2. 提取 JSON
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # 尝试正则提取
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if not m:
            return "other"
        try:
            data = json.loads(m.group())
        except json.JSONDecodeError:
            return "other"
    
    # 3. 获取并校验类别
    cat = str(data.get("category", "")).strip().lower()
    
    # 简单的模糊匹配修正 (防止模型拼写错误)
    synonyms = {
        "math": "mathematics", "stats": "mathematics", 
        "chem": "chemistry", "bio": "biology", 
        "med": "medicine", "eng": "engineering", 
        "cs": "computer_science", "comp_sci": "computer_science", 
        "geo": "geography", "geology": "geography", 
        "hist": "history", "social": "social_science", "econ": "social_science"
    }
    
    # 先查同义词，再查白名单
    final_cat = synonyms.get(cat, cat)
    
    if final_cat in TARGET_LABELS:
        return final_cat
    
    return "other"


def _classify_single(args) -> Tuple[int, Dict, str]:
    """处理单个 item"""
    idx, item, api_base, api_key, model, timeout = args

    # ── 图像编码 ──────────────────────────────────────────────────────────────
    path = item.get("new_absolute_path") or item.get("selected_path") or item.get("image_path", "")
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            # 缩放
            if max(img.size) > MAX_IMAGE_SIDE:
                ratio = MAX_IMAGE_SIDE / max(img.size)
                img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            del img, buf
    except Exception:
        return idx, item, "other"

    # ── API 调用 ─────────────────────────────────────────────────────────────
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": USER_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]},
        ],
        "max_tokens": 1024, # 减少 token 消耗，只需要输出类别
        "temperature": 0.0,
    }
    del b64
    
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    url = api_base.rstrip("/") + "/chat/completions"

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"].strip()
                return idx, item, _parse_category(text)
            elif resp.status_code in (429, 500, 503):
                time.sleep(2 ** attempt)
            else:
                return idx, item, "other"
        except Exception:
            if attempt == 2: return idx, item, "other"
            time.sleep(2)

    return idx, item, "other"


def run_category_filter(
    mapping: List[Dict],
    api_base: str = DEFAULT_API_BASE,
    api_key: str = DEFAULT_API_KEY,
    model: str = DEFAULT_MODEL,
    max_workers: int = DEFAULT_WORKERS,
    timeout: int = DEFAULT_TIMEOUT,
    verbose: bool = True,
) -> Tuple[List[Dict], Dict]:
    """主执行函数"""
    total = len(mapping)
    if verbose:
        print(f"\n[Category] 开始分类: {total} 条数据...")

    tasks = [(i, mapping[i], api_base, api_key, model, timeout) for i in range(total)]
    results = [None] * total

    with tqdm(total=total, desc="Classifying", disable=not verbose) as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {executor.submit(_classify_single, task): task[0] for task in tasks}
            for future in as_completed(future_to_idx):
                try:
                    idx, item, category = future.result()
                    results[idx] = (item, category)
                except Exception:
                    idx = future_to_idx[future]
                    results[idx] = (mapping[idx], "other")
                pbar.update(1)

    # ── 统计 ────────────────────────────────────────────────────────────────
    category_counts: Dict[str, int] = {}
    annotated: List[Dict] = []

    for entry in results:
        if entry is None: continue
        item, category = entry
        item["_category"] = category
        category_counts[category] = category_counts.get(category, 0) + 1
        annotated.append(item)

    stats = {
        "total": total,
        "distribution": dict(sorted(category_counts.items(), key=lambda x: -x[1])),
    }

    if verbose:
        print(" 分类结果：")
        for cat, cnt in stats["distribution"].items():
            print(f"   {cat:<20} {cnt:5d}  ({cnt / total * 100:.1f}%)")

    return annotated, stats
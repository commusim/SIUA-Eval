"""
图像去重模块
两轮去重：
  Round 1 — MD5 精确哈希去重（完全相同文件）
  Round 2 — pHash 感知哈希去重（视觉近似重复，汉明距离 <= threshold）
"""

import hashlib
import io
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

from PIL import Image
from tqdm import tqdm

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False
    print("⚠️  imagehash 未安装，将跳过 pHash 去重（仅做 MD5 去重）。pip install imagehash")


# ── 工具函数 ──────────────────────────────────────────────────────────────────

def _get_image_path(item: dict) -> str:
    """兼容多种路径字段名"""
    for key in ("new_absolute_path", "original_path", "image_path"):
        p = item.get(key, "")
        if p:
            return p
    return ""


def _compute_md5(path: str) -> str:
    """计算文件 MD5"""
    try:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


def _compute_phash(path: str) -> str:
    """计算图像感知哈希（pHash）"""
    if not HAS_IMAGEHASH:
        return ""
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            return str(imagehash.phash(img))
    except Exception:
        return ""


def _hamming(a: str, b: str) -> int:
    """两个十六进制 pHash 字符串的汉明距离"""
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    except Exception:
        return 999


# ── 主函数 ────────────────────────────────────────────────────────────────────

def run_dedup(
    mapping: List[Dict],
    phash_threshold: int = 8,
    workers: int = 16,
    verbose: bool = True,
) -> Tuple[List[Dict], Dict]:
    """
    对 mapping 列表执行两轮去重。

    Args:
        mapping:          source_mapping 条目列表
        phash_threshold:  pHash 汉明距离阈值，<= 该值视为重复（默认 8）
        workers:          并发计算哈希的线程数
        verbose:          是否打印进度

    Returns:
        (deduped_list, stats_dict)
        deduped_list 中每条记录附加了 _dedup_md5 字段
    """
    total = len(mapping)
    if verbose:
        print(f"\n[Dedup] 输入 {total} 条，pHash 阈值={phash_threshold}")

    paths = [_get_image_path(item) for item in mapping]

    # ── Round 1: 并发计算 MD5 ─────────────────────────────────────────────────
    md5s: List[str] = [""] * total
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_map = {pool.submit(_compute_md5, p): i for i, p in enumerate(paths) if p}
        it = tqdm(as_completed(fut_map), total=len(fut_map),
                  desc="[1/2] 计算 MD5", disable=not verbose)
        for fut in it:
            md5s[fut_map[fut]] = fut.result()

    seen_md5: set = set()
    after_md5: List[int] = []  # 保留的索引
    for i, m in enumerate(md5s):
        if not m or m not in seen_md5:
            seen_md5.add(m)
            after_md5.append(i)

    md5_removed = total - len(after_md5)
    if verbose:
        print(f"  MD5 去重：移除 {md5_removed} 条，剩余 {len(after_md5)} 条")

    if not HAS_IMAGEHASH or phash_threshold < 0:
        # 跳过 pHash，直接输出
        deduped = []
        for i in after_md5:
            item = dict(mapping[i])
            item["_dedup_md5"] = md5s[i]
            deduped.append(item)
        stats = {
            "input": total, "after_md5": len(after_md5),
            "after_phash": len(after_md5),
            "md5_removed": md5_removed, "phash_removed": 0,
        }
        if verbose:
            print(f"[Dedup] 完成，最终 {len(deduped)} 条")
        return deduped, stats

    # ── Round 2: 并发计算 pHash ───────────────────────────────────────────────
    candidate_paths = [paths[i] for i in after_md5]
    phashes: List[str] = [""] * len(after_md5)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_map2 = {pool.submit(_compute_phash, p): j
                    for j, p in enumerate(candidate_paths) if p}
        it2 = tqdm(as_completed(fut_map2), total=len(fut_map2),
                   desc="[2/2] 计算 pHash", disable=not verbose)
        for fut in it2:
            phashes[fut_map2[fut]] = fut.result()

    # 顺序扫描，O(n²) 对去重，适合几千张规模
    kept_indices: List[int] = []   # 在 after_md5 中的下标
    kept_hashes: List[str] = []

    for j, ph in enumerate(phashes):
        if not ph:
            # 计算失败的直接保留
            kept_indices.append(j)
            kept_hashes.append(ph)
            continue
        is_dup = False
        for kh in kept_hashes:
            if kh and _hamming(ph, kh) <= phash_threshold:
                is_dup = True
                break
        if not is_dup:
            kept_indices.append(j)
            kept_hashes.append(ph)

    phash_removed = len(after_md5) - len(kept_indices)
    if verbose:
        print(f"  pHash 去重：移除 {phash_removed} 条，剩余 {len(kept_indices)} 条")

    # ── 构建最终列表 ──────────────────────────────────────────────────────────
    deduped: List[Dict] = []
    for j in kept_indices:
        orig_i = after_md5[j]
        item = dict(mapping[orig_i])
        item["_dedup_md5"] = md5s[orig_i]
        deduped.append(item)

    stats = {
        "input": total,
        "after_md5": len(after_md5),
        "after_phash": len(deduped),
        "md5_removed": md5_removed,
        "phash_removed": phash_removed,
        "total_removed": md5_removed + phash_removed,
    }

    if verbose:
        print(f"[Dedup] 完成，最终保留 {len(deduped)} 条"
              f"（共移除 {stats['total_removed']} 条）")

    return deduped, stats

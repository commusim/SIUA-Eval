"""
图像源数据筛选 Pipeline

四阶段串联：
  Step 1  Q-Score 质量过滤（按阈值筛选，构建 source_mapping）
  Step 2  Hash 去重（MD5 + pHash）+ 复制图像到 images/
  Step 3  LLM IUA-v2 退化适合性判断
  Step 4  复制精选图像 + 可选分层下采样小样本集

用法：
  # 完整流程
  python pipeline_select.py --config ../configs/api_config.json

  # 完整流程 + 生成 100 张小样本集
  python pipeline_select.py --config ../configs/mini_batch.json --sample --sample-size 100

  # 从 Step 3 开始（已有 source_mapping_deduped.json）
  python pipeline_select.py --config ../configs/api_config.json --start-step 3

  # 跳过 LLM 过滤
  python pipeline_select.py --config ../configs/api_config.json --skip-llm
"""

import json
import math
import os
import shutil
import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# 确保 src/ 在 path 中
_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from image_select.dedup_hash import run_dedup
from image_select.llm_filter import run_llm_filter
from image_select.category_filter import run_category_filter


# ── 路径配置 ──────────────────────────────────────────────────────────────────
DEFAULT_DATA_JSON_DIR = "/mnt/shared-storage-user/liwenzhe/data_edit/data_json"
DEFAULT_OUTPUT_ROOT   = Path(__file__).resolve().parent.parent.parent / "selected_source"

# ── 各数据集过滤阈值 ──────────────────────────────────────────────────────────
DATASET_CONFIGS = [
    {
        "name":     "BMMR",
        "files":    ["BMMR.json"],
        "min_subj": 3.15,
        "min_obj":  4.0,
        "max_sum":  None,
    },
    {
        "name":     "OmniScience",
        "files":    ["score_0_8.json", "score_8_16.json", "score_16_24.json"],
        "min_subj": 3.6,
        "min_obj":  3.7,
        "max_sum":  7.5,
    },
    {
        "name":     "ChemVLM",
        "files":    ["ChemVLM.json"],
        "min_subj": 3.2,
        "min_obj":  4.2,
        "max_sum":  None,
    },
    {
        "name":     "GenExam",
        "files":    ["GenExam.json"],
        "min_subj": 3.4,
        "min_obj":  4.0,
        "max_sum":  None,
    },
    {
        "name":     "ScienceQA",
        "files":    ["ScienceQA.json"],
        "min_subj": 3.0,
        "min_obj":  3.0,
        "max_sum":  None,
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_image_path(raw) -> Optional[str]:
    """解析 image_path 字段：支持字符串和列表两种格式"""
    if isinstance(raw, str):
        return raw if raw else None
    if isinstance(raw, list):
        for p in raw:
            if isinstance(p, str) and p and os.path.exists(p):
                return p
        for p in raw:
            if isinstance(p, str) and p:
                return p
    return None


def _load_json(file_path: str) -> List[Dict]:
    if not os.path.exists(file_path):
        print(f"   ⚠️  文件未找到: {file_path}")
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [data] if isinstance(data, dict) else (data if isinstance(data, list) else [])
    except json.JSONDecodeError as e:
        print(f"   ❌ JSON 解析失败 {file_path}: {e}")
        return []


def _filter_by_score(data: List[Dict], min_subj: float,
                     min_obj: float, max_sum) -> List[Dict]:
    result = []
    for item in data:
        s = float(item.get("subj_score", 0))
        o = float(item.get("obj_score", 0))
        if s < min_subj or o < min_obj:
            continue
        if max_sum is not None and (s + o) > max_sum:
            continue
        result.append(item)
    return result


def _load_api_config(config_path: str) -> Dict:
    if not config_path or not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg.get("model_config", {})


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Q-Score 过滤，构建 source_mapping
# ─────────────────────────────────────────────────────────────────────────────

def run_step1(data_json_dir: str, output_root: Path) -> List[Dict]:
    mapping_file = output_root / "source_mapping.json"

    if mapping_file.exists():
        print(f"[Step 1] source_mapping.json 已存在，直接加载（跳过重建）。")
        with open(mapping_file, "r", encoding="utf-8") as f:
            return json.load(f)

    output_root.mkdir(parents=True, exist_ok=True)
    print(f"[Step 1] 开始 Q-Score 过滤，数据目录: {data_json_dir}")

    global_mapping: List[Dict] = []
    total_orig = 0
    total_filtered = 0

    for cfg in DATASET_CONFIGS:
        ds_name = cfg["name"]
        merged  = []
        for fname in cfg["files"]:
            full  = os.path.join(data_json_dir, fname)
            chunk = _load_json(full)
            for item in chunk:
                item["_source_file"] = fname
            merged.extend(chunk)

        if not merged:
            print(f"   ⚠️  {ds_name}：无数据，跳过")
            continue

        total_orig += len(merged)
        filtered    = _filter_by_score(merged, cfg["min_subj"], cfg["min_obj"], cfg["max_sum"])
        total_filtered += len(filtered)
        ratio = len(filtered) / len(merged) * 100
        print(f"   {ds_name}: {len(merged)} → {len(filtered)} ({ratio:.1f}%)")

        for item in filtered:
            orig_path = _resolve_image_path(item.get("image_path", ""))
            if not orig_path or not os.path.exists(orig_path):
                continue
            global_mapping.append({
                "original_path":     orig_path,
                "new_absolute_path": orig_path,
                "source_json_file":  item.get("_source_file", ""),
                "dataset_source":    ds_name,
                "scores": {
                    "subj_score": item["subj_score"],
                    "obj_score":  item["obj_score"],
                    "sum_score":  item["subj_score"] + item["obj_score"],
                },
            })

    with open(mapping_file, "w", encoding="utf-8") as f:
        json.dump(global_mapping, f, indent=2, ensure_ascii=False)

    print(f"[Step 1] 完成：原始 {total_orig} → 过滤 {total_filtered} 条")
    print(f"   映射文件: {mapping_file}")
    return global_mapping


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Hash 去重 + 复制图像
# ─────────────────────────────────────────────────────────────────────────────

def run_step2(mapping: List[Dict], output_root: Path,
              phash_threshold: int) -> List[Dict]:
    dedup_file = output_root / "source_mapping_deduped.json"

    if dedup_file.exists():
        print(f"[Step 2] source_mapping_deduped.json 已存在，直接加载（跳过去重）。")
        with open(dedup_file, "r", encoding="utf-8") as f:
            return json.load(f)

    deduped, stats = run_dedup(mapping, phash_threshold=phash_threshold, verbose=True)

    # 去重后复制图像到 images/
    images_dir = output_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Step 2] 正在复制 {len(deduped)} 张去重后图像 → {images_dir}")

    ds_counters: Dict[str, int] = {}
    updated: List[Dict] = []
    copied, failed = 0, 0

    for item in deduped:
        orig_path = (item.get("original_path")
                     or item.get("new_absolute_path")
                     or item.get("image_path", ""))
        if not os.path.exists(orig_path):
            failed += 1
            continue

        ds  = item.get("dataset_source", "unknown")
        ds_counters[ds] = ds_counters.get(ds, 0) + 1
        suffix   = Path(orig_path).suffix.lower() or ".jpg"
        new_name = f"{ds}_{ds_counters[ds]:05d}{suffix}"
        target   = images_dir / new_name

        try:
            shutil.copy2(orig_path, target)
            copied += 1
        except Exception as e:
            print(f"   ❌ 复制失败 {Path(orig_path).name}: {e}")
            failed += 1
            continue

        new_item = dict(item)
        new_item.update({
            "new_filename":      new_name,
            "new_relative_path": f"images/{new_name}",
            "new_absolute_path": str(target),
        })
        updated.append(new_item)

    print(f"   复制完成：成功 {copied}，失败 {failed}")
    print(f"   去重后各数据集分布：")
    for ds, cnt in sorted(ds_counters.items()):
        print(f"     {ds}: {cnt} 张")

    with open(dedup_file, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2, ensure_ascii=False)

    print(f"[Step 2] 结果保存至: {dedup_file}")
    return updated


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: LLM IUA 过滤
# ─────────────────────────────────────────────────────────────────────────────

def run_step3(mapping: List[Dict], output_root: Path,
              api_base: str, api_key: str, model: str,
              max_workers: int, timeout: int) -> List[Dict]:
    final_file = output_root / "final_selected.json"

    if final_file.exists():
        print(f"[Step 3] final_selected.json 已存在，直接加载（跳过 LLM 过滤）。")
        with open(final_file, "r", encoding="utf-8") as f:
            return json.load(f)

    passed, stats = run_llm_filter(
        mapping,
        api_base=api_base, api_key=api_key, model=model,
        max_workers=max_workers, timeout=timeout, verbose=True,
    )

    ds_count: Dict[str, int] = {}
    for item in passed:
        ds = item.get("dataset_source", "unknown")
        ds_count[ds] = ds_count.get(ds, 0) + 1
    print(f"   IUA 过滤后各数据集分布：")
    for ds, cnt in sorted(ds_count.items()):
        print(f"     {ds}: {cnt} 张")

    with open(final_file, "w", encoding="utf-8") as f:
        json.dump(passed, f, indent=2, ensure_ascii=False)

    print(f"[Step 3] 最终结果保存至: {final_file}")
    return passed


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: 复制精选图像 + 可选分层下采样
# ─────────────────────────────────────────────────────────────────────────────

def _stratified_sample(mapping: List[Dict], target: int) -> List[Dict]:
    """按数据集分层采样，组内按 Q-Score 降序优先取高质量图像"""
    if len(mapping) <= target:
        return mapping

    groups: Dict[str, List[Dict]] = {}
    for item in mapping:
        ds = item.get("dataset_source", "unknown")
        groups.setdefault(ds, []).append(item)

    def _score(item: Dict) -> float:
        s = item.get("scores", {})
        return float(s.get("subj_score", 0)) + float(s.get("obj_score", 0))

    for ds in groups:
        groups[ds].sort(key=_score, reverse=True)

    total = len(mapping)
    sorted_groups = sorted(groups.keys(), key=lambda k: -len(groups[k]))
    quota: Dict[str, int] = {}
    remainder = target

    for ds in sorted_groups:
        q = max(1, math.floor(len(groups[ds]) / total * target))
        q = min(q, len(groups[ds]))
        quota[ds]  = q
        remainder -= q

    for ds in sorted_groups:
        if remainder <= 0:
            break
        add = min(len(groups[ds]) - quota[ds], remainder)
        quota[ds] += add
        remainder -= add

    sampled: List[Dict] = []
    for ds, q in quota.items():
        sampled.extend(groups[ds][:q])
    return sampled


def run_step4(final: List[Dict], output_root: Path,
              sample: bool = False, sample_size: int = 125,
              force: bool = False) -> Dict[str, Optional[Path]]:
    selected_dir     = output_root / "selected_images"
    sel_mapping_file = output_root / "selected_mapping.json"

    # ── 全量复制 ──────────────────────────────────────────────────────────────
    if not force and sel_mapping_file.exists():
        print(f"[Step 4] selected_mapping.json 已存在，跳过全量复制。")
        with open(sel_mapping_file, "r", encoding="utf-8") as f:
            final = json.load(f)
    else:
        selected_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Step 4] 正在复制 {len(final)} 张精选图像 → {selected_dir}")

        copied, skipped, failed = 0, 0, 0
        updated_mapping: List[Dict] = []

        for item in final:
            src = Path(item.get("new_absolute_path") or item.get("image_path", ""))
            if not src.exists():
                failed += 1
                continue
            dst = selected_dir / src.name
            if dst.exists() and not force:
                skipped += 1
            else:
                try:
                    shutil.copy2(src, dst)
                    copied += 1
                except Exception as e:
                    print(f"   ❌ 复制失败 {src.name}: {e}")
                    failed += 1
                    continue
            new_item = dict(item)
            new_item["selected_path"] = str(dst)
            updated_mapping.append(new_item)

        with open(sel_mapping_file, "w", encoding="utf-8") as f:
            json.dump(updated_mapping, f, indent=2, ensure_ascii=False)

        print(f"   复制完成：成功 {copied}，已存在跳过 {skipped}，失败 {failed}")
        print(f"   selected_mapping.json → {sel_mapping_file}")
        final = updated_mapping

    ds_count: Dict[str, int] = {}
    for item in final:
        ds = item.get("dataset_source", "unknown")
        ds_count[ds] = ds_count.get(ds, 0) + 1
    print(f"   精选后各数据集分布：")
    for ds, cnt in sorted(ds_count.items()):
        print(f"     {ds}: {cnt} 张")

    # ── 可选：分层下采样 ───────────────────────────────────────────────────────
    sample_dir: Optional[Path] = None
    smp_mapping_file = output_root / "sample_mapping.json"

    if sample:
        if not force and smp_mapping_file.exists():
            print(f"[Step 4] sample_mapping.json 已存在，跳过下采样。")
            sample_dir = output_root / "sample_images"
        else:
            sampled     = _stratified_sample(final, sample_size)
            actual_size = len(sampled)
            print(f"[Step 4] 分层下采样：{len(final)} → {actual_size} 张（目标 {sample_size}）")

            smp_ds: Dict[str, int] = {}
            for item in sampled:
                ds = item.get("dataset_source", "unknown")
                smp_ds[ds] = smp_ds.get(ds, 0) + 1
            print(f"   采样后各数据集分布：")
            for ds, cnt in sorted(smp_ds.items()):
                print(f"     {ds}: {cnt} 张")

            sample_dir = output_root / "sample_images"
            sample_dir.mkdir(parents=True, exist_ok=True)

            copied_s, failed_s = 0, 0
            for item in sampled:
                src_path = Path(item.get("selected_path")
                                or item.get("new_absolute_path")
                                or item.get("image_path", ""))
                if not src_path.exists():
                    failed_s += 1
                    continue
                dst_path = sample_dir / src_path.name
                try:
                    shutil.copy2(src_path, dst_path)
                    item["sample_path"] = str(dst_path)
                    copied_s += 1
                except Exception as e:
                    print(f"   ❌ 采样复制失败 {src_path.name}: {e}")
                    failed_s += 1

            with open(smp_mapping_file, "w", encoding="utf-8") as f:
                json.dump(sampled, f, indent=2, ensure_ascii=False)

            print(f"   采样复制：成功 {copied_s}，失败 {failed_s}")
            print(f"   sample_mapping.json → {smp_mapping_file}")

    return {"selected_dir": selected_dir, "sample_dir": sample_dir}


# ─────────────────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="图像源数据四阶段筛选 Pipeline")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data_json_dir", type=str, default=DEFAULT_DATA_JSON_DIR)
    parser.add_argument("--output_dir",    type=str, default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--start-step",   type=int, choices=[1, 2, 3, 4], default=1)
    parser.add_argument("--skip-llm",     action="store_true")
    parser.add_argument("--phash-threshold", type=int, default=8)
    parser.add_argument("--max_workers",  type=int, default=50)
    parser.add_argument("--sample",       action="store_true")
    parser.add_argument("--sample-size",  type=int, default=125)
    parser.add_argument("--force",        action="store_true")
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.force:
        for fname in ["source_mapping.json", "source_mapping_deduped.json",
                      "final_selected.json", "selected_mapping.json", "sample_mapping.json"]:
            p = output_root / fname
            if p.exists():
                p.unlink()
                print(f"   🗑️  已删除旧文件: {p}")

    api_cfg  = _load_api_config(args.config)
    api_base = api_cfg.get("base_url", "http://35.220.164.252:3888") + "/v1"
    api_key  = api_cfg.get("api_key",  "sk-e9ZhjMt6at9axUWTloLJSmizxKLb6JKFtiahk4KULHeUdtso")
    vl_model = api_cfg.get("vl_model_name", "gpt-5.2")

    print("=" * 60)
    print("🔬 SCI-QEdit 图像源数据筛选 Pipeline")
    print(f"   输出目录: {output_root}")
    print(f"   起始步骤: Step {args.start_step}")
    print(f"   LLM 模型: {vl_model}")
    if args.sample:
        print(f"   下采样:   启用（目标 {args.sample_size} 张）")
    print("=" * 60)

    # ── Step 1 ──
    if args.start_step <= 1:
        mapping = run_step1(args.data_json_dir, output_root)
    else:
        f = output_root / "source_mapping.json"
        if not f.exists():
            sys.exit(f"❌ 找不到 {f}，无法跳过 Step 1。")
        with open(f, "r", encoding="utf-8") as fp:
            mapping = json.load(fp)
        print(f"[Step 1] 已跳过，加载 {len(mapping)} 条记录。")

    # ── Step 2 ──
    if args.start_step <= 2:
        mapping = run_step2(mapping, output_root, phash_threshold=args.phash_threshold)
    else:
        f = output_root / "source_mapping_deduped.json"
        if not f.exists():
            sys.exit(f"❌ 找不到 {f}，无法跳过 Step 2。")
        with open(f, "r", encoding="utf-8") as fp:
            mapping = json.load(fp)
        print(f"[Step 2] 已跳过，加载 {len(mapping)} 条记录。")

    # ── Step 3 ──
    if args.start_step <= 3:
        if not args.skip_llm:
            final = run_step3(
                mapping, output_root,
                api_base=api_base, api_key=api_key, model=vl_model,
                max_workers=args.max_workers, timeout=30,
            )
        else:
            final = mapping
            print(f"[Step 3] 已跳过 LLM 过滤，使用去重后的 {len(final)} 条记录。")
            f = output_root / "final_selected.json"
            if not f.exists():
                with open(f, "w", encoding="utf-8") as fp:
                    json.dump(final, fp, indent=2, ensure_ascii=False)
    else:
        f = output_root / "final_selected.json"
        if not f.exists():
            sys.exit(f"❌ 找不到 {f}，无法跳过 Step 3。")
        with open(f, "r", encoding="utf-8") as fp:
            final = json.load(fp)
        print(f"[Step 3] 已跳过，加载 {len(final)} 条精选记录。")

    # ── Step 4 ──
    step4_result = run_step4(
        final, output_root,
        sample=args.sample, sample_size=args.sample_size, force=args.force,
    )

    # ── 类别分布分析（对精选结果做分类标注）──────────────────────────────────
    category_file = output_root / "category_distribution.json"
    if not args.skip_llm and not category_file.exists():
        print("\n[Category] 对精选图像进行大类分类...")
        annotated, cat_stats = run_category_filter(
            final,
            api_base=api_base, api_key=api_key, model=vl_model,
            max_workers=args.max_workers, timeout=30, verbose=True,
        )
        # 更新 final_selected.json 中的类别字段
        with open(output_root / "final_selected.json", "w", encoding="utf-8") as f:
            json.dump(annotated, f, indent=2, ensure_ascii=False)
        with open(category_file, "w", encoding="utf-8") as f:
            json.dump(cat_stats, f, indent=2, ensure_ascii=False)
        print(f"   category_distribution.json → {category_file}")
    elif category_file.exists():
        print(f"[Category] category_distribution.json 已存在，跳过。")

    summary = {
        "timestamp":       datetime.now().isoformat(),
        "output_dir":      str(output_root),
        "final_count":     len(final),
        "data_json_dir":   args.data_json_dir,
        "phash_threshold": args.phash_threshold,
        "llm_model":       vl_model,
        "llm_skipped":     args.skip_llm,
        "sample_enabled":  args.sample,
        "sample_size":     args.sample_size if args.sample else None,
    }
    with open(output_root / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"✅ Pipeline 完成！精选图像数量: {len(final)}")
    print(f"   final_selected.json  → {output_root / 'final_selected.json'}")
    print(f"   selected_images/     → {step4_result['selected_dir']}")
    if step4_result["sample_dir"]:
        print(f"   sample_images/       → {step4_result['sample_dir']}")
        print(f"   sample_mapping.json  → {output_root / 'sample_mapping.json'}")
    print("=" * 60)
    print("\n下一步：将精选图像传入退化流程")
    if step4_result["sample_dir"]:
        print(f"  小样本: python src/main_degrade.py --source {output_root / 'sample_mapping.json'}")
    print(f"  全量:   python src/main_degrade.py --source {output_root / 'selected_mapping.json'}")


if __name__ == "__main__":
    main()

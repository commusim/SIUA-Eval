#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs.default_config import load_config_from_file


def print_banner():
    print("\n" + "="*70)
    print("           数据集构造流程 - 填充eval_gt")
    print("="*70 + "\n")


def run_step_1_1(args):
    """Step 1.1: 生成SA2VA prompts"""
    print("="*70)
    print("  Step 1.1: 生成SA2VA Prompts（VLM对比原图和退化图）")
    print("="*70 + "\n")

    from dataset_builder.step1_generate_sa2va_prompts import SA2VAPromptGenerator
    from configs.default_config import CONFIG

    output_root = CONFIG["paths"].get("degraded_root") or CONFIG["paths"]["output_root"]
    generator = SA2VAPromptGenerator()
    generator.run(output_root, force=args.force)


def run_step_1_2(args):
    """Step 1.2: SA2VA检测bbox并填充"""
    print("\n" + "="*70)
    print("  Step 1.2: SA2VA检测Bbox（批量推理 + 可视化）")
    print("="*70 + "\n")

    from dataset_builder.step2_fill_bbox import fill_bbox_to_eval_gt

    sa2va_model_path = getattr(args, 'sa2va_model',
        "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--ByteDance--Sa2VA-InternVL3-8B")
    batch_size = getattr(args, 'batch_size', 8)

    fill_bbox_to_eval_gt(
        sa2va_model_path=sa2va_model_path,
        force=args.force,
        batch_size=batch_size
    )


def run_step_2(args):
    """Step 2: 生成VQA问题并填充"""
    print("\n" + "="*70)
    print("  Step 2: 生成VQA问题（批量推理）")
    print("="*70 + "\n")
    from dataset_builder.step3_fill_vqa import fill_vqa_to_eval_gt
    fill_vqa_to_eval_gt(force=args.force)


def run_step_3(args):
    """Step 3: 计算Q-Score并填充"""
    print("\n" + "="*70)
    print("  Step 3: 计算Q-Score（批量推理）")
    print("="*70 + "\n")

    from dataset_builder.step4_fill_qscore import fill_qscore_to_eval_gt

    batch_size = getattr(args, 'qscore_batch_size', 8)
    device = getattr(args, 'device', 'cuda')

    fill_qscore_to_eval_gt(
        force=args.force,
        batch_size=batch_size,
        device=device
    )


def main():
    parser = argparse.ArgumentParser(
        description="数据集构造流程 - 填充eval_gt所需数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
流程说明:
  Step 1.1: 生成SA2VA Prompts  → 使用VLM对比原图和退化图，生成referring expression
  Step 1.2: SA2VA检测Bbox      → 使用SA2VA模型检测，保存可视化，填充bbox到eval_gt
  Step 2:   生成VQA问题        → 使用VLM生成Logic-Break MCQ，填充vqa_questions到eval_gt
  Step 3:   计算Q-Score        → 使用models/QScorer计算退化图和原图的质量分数

输出格式:
  eval_gt.task_3_evaluate.score = [退化图obj, 退化图sub]
  eval_gt.task_3_evaluate.original_score = [原图obj, 原图sub]

示例:
  # 运行完整流程
  python main_build.py --config configs/api_config.json --all

  # 运行单个步骤
  python main_build.py --config configs/api_config.json --step 1.1  # SA2VA prompts
  python main_build.py --config configs/api_config.json --step 1.2  # SA2VA bbox
  python main_build.py --config configs/api_config.json --step 2    # VQA（标准版）
  python main_build.py --config configs/api_config.json --step 3    # Q-Score

  # 指定batch size和device
  python main_build.py --config configs/api_config.json --all \\
      --batch_size 8 \\
      --qscore_batch_size 8 \\
      --device cuda

注意:
  - Step 3使用config中的scorer_model路径
  - Step 3保存退化图和原图的分数（不是差异值）
  - score用于评估修复起点，original_score用于修复目标参考
        """
    )

    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument("--all", action="store_true", help="运行所有步骤")
    parser.add_argument("--step", type=str, choices=["1.1", "1.2", "2", "3"], help="运行指定步骤")
    parser.add_argument("--force", action="store_true", help="强制重新处理（忽略已有数据）")

    # 模型配置
    parser.add_argument("--sa2va_model", type=str,
                        default="/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--ByteDance--Sa2VA-InternVL3-8B",
                        help="SA2VA模型路径")
    parser.add_argument("--device", type=str, default="cuda",
                        help="设备 (cuda/cpu)")

    # Batch size配置
    parser.add_argument("--batch_size", type=int, default=8,
                        help="SA2VA批处理大小")
    parser.add_argument("--qscore_batch_size", type=int, default=8,
                        help="Q-Score批处理大小")

    args = parser.parse_args()

    if not args.all and args.step is None:
        parser.error("必须指定 --all 或 --step <n>")

    print_banner()

    # 加载配置
    try:
        config = load_config_from_file(args.config)
        print(f"✅ 配置加载成功: {args.config}\n")
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        sys.exit(1)

    # 验证degrade输出
    degraded_root = config["paths"].get("degraded_root") or config["paths"]["output_root"]
    if not os.path.exists(degraded_root):
        print(f"❌ 退化数据目录不存在: {degraded_root}")
        print("   请先运行degrade流程")
        sys.exit(1)

    # 执行步骤
    steps = {
        "1.1": ("SA2VA Prompts", run_step_1_1),
        "1.2": ("SA2VA Bbox", run_step_1_2),
        "2": ("VQA问题", run_step_2),
        "3": ("Q-Score", run_step_3)
    }

    if args.all:
        print("📋 运行完整流程（Step 1.1 -> 1.2 -> 2 -> 3）\n")
        for step_num in ["1.1", "1.2", "2", "3"]:
            try:
                name, func = steps[step_num]
                func(args)
                print(f"✅ Step {step_num} ({name}) 完成\n")
            except Exception as e:
                print(f"❌ Step {step_num} ({name}) 失败: {e}\n")
                import traceback
                traceback.print_exc()
                sys.exit(1)
    else:
        name, func = steps[args.step]
        try:
            func(args)
            print(f"\n✅ Step {args.step} ({name}) 完成")
        except Exception as e:
            print(f"\n❌ Step {args.step} ({name}) 失败: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    print("\n" + "="*70)
    print("  🎉 数据集构造完成！")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

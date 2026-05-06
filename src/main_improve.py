#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main Entry for Improved Restoration Pipeline (Refactored)
重构的三步骤无参考修复流程主入口

# 标准流程（pred）：先用 agent_0 预测错误，再生成指令
python main_improve.py --agent 0 --config configs/benchmark_annotated.json
python main_improve.py --agent 1 --config configs/benchmark_annotated.json
python main_improve.py --agent 2 --config configs/benchmark_annotated.json

# GT 流程：跳过 agent_0，直接用 GT 错误描述生成指令（upper bound 实验）
python main_improve.py --agent 1 --config configs/benchmark_annotated.json --instruct-source gt
python main_improve.py --agent 2 --config configs/benchmark_annotated.json --instruct-source gt

# 通过 --set 覆盖配置字段，无需修改 JSON，适合批量实验
python main_improve.py --agent 0 --config configs/benchmark_annotated.json \\
    --set model_config.vl_model_name=gpt-5.2 \\
    --set paths.improve_root=/path/to/outputs/exp_gpt5

# 评估时 agent_3 内部已经同时扫描 gt 和 pred 两个分支
python main_improve.py --agent 3 --config configs/benchmark_annotated.json \
    --eval-tasks task1,task2,task3 --text-metric llm

设计逻辑：
- pred 分支 = 完整自动化流程（agent_0 → agent_1 → agent_2），衡量模型真实能力
- gt 分支 = 上界实验（跳过 agent_0，用人工标注的错误描述驱动），衡量编辑模型的天花板
- agent_3 的 E 任务会同时评估两个分支，可以直接对比差距
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import load_config_from_file
from improve.agent_0_diagnose import run_agent_0
from improve.agent_1_instruct import run_agent_1
from improve.agent_2_edit import run_agent_2
from improve.agent_3_evaluate import run_agent_3


def print_banner():
    print("\n" + "="*70)
    print("           SCI-QEdit 无参考修复评估流程")
    print("="*70 + "\n")


def apply_overrides(config: dict, overrides: list):
    """
    将 --set key.subkey=value 形式的覆盖应用到 config。
    支持任意层级嵌套，例如：
      model_config.vl_model_name=gpt-5.2
      paths.improve_root=/data/outputs/exp1
      inference.api_max_workers=30
    """
    for item in overrides:
        if "=" not in item:
            print(f"⚠️  忽略无效的 --set 参数（缺少 '='）: {item}")
            continue
        key_path, value = item.split("=", 1)
        keys = key_path.strip().split(".")
        node = config
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
        # 尝试保留原始类型（int/float/bool），否则保持字符串
        orig = node.get(keys[-1])
        if isinstance(orig, bool):
            node[keys[-1]] = value.lower() in ("true", "1", "yes")
        elif isinstance(orig, int):
            try:
                node[keys[-1]] = int(value)
            except ValueError:
                node[keys[-1]] = value
        elif isinstance(orig, float):
            try:
                node[keys[-1]] = float(value)
            except ValueError:
                node[keys[-1]] = value
        else:
            node[keys[-1]] = value
        print(f"   ⚙️  覆盖: {key_path} = {node[keys[-1]]}")
    return config


def main():
    parser = argparse.ArgumentParser(
        description="SCI-QEdit Refactored Restoration Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--agent", type=int, choices=[0, 1, 2, 3],
                       help="指定Agent: 0=Diagnose, 1=Instruct, 2=Edit, 3=Evaluate")
    parser.add_argument("--all", action="store_true", help="运行所有Agent")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument("--set", type=str, action="append", metavar="KEY=VALUE", default=[],
                       help="覆盖配置字段，支持嵌套（如 model_config.vl_model_name=gpt-5.2）")
    parser.add_argument("--force", action="store_true",
                       help="强制重跑所有步骤，忽略已完成的样本")

    # Agent 3专用参数
    parser.add_argument("--eval-tasks", type=str, default="task3",
                       help="Agent 3评估任务（逗号分隔）: task1,task2,task3")
    parser.add_argument("--task3-metrics", type=str, default="clip,vqa,qscore",
                       help="Task3指标: clip,vqa,qscore")
    parser.add_argument("--text-metric", type=str, default="llm",
                       choices=["clip", "overlap", "llm"],
                       help="P/I 文本相似度方法: llm（默认）| clip | overlap")
    parser.add_argument("--instruct-source", type=str, default="pred",
                       choices=["gt", "pred"],
                       help="Agent 1/2 指令来源: pred（默认，使用Agent0预测）| gt（使用GT错误描述）")
    parser.add_argument("--advanced-only", action="store_true",
                       help="仅处理/评估 advanced_* 数据（这些数据有 GT 标注）")

    args = parser.parse_args()

    if not args.all and args.agent is None:
        parser.error("必须指定 --agent <id> 或 --all")

    print_banner()

    # 加载配置
    try:
        config = load_config_from_file(args.config)
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        sys.exit(1)

    # 应用命令行覆盖
    if args.set:
        config = apply_overrides(config, args.set)

    # improve_root 可能被覆盖，重新确保目录存在
    improve_root = config["paths"].get("improve_root")
    os.makedirs(improve_root, exist_ok=True)

    print(f"✅ 配置: {args.config}")
    print(f"   VL Model:    {config.get('model_config', {}).get('vl_model_name', 'N/A')}")
    print(f"   Edit Model:  {config.get('model_config', {}).get('edit_model_name', 'N/A')}")
    print(f"   Improve Root:{improve_root}\n")

    # 解析Agent 3参数
    eval_tasks    = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
    task3_metrics = [m.strip() for m in args.task3_metrics.split(",") if m.strip()] if args.task3_metrics else []

    # 执行
    agents = {
        0: ("Agent 0: Diagnose", lambda: run_agent_0(force=args.force)),
        1: ("Agent 1: Instruct", lambda: run_agent_1(source=args.instruct_source, force=args.force,
                                                      advanced_only=args.advanced_only)),
        2: ("Agent 2: Edit",     lambda: run_agent_2(instruction_source=args.instruct_source, force=args.force,
                                                      advanced_only=args.advanced_only)),
        3: ("Agent 3: Evaluate", lambda: run_agent_3(
            tasks=eval_tasks,
            task1_metrics=None,
            task2_metrics=None,
            task3_metrics=task3_metrics,
            text_metric=args.text_metric,
            force=args.force,
            advanced_only=args.advanced_only,
        ))
    }

    def run_single_agent(agent_id):
        name, func = agents[agent_id]
        print(f"{'='*70}")
        print(f"  🚀 {name}")
        print(f"{'='*70}\n")
        try:
            func()
            print(f"\n✅ {name} 完成\n")
        except Exception as e:
            print(f"\n❌ {name} 失败: {e}\n")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    if args.all:
        for i in range(4):
            run_single_agent(i)
        print("="*70)
        print("  🎉 完整流程完成!")
        print("="*70 + "\n")
    else:
        run_single_agent(args.agent)


if __name__ == "__main__":
    main()

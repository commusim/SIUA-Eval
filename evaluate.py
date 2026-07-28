#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SIUA Benchmark Evaluation Pipeline
====================================
Run MLLM evaluation on the SIUA benchmark across four tasks:

  Agent 0 — Diagnose : detect visual-logical errors in degraded figures
  Agent 1 — Instruct : generate repair instructions from the diagnosis
  Agent 2 — Edit     : restore the image using an editing model
  Agent 3 — Evaluate : compute multi-metric benchmark scores

Quick start (pred branch — full automated pipeline):
  python evaluate.py --agent 0 --config configs/eval_config_example.json
  python evaluate.py --agent 1 --config configs/eval_config_example.json
  python evaluate.py --agent 2 --config configs/eval_config_example.json
  python evaluate.py --agent 3 --config configs/eval_config_example.json

  # Or run all agents sequentially:
  python evaluate.py --all --config configs/eval_config_example.json

Oracle / upper-bound (gt branch — skip Agent 0, use GT annotations):
  python evaluate.py --agent 1 --instruct-source gt --config configs/eval_config_example.json
  python evaluate.py --agent 2 --instruct-source gt --config configs/eval_config_example.json

Override config values at runtime (no need to edit the JSON file):
  python evaluate.py --agent 0 --config configs/eval_config_example.json \\
      --set model_config.vl_model_name=gpt-4o \\
      --set paths.improve_root=/data/outputs/exp_gpt4o

Design:
  pred branch  = full automated pipeline (Agent 0 → 1 → 2), measures real capability
  gt   branch  = oracle upper-bound (uses GT error descriptions), measures editing ceiling
  Agent 3 evaluates both branches simultaneously for direct comparison
"""

import os
import sys
import argparse

from configs.default_config import load_config_from_file
from agents.agent_0_diagnose import run_agent_0
from agents.agent_1_instruct import run_agent_1
from agents.agent_2_edit import run_agent_2
from agents.agent_3_evaluate import run_agent_3


# ────────────────────────────────────────────────────────────────────────────
def print_banner():
    print("\n" + "=" * 70)
    print("          SIUA — Scientific Image Understanding & Assessment")
    print("                       Evaluation Pipeline")
    print("=" * 70 + "\n")


def apply_overrides(config: dict, overrides: list) -> dict:
    """Apply --set key.subkey=value overrides to config (arbitrary nesting)."""
    for item in overrides:
        if "=" not in item:
            print(f"  [warn] Skipping invalid --set argument (no '='): {item}")
            continue
        key_path, value = item.split("=", 1)
        keys = key_path.strip().split(".")
        node = config
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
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
        print(f"  [override] {key_path} = {node[keys[-1]]}")
    return config


# ────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="SIUA Benchmark Evaluation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--agent", type=int, choices=[0, 1, 2, 3],
        help="Agent to run: 0=Diagnose  1=Instruct  2=Edit  3=Evaluate",
    )
    parser.add_argument("--all",    action="store_true", help="Run all agents (0→1→2→3)")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config file")
    parser.add_argument(
        "--set", type=str, action="append", metavar="KEY=VALUE", default=[],
        help="Override a config field at runtime, e.g. model_config.vl_model_name=gpt-4o",
    )
    parser.add_argument("--force", action="store_true", help="Reprocess all samples (ignore cache)")

    # Agent 1 / 2 options
    parser.add_argument(
        "--instruct-source", type=str, default="pred", choices=["pred", "gt"],
        help="Instruction source for Agent 1/2: pred (default) | gt (oracle)",
    )
    parser.add_argument(
        "--advanced-only", action="store_true",
        help="Only process/evaluate samples under advanced_* subdirectories",
    )

    # Agent 3 options
    parser.add_argument(
        "--eval-tasks", type=str, default="task3",
        help="Comma-separated evaluation tasks for Agent 3: task1,task2,task3",
    )
    parser.add_argument(
        "--task3-metrics", type=str, default="clip,vqa,qscore",
        help="Task-3 metrics: clip,vqa,qscore",
    )
    parser.add_argument(
        "--text-metric", type=str, default="llm", choices=["clip", "overlap", "llm"],
        help="Text similarity method for P/I matching: llm (default) | clip | overlap",
    )

    args = parser.parse_args()

    if not args.all and args.agent is None:
        parser.error("Specify --agent <id> or --all")

    print_banner()

    # ── Load config ──
    try:
        config = load_config_from_file(args.config)
    except Exception as e:
        print(f"[error] Failed to load config: {e}")
        sys.exit(1)

    if args.set:
        config = apply_overrides(config, args.set)

    improve_root = config["paths"].get("improve_root")
    os.makedirs(improve_root, exist_ok=True)

    print(f"  Config      : {args.config}")
    print(f"  VL Model    : {config.get('model_config', {}).get('vl_model_name', 'N/A')}")
    print(f"  Edit Model  : {config.get('model_config', {}).get('edit_model_name', 'N/A')}")
    print(f"  Output Root : {improve_root}\n")

    eval_tasks    = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
    task3_metrics = [m.strip() for m in args.task3_metrics.split(",") if m.strip()]

    # ── Agent dispatch ──
    agents = {
        0: ("Agent 0 — Diagnose",
            lambda: run_agent_0(force=args.force)),
        1: ("Agent 1 — Instruct",
            lambda: run_agent_1(source=args.instruct_source,
                                force=args.force,
                                advanced_only=args.advanced_only)),
        2: ("Agent 2 — Edit",
            lambda: run_agent_2(instruction_source=args.instruct_source,
                                force=args.force,
                                advanced_only=args.advanced_only)),
        3: ("Agent 3 — Evaluate",
            lambda: run_agent_3(tasks=eval_tasks,
                                task1_metrics=None,
                                task2_metrics=None,
                                task3_metrics=task3_metrics,
                                text_metric=args.text_metric,
                                force=args.force,
                                advanced_only=args.advanced_only)),
    }

    def run_single(agent_id: int):
        name, func = agents[agent_id]
        print(f"\n{'='*70}\n  >> {name}\n{'='*70}\n")
        try:
            func()
            print(f"\n  [done] {name}\n")
        except Exception as e:
            import traceback
            print(f"\n  [error] {name} failed: {e}\n")
            traceback.print_exc()
            sys.exit(1)

    if args.all:
        for i in range(4):
            run_single(i)
        print("=" * 70)
        print("  Evaluation complete.")
        print("=" * 70 + "\n")
    else:
        run_single(args.agent)


if __name__ == "__main__":
    main()

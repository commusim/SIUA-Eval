#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用 SCI-QEdit Agent 2 任务执行器

功能：
1. 从 SCI-QEdit 的 improve_root 读取 Agent 1 生成的指令
2. 读取对应的退化图像
3. 使用任意符合接口的图像编辑 Runner 执行编辑
4. 保存结果到 improve_root/{vl_model}/{edit_model}/

支持的 Runner 接口：
    任何实现以下方法的类都可以作为 Runner：
    - run(prompt: str, input_images: str, seed: int, steps: int, **kwargs) -> List[Image.Image]

使用示例：
    # OmniGen2
    python run_sci_edit_task.py --runner omnigen2 --model-path /path/to/model ...

    # 其他模型
    python run_sci_edit_task.py --runner your_model --model-path /path/to/model ...
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm


# ==================== Runner 工厂 ====================
class RunnerFactory:
    """
    Runner 工厂类

    用于注册和创建不同的图像编辑模型 Runner
    """

    _runners = {}

    @classmethod
    def register(cls, name: str, runner_class: type, init_func: callable = None):
        """
        注册一个 Runner

        Args:
            name: Runner 名称（如 "omnigen2"）
            runner_class: Runner 类
            init_func: 可选的初始化函数，接收 args 参数，返回 runner 实例
                      如果不提供，将直接使用 runner_class(model_path=args.model_path)
        """
        cls._runners[name] = {
            "class": runner_class,
            "init_func": init_func
        }
        print(f"✅ 已注册 Runner: {name}")

    @classmethod
    def create(cls, name: str, args: argparse.Namespace) -> Any:
        """
        创建 Runner 实例

        Args:
            name: Runner 名称
            args: 命令行参数

        Returns:
            Runner 实例
        """
        if name not in cls._runners:
            raise ValueError(
                f"❌ 未找到 Runner: {name}\n"
                f"可用的 Runner: {list(cls._runners.keys())}"
            )

        runner_info = cls._runners[name]

        # 使用自定义初始化函数（如果提供）
        if runner_info["init_func"]:
            return runner_info["init_func"](args)

        # 默认初始化方式
        runner_class = runner_info["class"]
        return runner_class(model_path=args.model_path)

    @classmethod
    def list_runners(cls) -> List[str]:
        """返回所有已注册的 Runner 名称"""
        return list(cls._runners.keys())


# ==================== 注册内置 Runners ====================
def register_builtin_runners():
    """注册内置的 Runners"""

    # OmniGen2
    try:
        from omni2_runner import OmniGen2Runner
    
        def init_omnigen2(args):
            return OmniGen2Runner(model_path=args.model_path)

        RunnerFactory.register("omnigen2", OmniGen2Runner, init_omnigen2)
    except ImportError:
        print("⚠️ 未找到 omni_runner.py，跳过 OmniGen2 注册")

    try:
        from unipic3_runner import UniPic3Runner
    
        def init_unipic3(args):
            return UniPic3Runner(model_path=args.model_path)

        RunnerFactory.register("unipic3", UniPic3Runner, init_unipic3)
    except ImportError:
        print("⚠️ 未找到 unipic3_runner.py，跳过 UniPic3 注册")

    try:
        from flux2_runner import Flux2Runner

        def init_flux2(args):
            return Flux2Runner(model_path=args.model_path)

        RunnerFactory.register("flux2", Flux2Runner, init_flux2)
    except ImportError as e:
        print(f"⚠️ 未找到 flux2_runner.py 或依赖缺失: {e}")

    try:
        from step1x_runner import Step1XRunner

        def init_step1x(args):
            return Step1XRunner(model_path=args.model_path)

        RunnerFactory.register("step1x", Step1XRunner, init_step1x)
    except ImportError as e:
        print(f"⚠️ 未找到 step1x_runner.py 或依赖缺失: {e}")

    try:
        from qwen_edit_runner import QwenImageEditRunner
        trained_weight = "/mnt/shared-storage-user/liwenzhe/SCI-QEdit/src/train/outputs/qwen_edit_lora_v1/epoch-2.safetensors"

        def init_qwen_edit(args):

            trained_weights = getattr(args, 'trained_weights', trained_weight)
            
            return QwenImageEditRunner(
                model_path=args.model_path,
                trained_weights=trained_weights,
                device="cuda"
            )
        RunnerFactory.register("qwen_edit", QwenImageEditRunner, init_func=init_qwen_edit)
    except ImportError as e:
        print(f"⚠️ 未找到 qwen_edit_runner.py 或依赖缺失: {e}")


    # 可以在这里添加其他内置 Runner
    # 例如：
    # try:
    #     from other_model_batch import OtherModelRunner
    #     RunnerFactory.register("other_model", OtherModelRunner)
    # except ImportError:
    #     pass


# 在模块加载时自动注册
register_builtin_runners()


# ==================== 任务处理器 ====================
class SCIEditTaskProcessor:
    """
    SCI-QEdit 任务处理器（通用版）

    可使用任何符合接口的图像编辑 Runner
    """

    def __init__(
        self,
        runner: Any,
        degraded_root: str,
        improve_root: str,
        vl_model_name: str,
        edit_model_name: str,
        instruction_source: str = "pred",   # "gt" 或 "pred"
        skip_existing: bool = True,
        advanced_only: bool = False,         # 仅处理 advanced_* 分组
    ):
        """
        Args:
            runner: 图像编辑 Runner（需要实现 run(prompt, input_images, seed, steps) 方法）
            degraded_root: 退化数据集根目录
            improve_root: 改进数据集根目录
            vl_model_name: VL模型名称（用于读取指令，gt/pred 指令均保存在 vl_model 下）
            edit_model_name: 编辑模型名称（用于保存结果）
            instruction_source: "gt"   → 读取 instruct_from_gt.json
                                "pred" → 读取 instruct_from_pred.json
            skip_existing: 是否跳过已存在的结果
            advanced_only: 仅处理 advanced_* 分组的样本（这些样本有 GT 标注）
        """
        assert instruction_source in ("gt", "pred"), \
            "--instruction-source 必须是 gt 或 pred"

        self.runner             = runner
        self.degraded_root      = Path(degraded_root)
        self.improve_root       = Path(improve_root)
        self.vl_model_name      = vl_model_name
        self.edit_model_name    = edit_model_name
        self.instruction_source = instruction_source
        self.skip_existing      = skip_existing
        self.advanced_only      = advanced_only

        # 验证 runner 接口
        if not hasattr(runner, 'run'):
            raise ValueError(
                "❌ Runner 必须实现 run() 方法\n"
                "接口: run(prompt: str, input_images: str, seed: int, steps: int, **kwargs) -> List[Image.Image]"
            )

        # 指令读取：
        #   pred → 扫描 improve_root/{vl_model}/**/instruct_from_pred.json
        #   gt   → 直接从 metadata.eval_gt.task_2_instruct.expected_instruction 读取
        if instruction_source == "gt":
            self.input_base    = None   # gt 不需要扫描 instruct 文件
            self.instruct_file = None
        else:
            self.input_base    = self.improve_root / vl_model_name
            self.instruct_file = "instruct_from_pred.json"

        # 输出路径：
        #   pred → improve_root/{vl_model}/{edit_model}/
        #   gt   → improve_root/gt/{edit_model}/   （与 vl_model 无关）
        if instruction_source == "gt":
            self.output_base = self.improve_root / "gt" / edit_model_name
        else:
            self.output_base = self.improve_root / vl_model_name / edit_model_name
        self.output_base.mkdir(parents=True, exist_ok=True)

        adv_tag = "  [ADVANCED-ONLY]" if advanced_only else ""
        print(f"[SCIEditTaskProcessor] 初始化{adv_tag}")
        print(f"   退化数据      : {self.degraded_root}")
        if instruction_source == "gt":
            print(f"   指令来源      : metadata.eval_gt.task_2_instruct（直接读取）")
        else:
            print(f"   指令来源      : {self.input_base} (VL={vl_model_name})")
            print(f"   指令文件      : {self.instruct_file}")
        print(f"   输出目录      : {self.output_base} (Edit={edit_model_name})")
        print(f"   跳过已有      : {skip_existing}")

    def _build_deg_img_map(self) -> Dict[str, tuple]:
        """从 metadata.json 构建 sample_id → (group, img_id, deg_img_path) 索引。
        兼容一层（img_id/metadata.json）和两层（group/img_id/metadata.json）结构。
        advanced_only=True 时只索引 advanced_* 分组。
        """
        deg_map = {}
        for meta_path in sorted(self.degraded_root.glob("**/metadata.json")):
            img_id = meta_path.parent.name
            group  = meta_path.parent.parent.name if meta_path.parent.parent != self.degraded_root else ""
            if self.advanced_only and not group.startswith("advanced"):
                continue
            try:
                for item in json.load(open(meta_path)):
                    if item.get("status") == "success":
                        deg_map[item["id"]] = (group, img_id, item.get("degraded_image", ""))
            except Exception:
                pass
        return deg_map

    def load_tasks(self) -> List[Dict]:
        """
        扫描并加载所有待处理任务。
        - gt 分支：直接从 metadata.eval_gt.task_2_instruct.expected_instruction 读取指令
        - pred 分支：扫描 improve_root/{vl_model}/**/instruct_from_pred.json
        """
        tasks = []
        print(f"\n[加载任务] 构建退化图索引...")
        deg_map = self._build_deg_img_map()
        print(f"   索引条目: {len(deg_map)}")

        if self.instruction_source == "gt":
            # 直接从 metadata 读 expected_instruction
            gt_instruct_map: dict = {}
            for meta_path in sorted(self.degraded_root.glob("**/metadata.json")):
                group = meta_path.parent.parent.name if meta_path.parent.parent != self.degraded_root else ""
                if self.advanced_only and not group.startswith("advanced"):
                    continue
                try:
                    for item in json.load(open(meta_path)):
                        if item.get("status") == "success":
                            inst = (item.get("eval_gt", {})
                                        .get("task_2_instruct", {})
                                        .get("expected_instruction"))
                            if inst:
                                gt_instruct_map[item["id"]] = inst
                except Exception:
                    pass
            print(f"   GT 指令数: {len(gt_instruct_map)}")

            for sample_id, instruction in sorted(gt_instruct_map.items()):
                info = deg_map.get(sample_id)
                if not info:
                    continue
                group, img_id, deg_img = info
                if not deg_img or not os.path.exists(deg_img):
                    continue

                if group:
                    out_dir = self.output_base / group / img_id
                else:
                    out_dir = self.output_base / img_id
                out_dir.mkdir(parents=True, exist_ok=True)
                output_path = out_dir / f"{sample_id}_restored.png"

                if self.skip_existing and output_path.exists():
                    continue

                tasks.append({
                    "group": group, "img_id": img_id,
                    "sample_id": sample_id,
                    "degraded_image_path": deg_img,
                    "instruction": instruction,
                    "output_path": str(output_path),
                })

        else:
            # pred 分支：扫描 instruct_from_pred.json
            if not self.input_base.exists():
                print(f"⚠️ 指令目录不存在: {self.input_base}")
                return tasks

            instruct_files = sorted(self.input_base.glob(f"**/{self.instruct_file}"))
            print(f"   找到指令文件: {len(instruct_files)} 个")

            for inst_path in tqdm(instruct_files, desc="扫描任务"):
                try:
                    instruct_data = json.load(open(inst_path))
                except Exception as e:
                    print(f"   ⚠️ 读取失败 ({inst_path}): {e}")
                    continue

                for item in instruct_data:
                    sample_id   = item.get("sample_id", "")
                    instruction = item.get("instruction", "")
                    if not item.get("can_instruct") or not instruction:
                        continue

                    info = deg_map.get(sample_id)
                    if not info:
                        continue
                    group, img_id, deg_img = info
                    if not deg_img or not os.path.exists(deg_img):
                        continue

                    if group:
                        out_dir = self.output_base / group / img_id
                    else:
                        out_dir = self.output_base / img_id
                    out_dir.mkdir(parents=True, exist_ok=True)
                    output_path = out_dir / f"{sample_id}_restored.png"

                    if self.skip_existing and output_path.exists():
                        continue

                    tasks.append({
                        "group": group, "img_id": img_id,
                        "sample_id": sample_id,
                        "degraded_image_path": deg_img,
                        "instruction": instruction,
                        "output_path": str(output_path),
                    })

        print(f"   ✅ 共找到 {len(tasks)} 个待处理任务")
        return tasks

    def process_task(self, task: Dict, seed: int = 42, steps: int = 50) -> bool:
        """
        处理单个任务

        Args:
            task: 任务字典
            seed: 随机种子
            steps: 推理步数

        Returns:
            是否成功
        """
        try:
            # 调用 Runner 执行编辑
            output_images = self.runner.run(
                prompt=task["instruction"],
                input_images=task["degraded_image_path"],
                seed=seed,
                steps=steps
            )

            # 保存结果
            if output_images and len(output_images) > 0:
                output_images[0].save(task["output_path"])
                return True
            else:
                print(f"   ⚠️ 模型未返回结果: {task['sample_id']}")
                return False

        except Exception as e:
            print(f"   ❌ 处理失败 ({task['sample_id']}): {e}")
            import traceback
            traceback.print_exc()
            return False

    def run(self, seed: int = 42, steps: int = 50):
        """
        运行完整流程

        Args:
            seed: 随机种子
            steps: 推理步数
        """
        print(f"\n{'='*70}")
        print(f"  SCI-QEdit Agent 2 任务执行")
        print(f"{'='*70}\n")

        # 加载任务
        tasks = self.load_tasks()

        if not tasks:
            print("⚠️ 没有待处理任务")
            return

        print(f"\n[开始处理] 共 {len(tasks)} 个任务")
        print(f"   推理参数: seed={seed}, steps={steps}\n")

        # 处理任务
        success_count = 0
        failed_count = 0

        for task in tqdm(tasks, desc="编辑图像"):
            if self.process_task(task, seed=seed, steps=steps):
                success_count += 1
            else:
                failed_count += 1

        # 统计结果
        print(f"\n{'='*70}")
        print(f"  处理完成")
        print(f"{'='*70}")
        print(f"   ✅ 成功: {success_count}")
        print(f"   ❌ 失败: {failed_count}")
        print(f"   📂 输出目录: {self.output_base}")
        print(f"\n💡 提示: 现在可以运行 Agent 3 评估结果质量\n")


# ==================== 主函数 ====================
def main():
    parser = argparse.ArgumentParser(
        description="通用 SCI-QEdit Agent 2 任务执行器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用 OmniGen2
  python run_sci_edit_task.py \\
      --runner omnigen2 \\
      --model-path /path/to/omnigen2 \\
      --degraded-root /path/to/SCI-QEdit/outputs/image_dataset \\
      --improve-root /path/to/SCI-QEdit/outputs/improved \\
      --vl-model gpt-5.2 \\
      --edit-model omnigen2

  # 使用其他模型（需要先注册）
  python run_sci_edit_task.py \\
      --runner your_model \\
      --model-path /path/to/your_model \\
      --degraded-root /path/to/degraded \\
      --improve-root /path/to/improved \\
      --vl-model gpt-5.2 \\
      --edit-model your_model

  # 列出所有可用 Runner
  python run_sci_edit_task.py --list-runners
        """
    )

    parser.add_argument(
        "--instruction-source",
        type=str,
        choices=["gt", "pred"],
        default="pred",
        help="指令来源: gt=GT指令(instruct_from_gt.json), pred=预测指令(instruct_from_pred.json) [默认: pred]"
    )

    # Runner 选择
    parser.add_argument(
        "--runner",
        type=str,
        help="Runner 名称 (如: omnigen2)"
    )
    parser.add_argument(
        "--list-runners",
        action="store_true",
        help="列出所有可用的 Runner"
    )

    # 模型参数
    parser.add_argument(
        "--model-path",
        type=str,
        help="模型路径"
    )

    # SCI-QEdit 数据路径
    parser.add_argument(
        "--degraded-root",
        type=str,
        help="退化数据集根目录 (SCI-QEdit 的 degraded_root)"
    )
    parser.add_argument(
        "--improve-root",
        type=str,
        help="改进数据集根目录 (SCI-QEdit 的 improve_root)"
    )
    parser.add_argument(
        "--vl-model",
        type=str,
        help="VL模型名称，用于读取指令 (例如: gpt-5.2)"
    )
    parser.add_argument(
        "--edit-model",
        type=str,
        help="编辑模型名称，用于保存结果"
    )

    # 推理参数
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="推理步数 (默认: 50)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子 (默认: 42)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新处理所有样本（不跳过已存在的结果）"
    )
    parser.add_argument(
        "--advanced-only",
        action="store_true",
        help="仅处理 advanced_* 分组的样本（这些样本有 GT 标注）"
    )

    args = parser.parse_args()

    # 列出可用 Runner
    if args.list_runners:
        runners = RunnerFactory.list_runners()
        print(f"\n可用的 Runner ({len(runners)}):")
        for name in runners:
            print(f"  - {name}")
        print("\n使用方法: --runner <name>")
        return

    # 验证必需参数
    if not args.runner:
        parser.error("必须指定 --runner 或使用 --list-runners 查看可用选项")

    if not all([args.model_path, args.degraded_root, args.improve_root, args.vl_model, args.edit_model]):
        parser.error(
            "缺少必需参数。需要: --model-path, --degraded-root, --improve-root, --vl-model, --edit-model"
        )

    # 检查路径
    if not os.path.exists(args.model_path):
        print(f"❌ 模型路径不存在: {args.model_path}")
        sys.exit(1)

    if not os.path.exists(args.degraded_root):
        print(f"❌ 退化数据集路径不存在: {args.degraded_root}")
        sys.exit(1)

    if not os.path.exists(args.improve_root):
        print(f"❌ 改进数据集路径不存在: {args.improve_root}")
        sys.exit(1)

    # 创建 Runner
    print("="*70)
    print(f"  初始化 {args.runner} Runner")
    print("="*70)

    try:
        runner = RunnerFactory.create(args.runner, args)
    except Exception as e:
        print(f"❌ 创建 Runner 失败: {e}")
        sys.exit(1)

    # 创建任务处理器
    processor = SCIEditTaskProcessor(
        runner=runner,
        degraded_root=args.degraded_root,
        improve_root=args.improve_root,
        vl_model_name=args.vl_model,
        edit_model_name=args.edit_model,
        instruction_source=args.instruction_source,
        skip_existing=not args.force,
        advanced_only=args.advanced_only,
    )

    # 运行任务
    processor.run(seed=args.seed, steps=args.steps)

    print("🎉 全部任务处理完毕！")


if __name__ == "__main__":
    main()

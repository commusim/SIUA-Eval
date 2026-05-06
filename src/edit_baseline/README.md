# Edit Baseline

通用图像编辑基线执行器，对接 SCI-QEdit 流水线，支持多种本地编辑模型。

---

## 目录结构

```
edit_baseline/
├── run_sci_edit_task.py   # 主执行脚本
├── run_task.sh            # 快捷启动脚本
├── omni2_runner.py        # OmniGen2 Runner
├── unipic3_runner.py      # UniPic3 Runner
├── qwen_edit_runner.py    # Qwen-Image-Edit Runner
├── bagel_runner.py        # Bagel Runner
├── HOW_TO_ADD_NEW_MODEL.md
└── README.md              # 本文档
```

---

## 输出路径规则

| 指令来源 | 输出路径 |
|---|---|
| `pred`（Agent 0/1 预测） | `improve_root/{vl_model}/{edit_model}/` |
| `gt`（人工标注 GT 指令） | `improve_root/gt/{edit_model}/` |

> gt 分支的编辑结果与 VL 模型无关，独立保存在 `gt/` 下，便于跨 VL 模型比较编辑模型上界。
> 指令文件（`instruct_from_gt.json` / `instruct_from_pred.json`）始终由 agent_1 保存在 `improve_root/{vl_model}/` 下。

---

## 快速启动

### 方式一：使用 run_task.sh（推荐）

编辑 `run_task.sh` 顶部的配置区，然后运行：

```bash
cd /mnt/shared-storage-user/liwenzhe/SCI-QEdit/src/edit_baseline
bash run_task.sh
```

### 方式二：直接调用 Python 脚本

#### pred 分支（标准流程）

```bash
python run_sci_edit_task.py \
    --runner omnigen2 \
    --model-path /path/to/OmniGen2 \
    --degraded-root /path/to/outputs/benchmark_annotated \
    --improve-root  /path/to/outputs/benchmark_annotated_improved \
    --vl-model  gpt-5.2 \
    --edit-model omnigen2 \
    --instruction-source pred \
    --steps 50 --seed 42
```

输出：`improve_root/gpt-5.2/omnigen2/{group}/{img_id}/{sample_id}_restored.png`

#### gt 分支（上界实验）

```bash
python run_sci_edit_task.py \
    --runner omnigen2 \
    --model-path /path/to/OmniGen2 \
    --degraded-root /path/to/outputs/benchmark_annotated \
    --improve-root  /path/to/outputs/benchmark_annotated_improved \
    --vl-model  gpt-5.2 \
    --edit-model omnigen2 \
    --instruction-source gt \
    --steps 50 --seed 42
```

输出：`improve_root/gt/omnigen2/{group}/{img_id}/{sample_id}_restored.png`

> `--vl-model` 在 gt 分支下仍需提供，但**仅用于定位 pred 分支指令文件**；gt 指令直接从 `metadata.json` 的 `eval_gt.task_2_instruct.expected_instruction` 读取，无需提前运行 agent_1。

#### 仅处理 advanced 数据

```bash
python run_sci_edit_task.py \
    --runner omnigen2 \
    --model-path /path/to/OmniGen2 \
    --degraded-root /path/to/outputs/benchmark_annotated \
    --improve-root  /path/to/outputs/benchmark_annotated_improved \
    --vl-model  gpt-5.2 \
    --edit-model omnigen2 \
    --instruction-source gt \
    --advanced-only \
    --steps 50 --seed 42
```

> `--advanced-only`：只处理 `advanced_biology`、`advanced_chemistry` 等有 GT 标注的分组，跳过 `simple_*` 分组。

#### 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--runner` | 必填 | Runner 名称（见下方支持列表） |
| `--model-path` | 必填 | 本地模型权重路径 |
| `--degraded-root` | 必填 | 退化数据集根目录 |
| `--improve-root` | 必填 | 输出根目录（improve_root） |
| `--vl-model` | 必填 | VL 模型名称（用于定位指令文件） |
| `--edit-model` | 必填 | 编辑模型名称（用于命名输出目录） |
| `--instruction-source` | `pred` | `pred` 或 `gt` |
| `--advanced-only` | False | 仅处理 advanced_* 分组 |
| `--steps` | 50 | 推理步数 |
| `--seed` | 42 | 随机种子 |
| `--force` | False | 强制重跑，忽略已有结果 |

---

## 支持的 Runner

查看当前所有可用 Runner：

```bash
python run_sci_edit_task.py --list-runners
```

| Runner 名称 | 文件 | 说明 |
|---|---|---|
| `omnigen2` | `omni2_runner.py` | OmniGen2 |
| `unipic3` | `unipic3_runner.py` | UniPic3 |
| `qwen_edit` | `qwen_edit_runner.py` | Qwen-Image-Edit（支持 LoRA 权重） |

添加新模型：参考 `HOW_TO_ADD_NEW_MODEL.md`。

---

## 与 Agent 3 对接评估

运行完编辑后，用 `main_improve.py` 的 Agent 3 评估结果：

```bash
cd /mnt/shared-storage-user/liwenzhe/SCI-QEdit/src

# 评估 gt 分支（上界）+ pred 分支，仅 advanced 数据
python main_improve.py \
    --agent 3 \
    --config configs/benchmark_annotated.json \
    --eval-tasks task1,task2,task3 \
    --advanced-only

# 仅评估 gt 分支的编辑效果（E 任务）
python main_improve.py \
    --agent 3 \
    --config configs/benchmark_annotated.json \
    --eval-tasks task3 \
    --advanced-only
```

评估结果保存在：`improve_root/{vl_model}/iua_evaluation/`

---

## 典型实验流程（benchmark_annotated）

```bash
# Step 1: Agent 0 诊断（pred 分支）
python main_improve.py --agent 0 --config configs/benchmark_annotated.json

# Step 2: Agent 1 生成指令（pred + gt 均在此步生成）
python main_improve.py --agent 1 --config configs/benchmark_annotated.json --instruct-source pred
python main_improve.py --agent 1 --config configs/benchmark_annotated.json --instruct-source gt --advanced-only

# Step 3a: 用 API 模型编辑（agent_2）
python main_improve.py --agent 2 --config configs/benchmark_annotated.json --instruct-source pred
python main_improve.py --agent 2 --config configs/benchmark_annotated.json --instruct-source gt --advanced-only

# Step 3b: 用本地模型编辑（edit_baseline，可替代 Step 3a）
cd src/edit_baseline
python run_sci_edit_task.py --runner omnigen2 --model-path /path/to/model \
    --degraded-root ../outputs/benchmark_annotated \
    --improve-root  ../outputs/benchmark_annotated_improved \
    --vl-model gpt-5.2 --edit-model omnigen2 \
    --instruction-source gt --advanced-only

# Step 4: Agent 3 评估
cd ..
python main_improve.py --agent 3 --config configs/benchmark_annotated.json --advanced-only
```

# SCI-QEdit Improve Pipeline

科学图像无参考修复评估流水线，共 4 个 Agent，依次完成
**错误诊断 → 指令生成 → 图像编辑 → 质量评估**。

---

## 快速启动

> **必须使用专用 benchmark_annotated config**：`src/configs/benchmark_annotated.json`
>
> - `degraded_root` → `outputs/benchmark_annotated`（人工标注 merge 后的最终数据）
> - `improve_root`  → `outputs/benchmark_annotated_improved`（实验结果隔离存放）

```bash
cd /mnt/shared-storage-user/liwenzhe/SCI-QEdit/src

# ── 完整流程（推荐首次运行）──
python main_improve.py --all \
    --config configs/benchmark_annotated.json

# ── 单步运行 ──
python main_improve.py --agent 0 --config configs/benchmark_annotated.json             # 诊断
python main_improve.py --agent 0 --config configs/benchmark_annotated.json --evaluate  # 诊断 + 中间评估
python main_improve.py --agent 1 --config configs/benchmark_annotated.json             # 指令生成
python main_improve.py --agent 2 --config configs/benchmark_annotated.json             # 图像编辑
python main_improve.py --agent 3 --config configs/benchmark_annotated.json \
    --eval-tasks task1,task2,task3 \
    --task3-metrics clip,vqa,qscore                                                     # 全量评估

# ── 只跑评估，不重跑编辑 ──
python main_improve.py --agent 3 --config configs/benchmark_annotated.json \
    --eval-tasks task3 --task3-metrics vqa
```

---

## Config 说明

| Config 文件 | 用途 |
|-------------|------|
| `configs/benchmark_annotated.json` | ✅ **improve 实验专用**，指向 `outputs/benchmark_annotated/` |
| `configs/benchmark.json` | 旧版 benchmark 实验（指向 `benchmark/image_dataset/`） |
| `configs/api_config.json` | 开发/调试用，指向 `outputs/` 目录 |

`benchmark_annotated.json` 关键路径：

```json
{
  "paths": {
    "degraded_root": "outputs/benchmark_annotated",
    "improve_root":  "outputs/benchmark_annotated_improved"
  }
}
```

切换模型只需修改 `model_config` 中的 `vl_model_name` / `edit_model_name`，
输出目录自动按模型名分层，实验间互不干扰。

---

## 流程说明

### Agent 0 — 错误诊断

输入退化图像，判断是否存在科学错误并描述错误内容。

**读取**：`degraded_root/{image_id}/metadata.json` → `degraded_image`

**输出**：`improve_root/{vl_model}/{image_id}/diagnose.json`

```json
[
  {
    "sample_id": "BMMR_00051_add_1",
    "found": true,
    "error_description": "..."
  }
]
```

**可选评估（`--evaluate`）**：
将 `found` 和 `error_description` 与 `eval_gt.task_1_diagnose.error_description` 对比，
输出 `type_match` / `location_match` / `content_match` / `accuracy`。

---

### Agent 1 — 修复指令生成

根据 Agent 0 的诊断结果生成修复指令。

**读取**：`improve_root/{vl_model}/{image_id}/diagnose.json`（`found=True` 的条目）

**输出**：`improve_root/{vl_model}/{image_id}/instruct.json`

```json
[
  {
    "sample_id": "BMMR_00051_add_1",
    "can_instruct": true,
    "instruction": "Remove the added halo around the R cell..."
  }
]
```

**可选评估（`--evaluate`）**：
将生成指令与 `eval_gt.task_2_instruct.expected_instruction` 对比，
评估关键值覆盖率和语义相似度。

---

### Agent 2 — 图像编辑

使用编辑模型将退化图像按指令修复。

**读取**：
- `improve_root/{vl_model}/{image_id}/instruct.json`（指令）
- `degraded_root/{image_id}/metadata.json` → `degraded_image`（退化图像路径）

**输出**：`improve_root/{vl_model}/{edit_model}/{image_id}/{sample_id}_restored.png`

无评估，质量由 Agent 3 统一评估。

---

### Agent 3 — 综合评估

多维度评估修复质量，支持三个任务灵活组合。

**读取**：
- 修复图像：`improve_root/{vl_model}/{edit_model}/{image_id}/{sample_id}_restored.png`
- GT 字段（来自 `degraded_root/{image_id}/metadata.json`）：

| 任务 | GT 字段 |
|------|---------|
| Task 1（诊断评估） | `eval_gt.task_1_diagnose.error_description` |
| Task 2（指令评估） | `eval_gt.task_2_instruct.expected_instruction` |
| Task 3 CLIP | `eval_gt.task_3_evaluate.bbox` + 原图 |
| Task 3 VQA  | `eval_gt.task_3_evaluate.vqa_questions` |
| Task 3 Q-Score | `eval_gt.task_3_evaluate.original_score` |

**输出**：`improve_root/{vl_model}/{edit_model}/evaluation/`

```
evaluation/
├── task1_results.json
├── task2_results.json
├── task3_results.json
└── summary.json
```

**评估参数**：

```bash
--eval-tasks task1,task2,task3   # 选择运行的任务（默认 task3）
--task3-metrics clip,vqa,qscore  # Task 3 的指标（默认全选）
```

---

## 输出目录结构

```
benchmark/improved/
└── {vl_model_name}/                      # 如 gpt-5.2
    ├── {image_id}/
    │   ├── diagnose.json                 # Agent 0 输出
    │   └── instruct.json                 # Agent 1 输出
    └── {edit_model_name}/                # 如 gemini-2.5-flash-image
        ├── {image_id}/
        │   └── {sample_id}_restored.png  # Agent 2 输出
        └── evaluation/
            ├── task1_results.json
            ├── task2_results.json
            ├── task3_results.json
            └── summary.json              # Agent 3 汇总
```

---

## 典型实验场景

### 场景 1：评估单个模型组合

```bash
# 修改 benchmark.json 中的模型名，然后运行完整流程
python main_improve.py --all --config configs/benchmark.json
```

### 场景 2：只评估已有修复结果

```bash
# 跳过 Agent 0-2，直接运行评估
python main_improve.py --agent 3 \
    --config configs/benchmark.json \
    --eval-tasks task3 \
    --task3-metrics clip,vqa,qscore
                                                                                          
# 默认使用 LLM（推荐）
python main_improve.py --agent 3 --config configs/benchmark_annotated.json \
    --eval-tasks task1,task2 --force

# 显式指定（结果相同）
python main_improve.py --agent 3 --config configs/benchmark_annotated.json \
    --eval-tasks task1,task2 --text-metric llm --force

# 快速粗估用 overlap（无需任何模型）
python main_improve.py --agent 3 --config configs/benchmark_annotated.json \
    --eval-tasks task1,task2 --text-metric overlap --force     
```

### 场景 3：快速调试（只跑诊断）

```bash
python main_improve.py --agent 0 \
    --config configs/benchmark.json \
    --evaluate
```

---

## 故障排查

| 问题 | 解决方法 |
|------|----------|
| `metadata.json` 找不到 | 确认 `degraded_root` 指向 `benchmark/image_dataset` |
| Agent 1 无输入 | 先运行 Agent 0 |
| Agent 2 无输入 | 先运行 Agent 1 |
| Agent 3 找不到修复图像 | 先运行 Agent 2，确认路径中 vl_model/edit_model 名称一致 |
| CUDA OOM | 降低 `local_edit_batch_size` 或 `local_chat_batch_size` |
| API 超时 | 降低 `api_max_workers` |


API:
  Agent 0 的改动较小，主要是 error_description 的格式指导：
  DIAGNOSE_PROMPT = (
      "You are a senior scientist reviewing a scientific figure. "
      "This figure may or may not contain a deliberate visual error.\n\n"
      "Carefully examine the figure. If you spot a specific, visually locatable error, "
      "describe it by explaining: (1) where it is, (2) what looks wrong, and "
      "(3) why it is scientifically or logically inconsistent — "
      "for example, it contradicts a label, violates a known rule, or is "
      "inconsistent with surrounding elements.\n"
      "If the figure looks correct or you cannot pinpoint a concrete error, say so.\n\n"
      "Output ONLY a raw JSON object:\n"
      "- Error found: {\"found\": true,  "
      "\"error_description\": \"<location>: <what looks wrong> — <why it is inconsistent>\"}\n"
      "- No error:    {\"found\": false, \"error_description\": null}"
  )

  Agent 1 的改动较大，核心是：角色改为修复器 + 结构改为推理优先 + False 条件收紧：                                                                                       
  INSTRUCT_PROMPT_TPL = (                                                                                                                                                
      "You are a scientific figure repair specialist. "
      "A figure has a known error described below. "
      "Your task is to produce a precise correction instruction.\n\n"
      "Reported error: {error_description}\n\n"             
      "Step 1 — Reason toward the correct state:\n"
      "  Study the figure carefully. Based on:\n"
      "    - Scientific laws, conventions, or domain knowledge for this type of figure\n"
      "    - Visual context clues in the figure (labels, nearby elements, symmetry, "
      "      units, surrounding values)\n"
      "    - The logical structure or function of the figure as a whole\n"
      "  ...determine what the correct state at the error location should be.\n\n"
      "Step 2 — Judge and output:\n"
      "  If your reasoning yields a confident, unique correct state:\n"
      "    Output {{\"can_instruct\": true, "
      "\"instruction\": \"<what to change and exactly what to change it to>\"}}\n\n"
      "  Output {{\"can_instruct\": false, \"instruction\": null}} ONLY if, "
      "after the above reasoning, the correct state is still genuinely unresolvable — "
      "meaning no combination of scientific principle, visible context, or logical "
      "inference can uniquely determine it. "
      "Typical cases: a specific measured value was altered and no constraint bounds it; "
      "an element was completely removed with no contextual trace left to identify it.\n\n"
      "Output ONLY raw JSON, nothing else."
  )
         
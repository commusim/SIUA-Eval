<div align="center">

<h1>SIUA：科学图像效用与可升级性表征基准</h1>

<p><b>NeurIPS 2026 (ED Track)</b></p>

<p>
  <img src="https://img.shields.io/badge/NeurIPS%202026-ED%20Track-8b5cf6.svg" alt="NeurIPS 2026 ED Track">
  <a href="https://arxiv.org/abs/2606.03401"><img src="https://img.shields.io/badge/arXiv-2606.03401-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/commusim-hf/SIUA"><img src="https://img.shields.io/badge/🤗%20数据集-SIUA-yellow" alt="HuggingFace Dataset"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/许可证-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10+">
</p>

<p><b>
  <a href="README.md">English</a> | <a href="README_CH.md">中文</a>
</b></p>

</div>

---

## 最新动态

- **[2026-09]** 🎉 SIUA 已被 **NeurIPS 2026（ED Track）** 接收！
- **[2026-06]** 论文发布于 [arXiv:2606.03401](https://arxiv.org/abs/2606.03401)。
- **[2026-06]** 基准数据集发布于 [HuggingFace](https://huggingface.co/datasets/commusim-hf/SIUA)。

---

## 概述

**SIUA** 是一个用于评估多模态大语言模型（MLLM）在科学图像理解方面能力的基准数据集，重点考察模型**检测**、**解释**和**修复**科学图像中人为植入逻辑错误的能力。

科学图像蕴含复杂的视觉-逻辑结构——曲线编码趋势、箭头编码因果关系、标签编码物理量。我们构建了一套自动化流水线，通过"外科式"精准编辑（如翻转饱和度曲线、将 D/A 标签替换为 A/D、反转流向箭头等）对科学图像进行合成退化，并评估先进 MLLM 是否具备作为专家审稿人识别并修复此类错误的能力。

<p align="center">
  <img src="figs/motivation.svg" alt="研究动机" width="88%">
</p>
<p align="center"><em>研究动机：真实科学图像中存在视觉-逻辑错误，当前 MLLM 普遍无法可靠地检测或修复这类错误。</em></p>

### 主要贡献

- **SIUA 基准数据集** — 大规模科学图像退化数据集，包含三个评估任务的详细真实标注（Ground Truth）。
- **自动化退化流水线** — 4 阶段 LLM 引导流水线，识别*关键视觉-逻辑锚点*，并利用扩散模型进行合理却科学错误的编辑。
- **多智能体评估框架** — 诊断 → 指令生成 → 图像编辑 → 评估的 4-Agent 流水线，支持端到端及上界（Oracle）评估。
- **精细化评估指标** — 涵盖错误检测、指令覆盖率/相似度、基于 CLIP 的编辑质量、VQA 准确率和 Q-Score 等多维度指标。

<p align="center">
  <img src="figs/spotlight.svg" alt="SIUA 总体流程" width="92%">
</p>
<p align="center"><em>图 1：SIUA 总体流程——从原始科学图像到退化基准样本，再到多智能体评估。</em></p>

---

## 仓库结构

```
SIUA/
├── evaluate.py              # 主评估入口
├── requirements.txt
├── configs/
│   ├── default_config.py    # 配置加载器
│   └── eval_config_example.json  # 配置模板
├── agents/                  # 4-Agent 评估流水线
│   ├── agent_0_diagnose.py  # 错误检测
│   ├── agent_1_instruct.py  # 修复指令生成
│   ├── agent_2_edit.py      # 图像复原
│   └── agent_3_evaluate.py  # 指标计算
├── models/                  # 模型后端（API 与本地）
│   ├── factory.py
│   ├── api_models.py        # OpenAI / Gemini / Qwen API
│   └── local_models.py      # HuggingFace 本地模型
├── edit_baseline/           # 本地编辑模型运行器
│   ├── run_sci_edit_task.py
│   ├── omni2_runner.py
│   ├── qwen_edit_runner.py
│   └── ...
├── utils/
│   ├── json_parser.py
│   └── manifest_manager.py
└── figs/                    # 论文配图（用于 README）
```

---

## 数据集

SIUA 基准数据集已发布至 HuggingFace：

```
https://huggingface.co/datasets/commusim-hf/SIUA
```

使用 `datasets` 库下载：

```python
from datasets import load_dataset
dataset = load_dataset("commusim-hf/SIUA")
```

<p align="center">
  <img src="figs/build_dataset.svg" alt="数据集构造流水线" width="90%">
</p>
<p align="center"><em>图 2：4 阶段自动化数据集构造流水线——锚点分析 → 退化方案生成 → 方案验证 → 外科式编辑。</em></p>

### 数据案例示例

<p align="center">
  <img src="figs/datacase.svg" alt="数据案例" width="92%">
</p>
<p align="center"><em>图 3：各错误类别的典型基准样本，包含原始图像、退化版本及 GT 标注。</em></p>

### 数据格式

每条样本包含以下字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | `str` | 样本唯一标识符 |
| `original_image` | `Image` | 原始干净科学图像 |
| `degraded_image` | `Image` | 合成退化后的图像 |
| `operation_mode` | `str` | 错误类别（如曲线翻转、量纲不匹配等） |
| `eval_gt.task_1_diagnose.error_description` | `str` | 错误的文字描述（GT） |
| `eval_gt.task_2_instruct.expected_instruction` | `str` | 修复指令（GT） |
| `eval_gt.task_3_evaluate.bbox` | `list[float]` | 修改区域边界框（0–1000 坐标系） |
| `eval_gt.task_3_evaluate.vqa_questions` | `list[dict]` | 针对逻辑错误的四选一 VQA 问题 |
| `eval_gt.task_3_evaluate.score` | `list[float]` | 退化图像的 Q-Score `[客观, 主观]` |
| `eval_gt.task_3_evaluate.original_score` | `list[float]` | 原始图像的 Q-Score `[客观, 主观]` |

---

## 环境配置

### 系统要求

- Python 3.10+
- PyTorch 2.1+（本地模型需 CUDA 11.8+）
- 本地模型运行需要 40GB+ 单卡显存；API 模式无显卡要求

### 安装步骤

```bash
git clone https://github.com/your-org/SIUA.git
cd SIUA

# 创建并激活 conda 环境
conda create -n siua python=3.10 -y
conda activate siua

# 安装 PyTorch（请根据 CUDA 版本访问 https://pytorch.org 获取正确命令）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 安装其余依赖
pip install -r requirements.txt
```

---

## 配置说明

所有流水线行为均通过一个 JSON 配置文件控制。复制模板并填写路径和 API Key：

```bash
cp configs/eval_config_example.json configs/my_eval_config.json
# 编辑 configs/my_eval_config.json
```

**关键字段说明：**

```json
{
  "backend_mode": "api",

  "paths": {
    "degraded_root": "/path/to/downloaded/SIUA/dataset",
    "improve_root":  "/path/to/evaluation/outputs"
  },

  "model_config": {
    "base_url":        "https://api.openai.com/v1",
    "api_key":         "YOUR_API_KEY",
    "vl_model_name":   "gpt-4o",
    "edit_model_name": "gemini-2.5-flash-image"
  }
}
```

| `backend_mode` | 说明 |
|----------------|------|
| `"api"` | 调用远程 API（OpenAI / Gemini / Qwen），**无需 GPU** |
| `"local"` | 调用本地 HuggingFace 模型，需要 40GB+ 显存 |

完整字段说明请参见 [`configs/eval_config_example.json`](configs/eval_config_example.json)。

---

## 快速开始

### 一键完整评估（pred 分支）

```bash
# 顺序运行全部 4 个 Agent，完成基准评估
python evaluate.py --all --config configs/my_eval_config.json
```

流程包含：
1. **Agent 0 — 诊断**：检测退化图像中的错误
2. **Agent 1 — 指令生成**：根据诊断结果生成修复指令
3. **Agent 2 — 图像编辑**：调用编辑模型进行图像复原
4. **Agent 3 — 评估**：计算所有基准指标

---

## 详细使用说明

### 单独运行各 Agent

```bash
# Agent 0：错误检测
python evaluate.py --agent 0 --config configs/my_eval_config.json

# Agent 1：修复指令生成
python evaluate.py --agent 1 --config configs/my_eval_config.json

# Agent 2：图像复原
python evaluate.py --agent 2 --config configs/my_eval_config.json

# Agent 3：综合评估（所有任务）
python evaluate.py --agent 3 --config configs/my_eval_config.json \
    --eval-tasks task1,task2,task3
```

### Oracle 上界评估

跳过 Agent 0，使用人工标注的 GT 错误描述来评估编辑模型的天花板性能：

```bash
python evaluate.py --agent 1 --instruct-source gt --config configs/my_eval_config.json
python evaluate.py --agent 2 --instruct-source gt --config configs/my_eval_config.json
python evaluate.py --agent 3 --config configs/my_eval_config.json
```

### 命令行动态覆盖配置

无需修改 JSON 文件，直接在命令行覆盖配置字段：

```bash
python evaluate.py --agent 0 --config configs/my_eval_config.json \
    --set model_config.vl_model_name=claude-3-7-sonnet-20250219 \
    --set paths.improve_root=/outputs/exp_claude
```

### 强制重新处理

忽略已完成的缓存，从头重跑：

```bash
python evaluate.py --all --config configs/my_eval_config.json --force
```

---

## 评估流水线结构

```
[SIUA 数据集]
degraded_root/
  {img_id}/
    metadata.json         （GT 标注 + 退化图路径）
    {plan_id}.png         （退化图像）
         │
         ▼
Agent 0 — 诊断            检测错误存在性，输出错误描述
         │
         ▼
Agent 1 — 指令生成        根据诊断生成修复指令
         │
         ▼
Agent 2 — 图像编辑        调用编辑模型复原图像
         │
         ▼
Agent 3 — 评估            计算三个任务的多维指标

improve_root/
  {vl_model}/
    {img_id}/
      diagnose.json                       # Agent 0 输出
      instruct_from_pred.json             # Agent 1 输出
    {edit_model}/
      {img_id}/{sample_id}_restored.png   # Agent 2 输出
      evaluation/
        task1_results.json
        task2_results.json
        task3_results.json
        summary.json
  gt/                                     # Oracle 分支
    {edit_model}/{img_id}/...
```

---

## 评估指标

| 任务 | 指标 | 说明 |
|------|------|------|
| **Task 1：诊断** | 检测准确率 | 是否正确判断图像中错误的存在/不存在 |
| | P/I 文本重叠 | 预测错误描述与 GT 的文本重叠率 |
| **Task 2：指令生成** | 指令覆盖率 | 预测指令对 GT 修复步骤的覆盖程度 |
| | 语义相似度 | BERTScore / LLM 评判的语义相似度 |
| **Task 3：编辑质量** | CLIP 分数 | 复原图与原图的语义对齐程度 |
| | VQA 准确率 | 四选一逻辑错误 VQA 问题的正确率 |
| | ΔQ-Score（客观） | 复原后客观质量分数的变化量 |
| | ΔQ-Score（主观） | 复原后主观质量分数的变化量 |

---

## 支持的模型

### 视觉语言模型（VLM）

| 模型 | 后端 | 备注 |
|------|------|------|
| GPT-4o | `api` | 需要 OpenAI API Key |
| GPT-5.2 | `api` | 需要 OpenAI API Key |
| Gemini 2.5 Flash | `api` | 需要 Google API Key |
| Qwen3.6-Plus | `api` | 需要 Qwen API Key |
| InternVL3（任意规模） | `local` | 需要 GPU |
| Qwen3-VL-235B | `local` | 需要多卡（80GB×4+） |

### 图像编辑模型

| 模型 | 后端 | 备注 |
|------|------|------|
| Gemini 2.5 Flash Image | `api` | 推荐 API 模式首选 |
| Qwen-Image-Edit | `api` / `local` | 支持 API 或本地推理 |
| OmniGen2 | `local` | 需要 40GB+ 显存 |
| UniPic3 | `local` | 需要 40GB+ 显存 |
| BAGEL-7B | `local` | 需要 40GB+ 显存 |
| FLUX.2-dev | `local` | 需要 24GB+ 显存 |
| Step1X-Edit | `local` | 需要 40GB+ 显存 |

---

## 实验结果

> 完整结果与分析详见论文（NeurIPS 2026, ED Track）：[arXiv:2606.03401](https://arxiv.org/abs/2606.03401)

---

## 引用

如果 SIUA 对您的研究有帮助，请引用我们的论文：

```bibtex
@article{li2026siua,
  title   = {Towards Characterizing Scientific Image Utility and Upgradability},
  author  = {Li, WenZhe and Yan, Qihang and Chen, Liang and Wang, Junying and
             Guo, Yijing and Wen, Farong and Li, Chunyi and Zhang, Zicheng and Zhai, Guangtao},
  journal = {arXiv preprint arXiv:2606.03401},
  year    = {2026}
}
```

---

## 许可证

本项目代码遵循 **MIT License**，详情见 [LICENSE](LICENSE)。

SIUA 数据集遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 协议。

---

## 联系方式

维护者：[李文哲 Wenzhe Li](https://commusim.github.io/)，欢迎提 issue 交流。
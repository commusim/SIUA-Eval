<div align="center">

<h1>SIUA: Towards Characterizing Scientific Image Utility and Upgradability</h1>

<p><b>NeurIPS 2026 (ED Track)</b></p>

<p>
  <img src="https://img.shields.io/badge/NeurIPS%202026-ED%20Track-8b5cf6.svg" alt="NeurIPS 2026 ED Track">
  <a href="https://arxiv.org/abs/2606.03401"><img src="https://img.shields.io/badge/arXiv-2606.03401-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/commusim-hf/SIUA"><img src="https://img.shields.io/badge/🤗%20Dataset-SIUA-yellow" alt="HuggingFace Dataset"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10+">
</p>

<p><b>
  <a href="README.md">English</a> | <a href="README_CH.md">中文</a>
</b></p>

</div>

---

## News

- **[2026-09]** 🎉 SIUA has been **accepted to NeurIPS 2026 (ED Track)**!
- **[2026-06]** Paper released on [arXiv:2606.03401](https://arxiv.org/abs/2606.03401).
- **[2026-06]** Benchmark dataset released on [HuggingFace](https://huggingface.co/datasets/commusim-hf/SIUA).

---

## Overview

**SIUA** is a benchmark for evaluating Multimodal Large Language Models (MLLMs) on their ability to **detect**, **interpret**, and **restore** deliberate logical errors embedded in scientific figures.

Scientific figures encode complex visual-logical structures — curves encoding trends, arrows encoding causal flow, labels encoding physical quantities. We introduce an automated pipeline to synthetically degrade such figures with *surgical* precision edits (e.g., inverting a saturation curve, swapping a D/A converter label to A/D, reversing a flow arrow), then assess whether state-of-the-art MLLMs can act as expert reviewers to identify and fix these errors.

<p align="center">
  <img src="figs/motivation.svg" alt="Motivation" width="88%">
</p>
<p align="center"><em>Motivation: real-world scientific figures contain visual-logical errors that current MLLMs fail to reliably detect or correct.</em></p>

### Key Contributions

- **SIUA Benchmark** — A large-scale dataset of scientifically degraded figures with rich ground-truth annotations across three evaluation tasks.
- **Automated Degradation Pipeline** — A 4-stage LLM-guided pipeline that identifies *critical visual-logical anchors* and creates plausible but scientifically incorrect edits using diffusion-based editing models.
- **Multi-Agent Evaluation Framework** — A 4-agent pipeline (Diagnose → Instruct → Edit → Evaluate) enabling both end-to-end and upper-bound (oracle) evaluation of MLLMs.
- **Fine-grained Metrics** — Task-specific metrics covering error detection, instruction coverage/similarity, CLIP-based edit quality, VQA accuracy, and Q-Score.

<p align="center">
  <img src="figs/spotlight.svg" alt="SIUA Pipeline Overview" width="92%">
</p>
<p align="center"><em>Figure 1: The SIUA pipeline — from source figures to degraded benchmark samples and multi-agent evaluation.</em></p>

---

## Repository Structure

```
SIUA/
├── evaluate.py              # Main evaluation entry point
├── requirements.txt
├── configs/
│   ├── default_config.py    # Config loader
│   └── eval_config_example.json
├── agents/                  # 4-agent evaluation pipeline
│   ├── agent_0_diagnose.py  # Error detection
│   ├── agent_1_instruct.py  # Repair instruction generation
│   ├── agent_2_edit.py      # Image restoration
│   └── agent_3_evaluate.py  # Metric computation
├── models/                  # Model backends (API & local)
│   ├── factory.py
│   ├── api_models.py        # OpenAI / Gemini / Qwen API
│   └── local_models.py      # HuggingFace local models
├── edit_baseline/           # Local editing model runners
│   ├── run_sci_edit_task.py
│   ├── omni2_runner.py
│   ├── qwen_edit_runner.py
│   └── ...
├── utils/
│   ├── json_parser.py
│   └── manifest_manager.py
└── figs/                    # Paper figures for README
```

---

## Dataset

The SIUA benchmark dataset is available on HuggingFace:

```
https://huggingface.co/datasets/commusim-hf/SIUA
```

Download with the HuggingFace `datasets` library:

```python
from datasets import load_dataset
dataset = load_dataset("commusim-hf/SIUA")
```

<p align="center">
  <img src="figs/build_dataset.svg" alt="Dataset Construction Pipeline" width="90%">
</p>
<p align="center"><em>Figure 2: The 4-stage automated dataset construction pipeline: anchor analysis → degradation planning → validation → surgical editing.</em></p>

### Qualitative Examples

<p align="center">
  <img src="figs/datacase.svg" alt="Data Cases" width="92%">
</p>
<p align="center"><em>Figure 3: Representative benchmark samples across error categories, with original images, degraded versions, and GT annotations.</em></p>

### Dataset Schema

Each sample contains:

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Unique sample identifier |
| `original_image` | `Image` | Clean source scientific figure |
| `degraded_image` | `Image` | Synthetically degraded version |
| `operation_mode` | `str` | Error category (e.g., Curve Inversion, Dimensional Mismatch) |
| `eval_gt.task_1_diagnose.error_description` | `str` | GT textual description of the error |
| `eval_gt.task_2_instruct.expected_instruction` | `str` | GT repair instruction |
| `eval_gt.task_3_evaluate.bbox` | `list[float]` | Bounding box of the modified region (0–1000 scale) |
| `eval_gt.task_3_evaluate.vqa_questions` | `list[dict]` | 4-choice VQA questions targeting the logical error |
| `eval_gt.task_3_evaluate.score` | `list[float]` | Q-Score `[obj, subj]` of the degraded image |
| `eval_gt.task_3_evaluate.original_score` | `list[float]` | Q-Score `[obj, subj]` of the original clean image |

---

## Environment Setup

### Requirements

- Python 3.10+
- PyTorch 2.1+ (with CUDA 11.8+ for local models)
- 40GB+ GPU VRAM per model (local mode only; API mode has no GPU requirement)

### Installation

```bash
git clone https://github.com/your-org/SIUA.git
cd SIUA

# Create and activate a conda environment
conda create -n siua python=3.10 -y
conda activate siua

# Install PyTorch (visit https://pytorch.org for the correct CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install all other dependencies
pip install -r requirements.txt
```

---

## Configuration

All pipeline behavior is controlled by a single JSON config file. Copy the provided template and fill in your paths and API keys:

```bash
cp configs/eval_config_example.json configs/my_eval_config.json
# Edit configs/my_eval_config.json
```

**Key fields:**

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

| `backend_mode` | Description |
|----------------|-------------|
| `"api"` | Uses remote API endpoints (OpenAI, Gemini, Qwen). **No GPU required.** |
| `"local"` | Uses locally hosted HuggingFace models. Requires 40GB+ VRAM. |

For a full description of all config fields, see [`configs/eval_config_example.json`](configs/eval_config_example.json).

---

## Quick Start

### Full Automated Evaluation (pred branch)

```bash
# Run all 4 agents sequentially on the SIUA benchmark
python evaluate.py --all --config configs/my_eval_config.json
```

This runs:
1. **Agent 0 — Diagnose**: detect errors in degraded figures
2. **Agent 1 — Instruct**: generate repair instructions
3. **Agent 2 — Edit**: restore images using an editing model
4. **Agent 3 — Evaluate**: compute all benchmark metrics

---

## Detailed Usage

### Individual Agents

```bash
# Agent 0: Error detection
python evaluate.py --agent 0 --config configs/my_eval_config.json

# Agent 1: Repair instruction generation
python evaluate.py --agent 1 --config configs/my_eval_config.json

# Agent 2: Image restoration
python evaluate.py --agent 2 --config configs/my_eval_config.json

# Agent 3: Evaluation (all tasks)
python evaluate.py --agent 3 --config configs/my_eval_config.json \
    --eval-tasks task1,task2,task3
```

### Oracle (Upper-Bound) Evaluation

Skip Agent 0 and use GT annotations to measure the editing model's ceiling performance:

```bash
python evaluate.py --agent 1 --instruct-source gt --config configs/my_eval_config.json
python evaluate.py --agent 2 --instruct-source gt --config configs/my_eval_config.json
python evaluate.py --agent 3 --config configs/my_eval_config.json
```

### Override Config at Runtime

```bash
python evaluate.py --agent 0 --config configs/my_eval_config.json \
    --set model_config.vl_model_name=claude-3-7-sonnet-20250219 \
    --set paths.improve_root=/outputs/exp_claude
```

### Force Reprocess

```bash
python evaluate.py --all --config configs/my_eval_config.json --force
```

---

## Evaluation Pipeline

```
[SIUA Dataset]
degraded_root/
  {img_id}/
    metadata.json         (GT annotations + degraded image paths)
    {plan_id}.png         (degraded image)
         │
         ▼
Agent 0 — Diagnose        detect error presence and describe it
         │
         ▼
Agent 1 — Instruct        generate repair instruction from diagnosis
         │
         ▼
Agent 2 — Edit            restore the image using an editing model
         │
         ▼
Agent 3 — Evaluate        compute metrics across 3 tasks

improve_root/
  {vl_model}/
    {img_id}/
      diagnose.json                     # Agent 0 output
      instruct_from_pred.json           # Agent 1 output
    {edit_model}/
      {img_id}/{sample_id}_restored.png # Agent 2 output
      evaluation/
        task1_results.json
        task2_results.json
        task3_results.json
        summary.json
  gt/                                   # Oracle branch
    {edit_model}/{img_id}/...
```

---

## Evaluation Metrics

| Task | Metric | Description |
|------|--------|-------------|
| **Task 1: Diagnose** | Detection Accuracy | Whether error presence/absence is correctly identified |
| | P/I Text Overlap | Overlap between predicted and GT error description |
| **Task 2: Instruct** | Instruction Coverage | How completely the predicted instruction covers GT repair steps |
| | Semantic Similarity | BERTScore / LLM-judged similarity to GT instruction |
| **Task 3: Edit Quality** | CLIP Score | Semantic alignment of restored image with original |
| | VQA Accuracy | Correct answers on logic-break 4-choice VQA questions |
| | ΔQ-Score (Obj.) | Change in objective quality score after restoration |
| | ΔQ-Score (Subj.) | Change in subjective quality score after restoration |

---

## Supported Models

### Vision-Language Models (VLM)

| Model | Backend | Notes |
|-------|---------|-------|
| GPT-4o | `api` | Requires OpenAI API key |
| GPT-5.2 | `api` | Requires OpenAI API key |
| Gemini 2.5 Flash | `api` | Requires Google API key |
| Qwen3.6-Plus | `api` | Requires Qwen API key |
| InternVL3 (any size) | `local` | Requires GPU |
| Qwen3-VL-235B | `local` | Requires multi-GPU (80GB×4+) |

### Image Editing Models

| Model | Backend | Notes |
|-------|---------|-------|
| Gemini 2.5 Flash Image | `api` | Recommended for API-mode experiments |
| Qwen-Image-Edit | `api` / `local` | API or local inference |
| OmniGen2 | `local` | Requires 40GB+ VRAM |
| UniPic3 | `local` | Requires 40GB+ VRAM |
| BAGEL-7B | `local` | Requires 40GB+ VRAM |
| FLUX.2-dev | `local` | Requires 24GB+ VRAM |
| Step1X-Edit | `local` | Requires 40GB+ VRAM |

---

## Experimental Results

> Full results and analysis are available in the paper (NeurIPS 2026, ED Track): [arXiv:2606.03401](https://arxiv.org/abs/2606.03401)

---

## Citation

If you find SIUA useful in your research, please cite:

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

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

The SIUA dataset is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

---

## Contact

Maintained by [Wenzhe Li](https://commusim.github.io/). Questions and issues are welcome.
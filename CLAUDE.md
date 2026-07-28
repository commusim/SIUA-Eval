# SIUA — Project Guide for Claude Code

## Project Identity
- **Public name**: SIUA (Scientific Image Understanding and Assessment)
- **Internal codename**: SCI-QEdit (used in config files and comments)
- **ArXiv**: https://arxiv.org/abs/2606.03401
- **Dataset**: https://huggingface.co/datasets/commusim-hf/SIUA
- **Git user**: liwenzhe

---

## Repository Layout (post-refactor)

```
SIUA/                          ← project root
├── evaluate.py                ← main evaluation entry point
├── requirements.txt
├── .gitignore                 ← data_pipeline/ and src/ are ignored
├── README.md                  ← English README
├── README_CH.md               ← Chinese README
├── CLAUDE.md                  ← this file
│
├── agents/                    ← PUBLIC — 4-agent evaluation pipeline
│   ├── agent_0_diagnose.py
│   ├── agent_1_instruct.py
│   ├── agent_2_edit.py
│   └── agent_3_evaluate.py
│
├── models/                    ← PUBLIC — shared model backends
│   ├── factory.py             (get_chat_backend / get_edit_backend)
│   ├── base.py                (abstract BaseChatBackend, BaseEditBackend)
│   ├── api_models.py          (ApiChat, ApiEdit — OpenAI/Gemini/Qwen)
│   ├── local_models.py        (LocalChat, LocalEdit — HuggingFace)
│   └── QScorer.py             (quality scoring model)
│
├── edit_baseline/             ← PUBLIC — local editing model runners
│   ├── run_sci_edit_task.py   (orchestrator, supports pred/gt branches)
│   ├── omni2_runner.py
│   ├── qwen_edit_runner.py
│   └── ...
│
├── utils/                     ← PUBLIC — shared utilities
│   ├── json_parser.py         (safe_json_parse with error recovery)
│   └── manifest_manager.py   (global progress tracking)
│
├── configs/                   ← PUBLIC — config management
│   ├── default_config.py      (CONFIG singleton, load_config_from_file)
│   └── eval_config_example.json
│
├── figs/                      ← PUBLIC — paper figures (add here for README)
│
└── data_pipeline/             ← PRIVATE — gitignored, dataset construction only
    ├── degrade/               (4-step degradation: analyze→plan→validate→edit)
    ├── dataset_builder/       (GT annotation: SA2VA→bbox→VQA→Q-Score)
    ├── image_select/          (source image filtering & deduplication)
    ├── run_degrade.py         (entry: python data_pipeline/run_degrade.py --step N)
    └── run_build.py           (entry: python data_pipeline/run_build.py --step N)
```

> **NOT tracked by git**: `data_pipeline/`, `src/` (old pre-refactor dir), `outputs/`, `workdir/`, `.env`, `*.key`

---

## Evaluation Pipeline

### Three-Phase Design

| Phase | Entry | Description |
|-------|-------|-------------|
| Degrade images | `data_pipeline/run_degrade.py` | Create degraded dataset (private) |
| Annotate GT | `data_pipeline/run_build.py` | Fill eval_gt fields (private) |
| **Evaluate MLLMs** | **`evaluate.py`** | **Public benchmark evaluation** |

### Four-Agent Evaluation

```
Agent 0  Diagnose   → detect error in degraded figure
Agent 1  Instruct   → generate repair instruction
Agent 2  Edit       → restore image with editing model
Agent 3  Evaluate   → compute Task 1/2/3 metrics
```

**pred branch**: full automation (Agent 0 → 1 → 2 → 3), measures real capability  
**gt branch**: oracle upper-bound (skip Agent 0, use GT), measures editing ceiling

---

## Key Commands

```bash
# Full evaluation
python evaluate.py --all --config configs/my_eval_config.json

# Individual agent
python evaluate.py --agent 0 --config configs/my_eval_config.json

# Oracle branch
python evaluate.py --agent 1 --instruct-source gt --config configs/my_eval_config.json

# Override config field at runtime
python evaluate.py --agent 0 --config configs/my_eval_config.json \
    --set model_config.vl_model_name=gpt-4o

# Data pipeline (private, run from project root)
python data_pipeline/run_degrade.py --config configs/my_config.json --step 3
python data_pipeline/run_build.py   --config configs/my_config.json --all
```

---

## Important Conventions

- Run all scripts **from the project root** (`cd SIUA && python evaluate.py ...`). The packages `agents/`, `models/`, `utils/`, `configs/` are root-level and rely on the working directory being the project root.
- Agent files import from `utils.*`, `configs.*`, `models.*` — these paths do NOT change between releases.
- `data_pipeline/run_degrade.py` adds both the project root and `data_pipeline/` to `sys.path` so internal imports resolve correctly.
- Config files with absolute server paths (e.g., `/mnt/shared-storage-user/...`) must **not** be committed. Use `configs/eval_config_example.json` as the template.
- Figures for the README go under `figs/` — uncomment the `![img](figs/xxx.png)` placeholders in README.md and README_CH.md after adding images.

---

## Adding Paper Figures

Placeholder comments exist in both READMEs for:
- `figs/teaser.png` — pipeline overview / teaser figure
- `figs/main_results.png` — main quantitative results table
- `figs/qualitative.png` — qualitative comparison examples

To activate: add the image file, then uncomment the corresponding `<!-- ![...](figs/...) -->` line in README.md and README_CH.md.

---

## Citation Placeholder

The BibTeX block in both READMEs has `author = {}` as a placeholder. Fill in author names before the official release.

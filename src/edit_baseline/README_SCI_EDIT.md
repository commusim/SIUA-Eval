# SCI-QEdit 外部模型集成：通用 Runner 系统

将任意图像编辑模型集成到 SCI-QEdit 评测流程，用于执行 Agent 2 的图像编辑任务。

---

## 📋 功能说明

本目录提供了一个**通用的 Runner 系统**，可以将任何图像编辑模型集成到 SCI-QEdit 流程：

1. **读取 SCI-QEdit 数据**：从 `improve_root/{vl_model}/*/instruct.json` 读取 Agent 1 生成的修复指令
2. **加载退化图像**：从 `degraded_root/{img_id}/{sample_id}.png` 读取退化图像
3. **执行图像编辑**：使用任意符合接口的模型执行修复
4. **保存结果**：保存到 `improve_root/{vl_model}/{edit_model}/{img_id}/{sample_id}_restored.png`

**关键特性**：
- ✅ **模型无关**：支持任意实现了 `run()` 接口的模型
- ✅ **易于扩展**：只需几行代码即可添加新模型
- ✅ **断点续传**：自动跳过已处理的样本
- ✅ **配置化**：通过参数灵活控制

---

## 🗂️ 文件说明

```
SCI-EDIT/
├── omni-batch.py               # OmniGen2Runner 示例实现
├── run_sci_edit_task.py        # ⭐ 通用任务执行器
├── run_task.sh                 # ⭐ 快捷运行脚本
├── HOW_TO_ADD_NEW_MODEL.md     # ⭐ 如何添加新模型
└── README_SCI_EDIT.md          # 本文档
```

---

## 🚀 快速开始

### 前置条件

1. **已完成 SCI-QEdit Agent 0/1**：
   ```bash
   cd /path/to/SCI-QEdit/src
   python main_improve_refactor.py --agent 0 --config configs/api_config.json
   python main_improve_refactor.py --agent 1 --config configs/api_config.json
   ```

2. **图像编辑模型已准备**：
   - 模型已下载到本地
   - 已创建对应的 Runner（参考 `omni-batch.py`）

---

### Step 1: 查看可用 Runner

```bash
cd /path/to/OmniGen2/SCI-EDIT

python run_sci_edit_task.py --list-runners
```

输出示例：
```
可用的 Runner (1):
  - omnigen2

使用方法: --runner <name>
```

---

### Step 2: 配置运行脚本

编辑 `run_task.sh`，修改配置：

```bash
# Runner 选择
RUNNER="omnigen2"  # 或 "your_model"

# 模型路径
MODEL_PATH="/path/to/your/model"

# SCI-QEdit 数据路径
DEGRADED_ROOT="/path/to/SCI-QEdit/outputs/image_dataset"
IMPROVE_ROOT="/path/to/SCI-QEdit/outputs/improved"

# 模型配置
VL_MODEL="gpt-5.2"        # Agent 0/1 使用的 VL 模型
EDIT_MODEL="omnigen2"     # 当前编辑模型名称

# 推理参数
STEPS=50
SEED=42
```

---

### Step 3: 执行任务

```bash
cd /path/to/OmniGen2/SCI-EDIT

# 方式1：使用脚本
bash run_task.sh

# 方式2：手动运行（OmniGen2）
python run_sci_edit_task.py \
    --runner omnigen2 \
    --model-path /path/to/omnigen2 \
    --degraded-root /path/to/degraded \
    --improve-root /path/to/improved \
    --vl-model gpt-5.2 \
    --edit-model omnigen2 \
    --steps 50 \
    --seed 42

# 方式3：使用其他模型
python run_sci_edit_task.py \
    --runner your_model \
    --model-path /path/to/your_model \
    --degraded-root /path/to/degraded \
    --improve-root /path/to/improved \
    --vl-model gpt-5.2 \
    --edit-model your_model
```

---

### Step 4: 评估结果

回到 SCI-QEdit 项目，运行 Agent 3 评估：

```bash
cd /path/to/SCI-QEdit/src

python main_improve_refactor.py --agent 3 \
    --config configs/eval/your_config.json \
    --eval-tasks task3 \
    --task3-metrics clip,vqa,qscore
```

**重要**：确保 `eval_config.json` 中的路径配置正确：

```json
{
  "paths": {
    "improve_root": "/path/to/SCI-QEdit/outputs/improved"
  },
  "model_config": {
    "vl_model_name": "gpt-5.2",
    "edit_model_name": "omnigen2"  # 或 "your_model"
  }
}
```

---

## 🔧 添加新模型

如果你想集成其他图像编辑模型，请参考：**[HOW_TO_ADD_NEW_MODEL.md](HOW_TO_ADD_NEW_MODEL.md)**

### 快速示例

1. **创建 Runner 文件**（如 `your_model_batch.py`）：

```python
class YourModelRunner:
    def __init__(self, model_path: str):
        # 加载你的模型
        pass

    def run(self, prompt: str, input_images: str, seed: int, steps: int) -> List[Image.Image]:
        # 执行图像编辑
        pass
```

2. **注册 Runner**（在 `run_sci_edit_task.py` 中）：

```python
def register_builtin_runners():
    # ...现有代码...

    try:
        from your_model_batch import YourModelRunner
        RunnerFactory.register("your_model", YourModelRunner)
    except ImportError:
        pass
```

3. **运行**：

```bash
python run_sci_edit_task.py \
    --runner your_model \
    --model-path /path/to/your_model \
    ...
```

**详细说明**：请查看 [HOW_TO_ADD_NEW_MODEL.md](HOW_TO_ADD_NEW_MODEL.md)

---

## 📊 输出目录结构

```
outputs/improved/
└── gpt-5.2/                    # VL模型目录
    ├── 0/
    │   ├── diagnose.json       # Agent 0 输出
    │   └── instruct.json       # Agent 1 输出
    └── omnigen2/               # 编辑模型目录 ⭐ 新增
        ├── 0/
        │   ├── 0_remove_1_restored.png
        │   ├── 0_remove_2_restored.png
        │   └── ...
        ├── 1/
        │   └── ...
        └── evaluation_results.json  # Agent 3 输出
```

---

## 🔧 高级用法

### 强制重新处理所有样本

默认情况下，脚本会跳过已存在的结果（断点续传）。如果需要重新处理：

```bash
python run_sci_edit_task.py \
    --model-path /path/to/omnigen2 \
    --degraded-root /path/to/degraded \
    --improve-root /path/to/improved \
    --vl-model gpt-5.2 \
    --edit-model omnigen2 \
    --force  # 强制重新处理
```

### 自定义推理参数

```bash
python run_sci_edit_task.py \
    --model-path /path/to/omnigen2 \
    --degraded-root /path/to/degraded \
    --improve-root /path/to/improved \
    --vl-model gpt-5.2 \
    --edit-model omnigen2 \
    --steps 100 \        # 增加推理步数
    --seed 123           # 修改随机种子
```

---

## 🔍 故障排查

### 问题1：找不到指令文件

**症状**：
```
⚠️ 指令目录不存在: /path/to/improved/gpt-5.2
```

**原因**：未运行 Agent 1

**解决**：
```bash
cd /path/to/SCI-QEdit/src
python main_improve_refactor.py --agent 1 --config configs/api_config.json
```

---

### 问题2：找不到退化图像

**症状**：
```
⚠️ 未找到退化图像: 0/0_remove_1
```

**原因**：`degraded_root` 路径不正确

**解决**：检查路径是否指向正确的退化数据集目录

---

### 问题3：模型加载失败

**症状**：
```
❌ 模型路径不存在: /path/to/omnigen2
```

**解决**：
- 确认模型路径正确
- 确认模型目录包含完整的权重文件和代码文件

---

## 🎯 与 SCI-QEdit 集成

### 完整评测流程

```bash
# 1. 在 SCI-QEdit 中运行 Agent 0/1
cd /path/to/SCI-QEdit/src
python main_improve_refactor.py --agent 0 --config configs/api_config.json
python main_improve_refactor.py --agent 1 --config configs/api_config.json

# 2. 在外部项目中运行 Agent 2（使用任意模型）
cd /path/to/your_model_project/SCI-EDIT

# 使用 OmniGen2
bash run_task.sh  # 或直接调用 run_sci_edit_task.py

# 使用其他模型
python run_sci_edit_task.py \
    --runner your_model \
    --model-path /path/to/model \
    --degraded-root /path/to/degraded \
    --improve-root /path/to/improved \
    --vl-model gpt-5.2 \
    --edit-model your_model

# 3. 回到 SCI-QEdit 运行 Agent 3 评估
cd /path/to/SCI-QEdit/src
python main_improve_refactor.py --agent 3 \
    --config configs/eval/gpt5_your_model.json \
    --eval-tasks task3 \
    --task3-metrics clip,vqa,qscore
```

---

## 🎨 支持的模型示例

基于相同的 Runner 接口，你可以集成任何图像编辑模型：

| 模型 | Runner 名称 | 说明 |
|------|------------|------|
| OmniGen2 | `omnigen2` | 已内置支持 |
| DALL-E Edit | `dalle_edit` | 需实现 API 调用 |
| SD-Inpaint | `sd_inpaint` | 需实现 Diffusers pipeline |
| Qwen-Image-Edit | `qwen_edit` | 需实现本地推理 |
| 自定义模型 | `your_model` | 遵循接口规范 |

**添加新模型只需**：
1. 创建 `your_model_batch.py` 文件
2. 实现 `run()` 方法
3. 在 `run_sci_edit_task.py` 中注册
4. 运行任务

---

## 💡 提示

- **断点续传**：默认跳过已处理的样本，可以随时中断和恢复
- **批量处理**：脚本自动扫描所有待处理样本
- **结果兼容**：输出格式与 SCI-QEdit Agent 2 完全兼容，可以直接用于 Agent 3 评估
- **模型无关**：通过统一接口支持任意图像编辑模型
- **易于扩展**：添加新模型只需几行代码

---

## 🔗 相关文档

- **添加新模型**：[HOW_TO_ADD_NEW_MODEL.md](HOW_TO_ADD_NEW_MODEL.md)
- **SCI-QEdit 项目**：`/path/to/SCI-QEdit/`
- **OmniGen2 项目**：`/path/to/OmniGen2/`

---

**最后更新**: 2026-03-12
**版本**: v2.0 (通用 Runner 版)

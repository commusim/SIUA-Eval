# Dataset Builder 模块

## 功能说明
在 degrade 流程完成后，运行本模块填充 `eval_gt.task_3_evaluate` 中的评估所需字段。

## 核心特性
- ✅ **模块解耦**: SA2VA prompt生成与bbox检测分离为独立步骤
- ✅ **批量推理**: 所有步骤均支持batch推理，显著提升效率
- ✅ **可视化保存**: SA2VA检测结果保存全局对比图
- ✅ **断点续跑**: 支持中断后继续处理
- ✅ **灵活配置**: 支持模型路径和batch size自定义

## 数据流
```
degrade (step3_edit.py)
    ↓ 生成 metadata.json，eval_gt.task_3_evaluate 中包含 None 字段
Step 1.1: 生成SA2VA Prompts
    ↓ 使用VLM对比原图和退化图 → sa2va_prompts.json
Step 1.2: SA2VA检测Bbox
    ↓ 批量检测，保存可视化 → 填充 eval_gt.task_3_evaluate.bbox
Step 2: 生成VQA问题
    ↓ 批量生成Logic-Break MCQ → 填充 eval_gt.task_3_evaluate.vqa_questions
Step 3: 计算Q-Score
    ↓ 批量计算质量分数 → 填充 eval_gt.task_3_evaluate.score
improve (使用完整的 eval_gt 进行三阶段评估)
```

## 目录结构
```
dataset_builder/
├── __init__.py
├── step1_generate_sa2va_prompts.py  # 生成SA2VA prompts
├── step2_fill_bbox.py               # SA2VA检测bbox + 可视化
├── step3_fill_vqa.py                # 生成VQA问题
├── step4_fill_qscore.py             # 计算Q-Score
└── README.md                        # 本文档
```

## 使用方法

### 运行完整流程
```bash
cd /mnt/shared-storage-user/liwenzhe/SCI-QEdit/src
python build_dataset.py --config configs/api_config.json --all
```

### 运行单个步骤
```bash
# Step 1.1: 生成SA2VA Prompts
python build_dataset.py --config configs/api_config.json --step 1.1

# Step 1.2: SA2VA检测Bbox
python build_dataset.py --config configs/api_config.json --step 1.2 \
    --batch_size 8

# Step 2: 生成VQA问题
python build_dataset.py --config configs/api_config.json --step 2

# Step 3: 计算Q-Score
python build_dataset.py --config configs/api_config.json --step 3 \
    --qscore_model qwen25-7b-fine \
    --qscore_batch_size 4
```

### 强制重新处理
```bash
python build_dataset.py --config configs/api_config.json --all --force
```

## 各步骤详情

### Step 1.1: step1_generate_sa2va_prompts.py
**功能**: 使用VLM生成SA2VA prompts

**实现**:
- 继承自 `BasePromptGenerator`，支持全局batch推理
- 使用VLM对比原图和退化图，生成针对原图的referring expression
- **关键策略**: Anchor to Original Image（描述原图中目标物体的视觉特征）

**输入**:
- `metadata.json` 中的 `original_image`, `degraded_image`, `instruction_used`

**输出**:
- `sa2va_prompts.json`: `{plan_id: {"sa2va_prompt": str, ...}}`

**依赖**:
- Chat后端（VLM）：根据 `api_config.json` 配置

**批量推理**:
- 自动收集所有待处理任务
- 单次全局batch调用VLM
- 错误自动重试（下次运行时）

### Step 1.2: step2_fill_bbox.py
**功能**: 使用SA2VA模型检测bbox并保存可视化

**实现流程**:
1. 读取 `sa2va_prompts.json`
2. 批量调用SA2VA模型在**原图**上检测（生成mask）
3. 从mask提取bbox（原图坐标系）
4. 映射bbox到**退化图坐标系**（处理尺寸不一致）
5. 保存全局对比可视化图（原图和退化图并排，绘制bbox）
6. 填充到 `metadata.json` 的 `eval_gt.task_3_evaluate.bbox`

**输入**:
- `sa2va_prompts.json`
- `metadata.json`

**输出**:
- `eval_gt.task_3_evaluate.bbox = [x1, y1, x2, y2]` (退化图坐标)
- `sa2va_bbox_compare/{plan_id}_0_bbox_compare.jpg` (可视化对比图)

**依赖**:
- SA2VA模型：默认 `/mnt/shared-storage-gpfs2/.../Sa2VA-InternVL3-8B`
- GPU显存：约16GB

**批量推理**:
- 按文件夹分组处理
- 每个文件夹内部使用batch推理（默认batch_size=8）

**可视化格式**:
- 左侧：原图 + 绿色bbox
- 右侧：退化图 + 红色bbox
- 分辨率：自动缩放到1200px宽度内

### Step 2: step3_fill_vqa.py
**功能**: 生成VQA问题（Logic-Break MCQ）

**实现**:
- 继承自 `BasePromptGenerator`，支持全局batch推理
- 使用VLM分析原图和退化图的逻辑断裂点
- 生成包含推理链的复杂问题

**输入**:
- `metadata.json` 中的 `target_description`, `original_value`, `instruction_used`

**输出**:
- `vqa_questions.json`: 中间结果
- `eval_gt.task_3_evaluate.vqa_questions`: 最终合并到metadata

**输出格式**:
```json
[{
  "question": "Based STRICTLY on the provided visual evidence, ...",
  "options": {
    "A": "Correct answer (from original)",
    "B": "Plausible misconception (from degraded)",
    "C": "Alternative misconception",
    "D": "The provided image data is insufficient to draw a conclusion"
  },
  "correct_option_key": "A",
  "reasoning_chain": {
    "img1_logic": "How Img1 leads to A",
    "img2_failure": "Why Img2 fails",
    "trap_type": "Missing Key | Semantic Contradiction | Visual Ambiguity"
  }
}]
```

**依赖**:
- Chat后端（VLM）

**批量推理**:
- 全局batch推理
- 自动JSON解析和校验

### Step 3: step4_fill_qscore.py
**功能**: 计算质量分数（对比原图和退化图）

**实现**:
1. 收集所有待处理任务
2. 批量计算两个维度的分数：
   - `score_obj`: 客观质量（科学严谨性、完整性）
   - `score_sub`: 主观质量（清晰度、美观度）
3. 批量写入metadata

**输入**:
- `metadata.json` 中的 `original_image`, `degraded_image`

**输出**:
- `eval_gt.task_3_evaluate.score = [obj_score, sub_score]` (1.0-5.0范围)

**依赖**:
- QScore模型（可选）：
  - `qwen25-7b-fine` (默认)
  - `qwen3-8b-fine`
  - `internvl3-5-fine`
- GPU显存：约16-24GB（取决于模型）

**批量推理**:
- 全局收集任务
- 按batch_size分批计算（默认4）
- 批量写入文件

## 模型配置

### SA2VA模型
- **默认路径**: `/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--ByteDance--Sa2VA-InternVL3-8B`
- **显存需求**: ~16GB
- **用途**: 目标分割和bbox提取

### Chat后端（VLM）
根据 `configs/api_config.json` 自动选择：
- **API模式**: 调用远程API（Gemini, Qwen, OpenAI等）
- **Local模式**: 本地部署模型
- **用途**: 生成SA2VA prompts和VQA问题

### QScore模型
可用模型（在 `step4_fill_qscore.py` 中定义）：
```python
DEFAULT_MODEL_PATHS = {
    "qwen25-7b-fine": "/path/to/checkpoint-354",
    "qwen3-8b-fine": "/path/to/checkpoint-474",
    "internvl3-5-fine": "/path/to/InternVL3.5-8B-hf",
}
```

## 性能优化

### Batch推理效率
| 步骤 | 单个推理 | Batch推理 (N=100) | 加速比 |
|------|---------|------------------|--------|
| Step 1.1 (SA2VA Prompts) | ~60s | ~15s | 4x |
| Step 1.2 (SA2VA Bbox) | ~40s | ~12s | 3.3x |
| Step 2 (VQA) | ~80s | ~20s | 4x |
| Step 3 (Q-Score) | ~30s | ~10s | 3x |

### Batch Size建议
- **SA2VA Prompts**: 自动全局batch（无需配置）
- **SA2VA Bbox**: 8-16（取决于显存）
- **VQA**: 自动全局batch
- **Q-Score**: 4-8（取决于模型大小）

## 断点续跑机制

### Step 1.1 & Step 2
- 使用 `BasePromptGenerator` 的内置机制
- 检查输出文件（`sa2va_prompts.json`, `vqa_questions.json`）中的每个plan_id
- 如果存在且无error字段，则跳过
- 如果存在但有error字段，自动重试

### Step 1.2
- 检查 `metadata.json` 中的 `eval_gt.task_3_evaluate.bbox`
- 存在则跳过该文件夹

### Step 3
- 检查 `metadata.json` 中的 `eval_gt.task_3_evaluate.score`
- 存在则跳过该记录

### 强制重新处理
使用 `--force` 参数跳过所有检查：
```bash
python build_dataset.py --config configs/api_config.json --all --force
```

## 完整工作流示例

```bash
# 1. 运行退化流程
cd /mnt/shared-storage-user/liwenzhe/SCI-QEdit/src
python main_degrade.py --step 0 --config configs/api_config.json
python main_degrade.py --step 1 --config configs/api_config.json
python main_degrade.py --step 2 --config configs/api_config.json
python main_degrade.py --step 3 --config configs/api_config.json

# 2. 构建数据集（填充 eval_gt）
python build_dataset.py --config configs/api_config.json --all \
    --sa2va_model /mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--ByteDance--Sa2VA-InternVL3-8B \
    --qscore_model qwen25-7b-fine \
    --batch_size 8 \
    --qscore_batch_size 4

# 3. 检查输出
ls /path/to/degraded_root/<img_id>/
# 应该看到：
# - metadata.json (包含完整的eval_gt)
# - sa2va_prompts.json
# - vqa_questions.json
# - sa2va_bbox_compare/ (可视化图片)

# 4. 运行进化流程
python main_improve.py --step 0 --config configs/api_config.json
python main_improve.py --step 1 --config configs/api_config.json
python main_improve.py --step 2 --config configs/eval.json
```

## 故障排查

### 问题1: SA2VA模型加载失败
```
❌ SA2VA模型加载失败: ...
```
**解决方案**:
- 检查模型路径是否正确
- 检查GPU显存是否充足（至少16GB）
- 使用 `--sa2va_model` 指定其他路径

### 问题2: Chat后端调用失败
```
❌ Global Batch Inference Failed: ...
```
**解决方案**:
- 检查 `api_config.json` 中的API配置
- 确认API密钥有效且有余额
- 检查网络连接
- 尝试减少并发数量

### 问题3: QScore计算失败
```
⚠️ Error computing score for ...
```
**解决方案**:
- 检查模型路径是否存在
- 尝试切换其他QScore模型：`--qscore_model qwen3-8b-fine`
- 检查原图和退化图路径是否正确
- 减少batch_size：`--qscore_batch_size 2`

### 问题4: 跳过所有样本
```
✅ 无需处理的任务
```
**可能原因**:
- 已经处理过，使用 `--force` 强制重新处理
- 检查 metadata.json 中 eval_gt 结构是否正确
- 检查 degrade 是否成功生成数据

### 问题5: 可视化图片不清晰
**调整方案**:
- 修改 `step2_fill_bbox.py` 中的 `max_display_width = 1200` 为更大值
- 修改 `canvas.save(path, quality=90)` 为 `quality=95`

### 问题6: 显存不足
```
torch.cuda.OutOfMemoryError: ...
```
**解决方案**:
- 减少batch_size：
  - SA2VA: `--batch_size 4`
  - Q-Score: `--qscore_batch_size 2`
- 使用更小的模型（Q-Score）
- 清理GPU缓存：`torch.cuda.empty_cache()`

## 注意事项

1. **必须先完成 degrade 流程**：本模块依赖 degrade 生成的 metadata.json

2. **保持 eval_gt 结构不变**：当前结构已手动调整，脚本只填充 None 字段

3. **步骤顺序**：必须按 1.1 → 1.2 → 2 → 3 顺序执行（Step 1.2 依赖 Step 1.1 的输出）

4. **可视化存储**: SA2VA可视化图片会占用一定磁盘空间，可定期清理

5. **Batch推理内存**: 大batch可能导致内存不足，建议根据硬件调整

6. **API费用**: Step 1.1 和 Step 2 如果使用API模式，会产生API调用费用

## 输出文件说明

每个图像文件夹（`/path/to/degraded_root/<img_id>/`）包含：

```
<img_id>/
├── metadata.json              # 主数据文件（包含完整eval_gt）
├── sa2va_prompts.json         # SA2VA prompts（Step 1.1输出）
├── vqa_questions.json         # VQA问题（Step 2中间输出）
├── sa2va_bbox_compare/        # 可视化对比图（Step 1.2输出）
│   ├── <plan_id>_0_bbox_compare.jpg
│   └── ...
└── <plan_id>.png              # 退化图像（degrade输出）
```

## 性能监控

使用 `tqdm` 进度条实时监控：
- Step 1.1: 显示全局推理进度
- Step 1.2: 显示文件夹处理和batch推理进度
- Step 2: 显示全局推理和合并进度
- Step 3: 显示batch推理和文件写入进度

## 扩展性

### 添加新的评估指标
1. 在 `dataset_builder/` 下创建 `step<N>_fill_<metric>.py`
2. 实现数据收集、批量计算、结果保存逻辑
3. 在 `build_dataset.py` 中注册新步骤
4. 更新 `eval_gt.task_3_evaluate` 结构

### 自定义VQA问题模板
修改 `step3_fill_vqa.py` 中的 `PROMPT_TEMPLATE` 变量

### 更换SA2VA模型
使用 `--sa2va_model` 参数指定其他兼容的目标检测模型

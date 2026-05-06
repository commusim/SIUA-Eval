# Dataset Builder 快速使用指南

## 一键运行完整流程

```bash
cd /mnt/shared-storage-user/liwenzhe/SCI-QEdit/src

# 运行完整流程（推荐）
python build_dataset.py --config configs/api_config.json --all
```

## 分步运行

```bash
# Step 1.1: 生成SA2VA Prompts（VLM对比）
python build_dataset.py --config configs/api_config.json --step 1.1

# Step 1.2: SA2VA检测Bbox + 可视化
python build_dataset.py --config configs/api_config.json --step 1.2

# Step 2: 生成VQA问题
python build_dataset.py --config configs/api_config.json --step 2

# Step 3: 计算Q-Score
python build_dataset.py --config configs/api_config.json --step 3
```

## 自定义配置

```bash
python build_dataset.py --config configs/api_config.json --all \
    --sa2va_model /path/to/sa2va/model \
    --qscore_model qwen25-7b-fine \
    --batch_size 8 \
    --qscore_batch_size 4 \
    --force  # 强制重新处理
```

## 输出文件

每个图像文件夹会生成：
- ✅ `metadata.json` - 包含完整的 `eval_gt.task_3_evaluate`
- ✅ `sa2va_prompts.json` - SA2VA prompts
- ✅ `vqa_questions.json` - VQA问题
- ✅ `sa2va_bbox_compare/` - 可视化对比图

## eval_gt 最终结构

```json
{
  "eval_gt": {
    "task_3_evaluate": {
      "bbox": [x1, y1, x2, y2],           // Step 1.2 填充
      "vqa_questions": [{...}],            // Step 2 填充
      "score": [obj_score, sub_score]      // Step 3 填充
    }
  }
}
```

## 常见问题

### Q: 跳过了所有任务？
A: 使用 `--force` 参数强制重新处理

### Q: 显存不足？
A: 减少batch size：`--batch_size 4 --qscore_batch_size 2`

### Q: API调用失败？
A: 检查 `configs/api_config.json` 中的API配置

## 性能参考

100个样本的处理时间（batch模式）：
- Step 1.1: ~15秒（VLM）
- Step 1.2: ~12秒（SA2VA）
- Step 2: ~20秒（VLM）
- Step 3: ~10秒（QScorer）
- **总计**: ~60秒

对比单个推理模式：加速约3-4倍 🚀

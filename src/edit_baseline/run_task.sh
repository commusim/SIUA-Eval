#!/bin/bash
# SCI-QEdit Edit Baseline 任务执行脚本
# 用法: bash run_task.sh <模型索引>
#       bash run_task.sh        （不加参数则列出所有可用配置）
conda activate llama-factory
cd /mnt/shared-storage-user/liwenzhe/SCI-QEdit/src/edit_baseline
# ==================== 公共路径 ====================
DEGRADED_ROOT="/mnt/shared-storage-user/liwenzhe/SCI-QEdit/outputs/benchmark_annotated"
IMPROVE_ROOT="/mnt/shared-storage-user/liwenzhe/SCI-QEdit/outputs/benchmark_annotated_improved"
MODEL_ROOT="/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/"
# VL_MODEL="gpt-5.4"   # Agent 1 使用的 VL 模型（用于定位 pred 指令文件）
VL_MODEL="qwen3.6-plus"
# ==================== 模型配置表 ====================
# 格式: "索引|Runner名|MODEL_KEY|EDIT_MODEL名|INSTRUCTION_SOURCE|ADVANCED_ONLY"
CONFIGS=(
    "1|omnigen2|models--OmniGen2--OmniGen2|omnigen2|gt|true"
    "2|omnigen2|models--OmniGen2--OmniGen2|omnigen2|pred|false"
    "3|unipic3|models--Skywork--Unipic3|unipic3|gt|true"
    "4|unipic3|models--Skywork--Unipic3|unipic3|pred|false"
    "5|qwen_edit|models--Qwen-Qwen-Image-Edit-2511|qwen-edit|gt|true"
    "6|qwen_edit|models--Qwen-Qwen-Image-Edit-2511|qwen-edit|pred|false"
    "7|flux2|models--black-forest-labs--FLUX.2-dev|flux2-dev|gt|true"
    "8|flux2|models--black-forest-labs--FLUX.2-dev|flux2-dev|pred|false"
    "9|step1x|models--stepfun-ai--Step1X-Edit-v1p2|step1x-edit|gt|true"
    "10|step1x|models--stepfun-ai--Step1X-Edit-v1p2|step1x-edit|pred|false"
)

# 推理参数（所有模型共用）
STEPS=50
SEED=42
FORCE=false

# ==================== 列出配置 ====================
list_configs() {
    echo ""
    echo "可用配置："
    printf "  %-4s %-12s %-12s %-10s %-10s\n" "索引" "Runner" "编辑模型" "指令来源" "Advanced"
    echo "  -------------------------------------------------------"
    for cfg in "${CONFIGS[@]}"; do
        IFS='|' read -r idx runner _ edit_model src adv <<< "$cfg"
        printf "  %-4s %-12s %-12s %-10s %-10s\n" "$idx" "$runner" "$edit_model" "$src" "$adv"
    done
    echo ""
    echo "用法: bash run_task.sh <索引>"
    echo ""
}

# ==================== 无参数时列出并退出 ====================
if [ -z "$1" ]; then
    list_configs
    exit 0
fi

# ==================== 查找配置 ====================
TARGET_IDX="$1"
MATCHED=""
for cfg in "${CONFIGS[@]}"; do
    IFS='|' read -r idx _ _ _ _ _ <<< "$cfg"
    if [ "$idx" = "$TARGET_IDX" ]; then
        MATCHED="$cfg"
        break
    fi
done

if [ -z "$MATCHED" ]; then
    echo "❌ 未找到索引 $TARGET_IDX 对应的配置"
    list_configs
    exit 1
fi

# ==================== 解析配置 ====================
IFS='|' read -r IDX RUNNER MODEL_KEY EDIT_MODEL INSTRUCTION_SOURCE ADVANCED_ONLY <<< "$MATCHED"
MODEL_PATH="${MODEL_ROOT}${MODEL_KEY}"

# ==================== 构造参数 ====================
EXTRA_ARGS="--advanced-only"
[ "$ADVANCED_ONLY" = true ] && EXTRA_ARGS="$EXTRA_ARGS --advanced-only"
[ "$FORCE" = true ]         && EXTRA_ARGS="$EXTRA_ARGS --force"

if [ "$INSTRUCTION_SOURCE" = "gt" ]; then
    OUT_DIR="${IMPROVE_ROOT}/gt/${EDIT_MODEL}"
else
    OUT_DIR="${IMPROVE_ROOT}/${VL_MODEL}/${EDIT_MODEL}"
fi

# ==================== 运行 ====================
echo "=========================================="
echo "  SCI-QEdit Edit Baseline  [配置 #${IDX}]"
echo "=========================================="
echo "  Runner     : $RUNNER"
echo "  模型路径   : $MODEL_PATH"
echo "  指令来源   : $INSTRUCTION_SOURCE"
echo "  输出目录   : $OUT_DIR"
echo "  步数/种子  : steps=$STEPS  seed=$SEED"
[ "$ADVANCED_ONLY" = true ] && echo "  ⚠ 仅处理 advanced_* 分组"
echo ""

python run_sci_edit_task.py \
    --runner "$RUNNER" \
    --model-path "$MODEL_PATH" \
    --degraded-root "$DEGRADED_ROOT" \
    --improve-root "$IMPROVE_ROOT" \
    --vl-model "$VL_MODEL" \
    --edit-model "$EDIT_MODEL" \
    --instruction-source "$INSTRUCTION_SOURCE" \
    --steps $STEPS \
    --seed $SEED \
    $EXTRA_ARGS

echo ""
echo "=========================================="
echo "  任务完成！输出目录: $OUT_DIR"
echo "=========================================="
echo ""
echo "下一步 - 运行 Agent 3 评估："
EVAL_ARGS="--agent 3 --config configs/benchmark_annotated.json --eval-tasks task3"
[ "$ADVANCED_ONLY" = true ] && EVAL_ARGS="$EVAL_ARGS --advanced-only"
echo "  cd /mnt/shared-storage-user/liwenzhe/SCI-QEdit/src"
echo "  python main_improve.py $EVAL_ARGS"
echo ""

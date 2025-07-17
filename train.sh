#!/bin/bash

# --- 用户需要配置的变量 ---
# 请将 'path/to/your/data/root' 替换为你的特征文件所在的根目录
# 例如：/home/user/data/tcga_lung_features
DATA_ROOT_DIR='/data/wsi/TCTGC50k-features/gigapath-coarse' 

# 请将 'path/to/your/results' 替换为你希望保存模型和日志的目录
# 例如：/home/user/clam_results
RESULTS_DIR='/home/25_niezhengxin/workplace/CLAM/results'

# 实验代码/名称，用于创建结果子文件夹
EXP_CODE='clam_mb_baseline'

# --- 固定的模型和训练参数 (根据你的指令) ---
MODEL_TYPE='clam_mb'
TASK_NAME='task_gc_subtyping'
BAG_LOSS='ce'
INST_LOSS='ce'

LEARNING_RATE=2e-4
DROPOUT_RATE=0.25
EMBED_DIM=1536
K_SAMPLE=10

# --- 执行训练命令 ---
# 注意：官方的 CLAM 仓库可能使用不同的参数名，
# 例如 --results_dir 而不是 --data_root_dir 的一部分
# 我将基于最常见的参数名来构建命令。
# 请根据官方 main.py 的 argparse 部分进行微调。

# 创建结果目录，如果它不存在的话
mkdir -p $RESULTS_DIR

echo "Starting CLAM training..."
echo "Task: $TASK_NAME"
echo "Model: $MODEL_TYPE"
echo "Data Root: $DATA_ROOT_DIR"
echo "Results will be saved in: $RESULTS_DIR/$EXP_CODE"

python main.py \
    --task $TASK_NAME \
    --exp_code $EXP_CODE \
    --model_type $MODEL_TYPE \
    --k $K_SAMPLE \
    --k_start 4 \
    --bag_loss $BAG_LOSS \
    --inst_loss $INST_LOSS \
    --lr $LEARNING_RATE \
    --drop_out $DROPOUT_RATE \
    --embed_dim $EMBED_DIM \
    --data_root_dir $DATA_ROOT_DIR \
    --results_dir $RESULTS_DIR \
    --log_data \
    --subtyping \
    --early_stopping \
    --weighted_sample \
    --seed 827

echo "Training finished."
#!/bin/bash
#
# 多GPU特征提取脚本 (修复版)
#
# 使用方法:
#   ./run_extract_features.sh [GPU_IDS]
#
# 示例:
#   ./run_extract_features.sh 0,1,2,3    # 使用GPU 0,1,2,3
#   ./run_extract_features.sh 0,1        # 使用GPU 0,1
#   ./run_extract_features.sh 2,3        # 使用GPU 2,3
#   ./run_extract_features.sh            # 默认使用GPU 0,1,2,3
#

# ==================== 配置区域 ====================

# 输入路径
DATA_H5_DIR="/data/wsi/BreastCytologyDataset-process/液基"
DATA_SLIDE_DIR="/data/wsi/BreastCytologyDataset/液基"
SLIDE_EXT=".sdpc"

# 模型配置
MODEL_NAME="conch_v1"           # 可选: resnet50_trunc, uni_v1, conch_v1, conch_v1_5
BATCH_SIZE=512
TARGET_PATCH_SIZE=224

# 输出路径
FEAT_DIR="/data/wsi/BreastCytologyDataset-process/液基/${MODEL_NAME}_features"

# 使用ASlide后端 (sdpc格式必须)
USE_ASLIDE="--use_aslide"

# Master端口 (多人使用同一机器时需要不同端口，避免冲突)
MASTER_PORT=29517

# UNI模型会自动从HuggingFace下载 (需要先登录: huggingface-cli login)
# 如果有本地模型，可以设置: export UNI_CKPT_PATH="/path/to/uni/pytorch_model.bin"

# ==================== 运行配置 ====================

# 获取GPU编号参数，默认为0,1,2,3
GPU_IDS=${1:-"0,1,2,3"}

# 计算GPU数量
NUM_GPUS=$(echo $GPU_IDS | tr ',' '\n' | wc -l)

echo "=============================================="
echo "多GPU特征提取 (修复版)"
echo "=============================================="
echo "GPU IDs: $GPU_IDS"
echo "GPU数量: $NUM_GPUS"
echo "H5目录: $DATA_H5_DIR"
echo "Slide目录: $DATA_SLIDE_DIR"
echo "特征输出: $FEAT_DIR"
echo "模型: $MODEL_NAME"
echo "Batch Size: $BATCH_SIZE"
echo "Master Port: $MASTER_PORT"
echo "=============================================="

# 设置可见GPU
export CUDA_VISIBLE_DEVICES=$GPU_IDS

# CONCH模型配置: 使用MOC自带的conch模块和checkpoint
export PYTHONPATH="/home/25_niezhengxin/workplace/MOC/models:$PYTHONPATH"
export CONCH_CKPT_PATH="/home/25_niezhengxin/workplace/MOC/models/conch/pytorch_model.bin"

# 设置NCCL环境变量，提高稳定性
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=7200000  # 2小时超时 (毫秒)

# 运行DDP特征提取 (使用修复版脚本)
torchrun --nproc_per_node=$NUM_GPUS \
    --master_port=$MASTER_PORT \
    extract_features_ddp.py \
    --data_h5_dir $DATA_H5_DIR \
    --data_slide_dir $DATA_SLIDE_DIR \
    --slide_ext $SLIDE_EXT \
    --feat_dir $FEAT_DIR \
    --model_name $MODEL_NAME \
    --batch_size $BATCH_SIZE \
    --target_patch_size $TARGET_PATCH_SIZE \
    $USE_ASLIDE

echo "=============================================="
echo "特征提取完成!"
echo "输出目录: $FEAT_DIR"
echo "=============================================="
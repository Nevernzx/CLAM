#!/bin/bash

# --- 用户需要配置的变量 ---

# 1. 存放所有实验结果的根目录
#    这应该和你训练时设置的 --results_dir 相同。
RESULTS_BASE_DIR='results'

# 2. 存放特征数据的根目录
#    这应该和你训练时设置的 --data_root_dir 相同。
DATA_ROOT_DIR='/data/wsi/TCTGC50k-features/gigapath-coarse'

# 3. 待评估的模型所在的实验代码 (源)
#    这个名字通常对应于一个包含多个交叉验证折 (fold_0, fold_1, ...) 结果的文件夹。
#    根据你的命令，你的结构可能是 results/task_2_tumor_subtyping_CLAM_50_s1/
MODELS_EXP_CODE='clam_mb_baseline_s827'

# 4. 保存汇总结果的实验代码 (目标)
#    评估脚本会把所有折的结果汇总，并保存到这个新的实验文件夹下。
SAVE_EXP_CODE='clam_mb_baseline'


# --- 固定的模型和任务参数 (根据你的指令) ---
TASK_NAME='task_gc_subtyping'
MODEL_TYPE='clam_mb'
EMBED_DIM=1536
TOTAL_FOLDS=5 # k=10


# --- 执行评估命令 ---

echo "Starting evaluation..."
echo "Source experiment code (models): $MODELS_EXP_CODE"
echo "Target experiment code (summary): $SAVE_EXP_CODE"
echo "Task: $TASK_NAME"
echo "Model: $MODEL_TYPE"

# 注意：官方的 eval.py 可能会有不同的参数名，
# 例如 --source_dir 来代替 --models_exp_code 和 --results_dir 的组合。
# 请根据官方 eval.py 的 argparse 定义进行微调。

python eval.py \
    --k $TOTAL_FOLDS \
    --models_exp_code $MODELS_EXP_CODE \
    --save_exp_code $SAVE_EXP_CODE \
    --task $TASK_NAME \
    --model_type $MODEL_TYPE \
    --results_dir $RESULTS_BASE_DIR \
    --data_root_dir $DATA_ROOT_DIR \
    --embed_dim $EMBED_DIM

echo "Evaluation finished."
echo "Summary results saved in: $RESULTS_BASE_DIR/$SAVE_EXP_CODE"
"""
生成液基 WSI 二分类标签文件
恶性 (label=1): 浸润性癌(1开头), 原位癌(2开头)
良性 (label=0): 良性病变(5开头)
"""

import pandas as pd
import os
from pathlib import Path

# 配置路径
EXCEL_PATH = "/data/wsi/BreastCytologyDataset/label/张彦祺扫描乳腺病例列表.xlsx"
WSI_DIR = "/data/wsi/BreastCytologyDataset/液基/所有液基"
OUTPUT_DIR = "/data/wsi/BreastCytologyDataset-process/液基"

def parse_label(diagnosis):
    """
    将病理诊断转换为二分类标签
    返回: 1=恶性, 0=良性, None=排除
    """
    if pd.isna(diagnosis):
        return None

    diag = str(diagnosis).strip()

    # 恶性: 1开头 (浸润性癌) 或 2开头 (原位癌)，包括带问号的
    if diag.startswith('1'):
        return 1
    if diag.startswith('2'):
        return 1

    # 良性: 5开头，包括带问号的
    if diag.startswith('5'):
        return 0

    # 细胞学报炎症 -> 良性
    if '细胞学报' in diag and '炎症' in diag:
        return 0

    # 其他情况排除 (0=不确定, 3=不典型增生, 4=交界性, 6/7/9=其他恶性)
    return None


def main():
    # 读取 Excel
    df = pd.read_excel(EXCEL_PATH)

    # 获取病理诊断列名
    label_col = [c for c in df.columns if isinstance(c, str) and '病理诊断' in c][0]

    # 筛选液基已扫的数据，构建细胞学号->标签的映射
    # 包括"是"和"两张"
    df_yj = df[df['液基是否扫'].isin(['是', '两张'])].copy()
    print(f"Excel 液基已扫数据: {len(df_yj)} 条")

    # 构建细胞学号到诊断的映射
    id_to_diagnosis = {}
    for _, row in df_yj.iterrows():
        sid = str(row['细胞学号']).strip()
        id_to_diagnosis[sid] = row[label_col]

    # 获取实际存在的 WSI 文件
    wsi_files = list(Path(WSI_DIR).glob('*.sdpc'))
    print(f"WSI 文件数量: {len(wsi_files)}")

    # 生成标签
    results = []
    stats = {'malignant': 0, 'benign': 0, 'excluded': 0, 'not_found': 0}

    for wsi_path in wsi_files:
        # 获取文件名（去掉扩展名和尾部空格）
        slide_id = wsi_path.stem.strip()

        # 尝试匹配细胞学号
        # 1. 直接匹配
        # 2. 去掉后缀如 "-2", "(第二张)" 等
        base_id = slide_id
        if slide_id not in id_to_diagnosis:
            # 尝试去掉 "-2" 后缀
            if '-2' in slide_id:
                base_id = slide_id.split('-2')[0]
            # 尝试去掉 "(第二张)" 等后缀
            elif '(' in slide_id:
                base_id = slide_id.split('(')[0]

        # 查找诊断
        diagnosis = id_to_diagnosis.get(slide_id) or id_to_diagnosis.get(base_id)

        if diagnosis is None:
            stats['not_found'] += 1
            print(f"  未找到标签: {slide_id}")
            continue

        # 解析标签
        label = parse_label(diagnosis)
        if label is None:
            stats['excluded'] += 1
            continue

        if label == 1:
            stats['malignant'] += 1
        else:
            stats['benign'] += 1

        results.append({
            'slide_id': slide_id,
            'label': label,
            'diagnosis': diagnosis
        })

    # 创建 DataFrame
    df_labels = pd.DataFrame(results)

    # 保存 CSV
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 完整版（包含诊断信息）
    full_path = os.path.join(OUTPUT_DIR, 'labels_full.csv')
    df_labels.to_csv(full_path, index=False, encoding='utf-8-sig')

    # 简洁版（slide_path 和 label，用于训练）
    # 格式: slide_path,label
    FEATURE_DIR = "/data/wsi/BreastCytologyDataset-process/液基/uni_v1_features/pt_files"
    df_labels['slide_path'] = df_labels['slide_id'].apply(lambda x: f"{FEATURE_DIR}/{x}.pt")
    simple_path = os.path.join(OUTPUT_DIR, 'labels.csv')
    df_labels[['slide_path', 'label']].to_csv(simple_path, index=False)

    # 打印统计
    print("\n" + "="*50)
    print("标签生成完成!")
    print("="*50)
    print(f"恶性 (label=1): {stats['malignant']}")
    print(f"良性 (label=0): {stats['benign']}")
    print(f"排除 (不确定诊断): {stats['excluded']}")
    print(f"未找到标签: {stats['not_found']}")
    print(f"\n总计可用样本: {len(df_labels)}")
    print(f"\n保存路径:")
    print(f"  完整版: {full_path}")
    print(f"  简洁版: {simple_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多GPU并行特征提取 (CLAM风格)

支持多张GPU并行处理不同的切片，大幅提升处理速度。
支持OpenSlide和ASlide两种后端。

使用方法:
    # 使用所有可用GPU (OpenSlide后端)
    python extract_features_fp_multigpu.py \
        --data_h5_dir ./output \
        --data_slide_dir /data/wsi/dataset \
        --feat_dir ./features \
        --slide_ext .svs

    # 使用ASlide后端处理sdpc格式
    python extract_features_fp_multigpu.py \
        --data_h5_dir ./output \
        --data_slide_dir /data/wsi/dataset \
        --feat_dir ./features \
        --slide_ext .sdpc \
        --use_aslide

    # 指定GPU和模型
    python extract_features_fp_multigpu.py \
        --data_h5_dir ./output \
        --data_slide_dir /data/wsi/dataset \
        --feat_dir ./features \
        --slide_ext .sdpc \
        --use_aslide \
        --model_name uni_v1 \
        --gpus 0,1,2,3
"""

import time
import os
import sys
import argparse
from pathlib import Path
import multiprocessing as mp

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.file_utils import save_hdf5
from models import get_encoder


class Whole_Slide_Bag_FP_ASlide(Dataset):
    """基于ASlide的Whole Slide Bag Dataset"""

    def __init__(self, file_path, wsi, img_transforms=None):
        """
        Args:
            file_path: H5文件路径
            wsi: ASlide的Slide对象
            img_transforms: 图像变换
        """
        self.wsi = wsi
        self.roi_transforms = img_transforms
        self.file_path = file_path

        with h5py.File(self.file_path, "r") as f:
            dset = f['coords']
            self.patch_level = f['coords'].attrs['patch_level']
            self.patch_size = f['coords'].attrs['patch_size']
            self.length = len(dset)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as hdf5_file:
            coord = hdf5_file['coords'][idx]

        img = self.wsi.read_region(
            (int(coord[0]), int(coord[1])),
            self.patch_level,
            (self.patch_size, self.patch_size)
        ).convert('RGB')

        if self.roi_transforms:
            img = self.roi_transforms(img)

        return {'img': img, 'coord': coord}


class Whole_Slide_Bag_FP_OpenSlide(Dataset):
    """基于OpenSlide的Whole Slide Bag Dataset"""

    def __init__(self, file_path, wsi, img_transforms=None):
        """
        Args:
            file_path: H5文件路径
            wsi: OpenSlide对象
            img_transforms: 图像变换
        """
        self.wsi = wsi
        self.roi_transforms = img_transforms
        self.file_path = file_path

        with h5py.File(self.file_path, "r") as f:
            dset = f['coords']
            self.patch_level = f['coords'].attrs['patch_level']
            self.patch_size = f['coords'].attrs['patch_size']
            self.length = len(dset)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as hdf5_file:
            coord = hdf5_file['coords'][idx]

        img = self.wsi.read_region(
            (int(coord[0]), int(coord[1])),
            self.patch_level,
            (self.patch_size, self.patch_size)
        ).convert('RGB')

        if self.roi_transforms:
            img = self.roi_transforms(img)

        return {'img': img, 'coord': coord}


def find_slide_file(slide_dir, slide_id, slide_ext):
    """递归查找slide文件"""
    slide_dir = Path(slide_dir)

    # 直接路径
    direct_path = slide_dir / f"{slide_id}{slide_ext}"
    if direct_path.exists():
        return str(direct_path)

    # 递归查找
    for path in slide_dir.rglob(f"{slide_id}{slide_ext}"):
        return str(path)

    # 尝试不同大小写
    for path in slide_dir.rglob(f"{slide_id}{slide_ext.upper()}"):
        return str(path)
    for path in slide_dir.rglob(f"{slide_id}{slide_ext.lower()}"):
        return str(path)

    return None


def process_single_slide(slide_id, args, gpu_id, model, img_transforms, use_aslide):
    """处理单个slide"""
    device = torch.device(f'cuda:{gpu_id}')

    # 查找H5文件
    h5_file_path = os.path.join(args['data_h5_dir'], 'patches', f'{slide_id}.h5')
    if not os.path.exists(h5_file_path):
        h5_file_path = os.path.join(args['data_h5_dir'], f'{slide_id}.h5')
    if not os.path.exists(h5_file_path):
        return (False, slide_id, 'h5 file not found')

    # 查找slide文件
    slide_file_path = find_slide_file(args['data_slide_dir'], slide_id, args['slide_ext'])
    if slide_file_path is None:
        return (False, slide_id, 'slide file not found')

    try:
        time_start = time.time()

        # 根据后端选择打开方式
        if use_aslide:
            from Aslide import Slide
            wsi = Slide(slide_file_path)
            dataset = Whole_Slide_Bag_FP_ASlide(
                file_path=h5_file_path,
                wsi=wsi,
                img_transforms=img_transforms
            )
        else:
            import openslide
            wsi = openslide.OpenSlide(slide_file_path)
            dataset = Whole_Slide_Bag_FP_OpenSlide(
                file_path=h5_file_path,
                wsi=wsi,
                img_transforms=img_transforms
            )

        loader_kwargs = {'num_workers': 4, 'pin_memory': True}
        loader = DataLoader(dataset=dataset, batch_size=args['batch_size'], **loader_kwargs)

        output_path = os.path.join(args['feat_dir'], 'h5_files', f'{slide_id}.h5')

        mode = 'w'
        for data in loader:
            with torch.inference_mode():
                batch = data['img'].to(device, non_blocking=True)
                coords = data['coord'].numpy().astype(np.int32)

                features = model(batch)
                features = features.cpu().numpy().astype(np.float32)

                asset_dict = {'features': features, 'coords': coords}
                save_hdf5(output_path, asset_dict, attr_dict=None, mode=mode)
                mode = 'a'

        # 保存为pt文件
        with h5py.File(output_path, "r") as file:
            features = torch.from_numpy(file['features'][:])

        torch.save(features, os.path.join(args['feat_dir'], 'pt_files', f'{slide_id}.pt'))

        # 关闭WSI
        if use_aslide:
            wsi.close()
        else:
            wsi.close()

        time_elapsed = time.time() - time_start
        return (True, slide_id, f'{time_elapsed:.2f}s, {len(dataset)} patches')

    except Exception as e:
        import traceback
        return (False, slide_id, f'{str(e)}\n{traceback.format_exc()}')


def gpu_worker(gpu_id, task_queue, result_queue, args, model_name, target_patch_size, use_aslide):
    """GPU工作进程"""
    device = torch.device(f'cuda:{gpu_id}')
    print(f'[GPU {gpu_id}] Initializing...')

    # 如果使用ASlide，添加路径
    if use_aslide:
        aslide_path = os.path.join(os.path.dirname(__file__), '..', 'ASlide-main')
        if os.path.exists(aslide_path):
            sys.path.insert(0, aslide_path)

    # 加载模型到指定GPU
    model, img_transforms = get_encoder(model_name, target_img_size=target_patch_size)
    model = model.eval().to(device)
    print(f'[GPU {gpu_id}] Model loaded: {model_name}')

    while True:
        task = task_queue.get()
        if task is None:  # 结束信号
            break

        slide_id = task
        result = process_single_slide(slide_id, args, gpu_id, model, img_transforms, use_aslide)
        result_queue.put(result)


def main():
    parser = argparse.ArgumentParser(description='Multi-GPU Feature Extraction (CLAM-style)')

    parser.add_argument('--data_h5_dir', type=str, required=True,
                        help='Directory containing h5 files (with patches/ subdirectory)')
    parser.add_argument('--data_slide_dir', type=str, required=True,
                        help='Directory containing slide files')
    parser.add_argument('--slide_ext', type=str, default='.svs',
                        help='Slide file extension (default: .svs)')
    parser.add_argument('--csv_path', type=str, default=None,
                        help='CSV file with slide_id column (optional)')
    parser.add_argument('--feat_dir', type=str, required=True,
                        help='Directory to save features')
    parser.add_argument('--model_name', type=str, default='resnet50_trunc',
                        choices=['resnet50_trunc', 'uni_v1', 'conch_v1', 'conch_v1_5'],
                        help='Encoder model name')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='Batch size per GPU (default: 512)')
    parser.add_argument('--target_patch_size', type=int, default=224,
                        help='Target patch size for model input')
    parser.add_argument('--gpus', type=str, default=None,
                        help='Comma-separated GPU IDs (e.g., "0,1,2,3"). Default: all available')
    parser.add_argument('--no_auto_skip', action='store_true',
                        help='Do not skip already processed slides')
    parser.add_argument('--use_aslide', action='store_true',
                        help='Use ASlide backend (for sdpc format)')

    args = parser.parse_args()

    # 确定使用的GPU
    if args.gpus:
        gpu_ids = [int(x) for x in args.gpus.split(',')]
    else:
        gpu_ids = list(range(torch.cuda.device_count()))

    num_gpus = len(gpu_ids)

    if num_gpus == 0:
        print('Error: No GPU available!')
        return

    print('=' * 60)
    print('Multi-GPU CLAM Feature Extractor')
    print('=' * 60)
    print(f'GPUs: {gpu_ids} ({num_gpus} GPUs)')
    print(f'H5 directory: {args.data_h5_dir}')
    print(f'Slide directory: {args.data_slide_dir}')
    print(f'Slide extension: {args.slide_ext}')
    print(f'Feature directory: {args.feat_dir}')
    print(f'Model: {args.model_name}')
    print(f'Batch size per GPU: {args.batch_size}')
    print(f'Backend: {"ASlide" if args.use_aslide else "OpenSlide"}')
    print('=' * 60)

    # 创建输出目录
    os.makedirs(args.feat_dir, exist_ok=True)
    os.makedirs(os.path.join(args.feat_dir, 'pt_files'), exist_ok=True)
    os.makedirs(os.path.join(args.feat_dir, 'h5_files'), exist_ok=True)

    # 获取已处理的文件
    dest_files = set(os.listdir(os.path.join(args.feat_dir, 'pt_files')))

    # 获取slide列表
    if args.csv_path and os.path.exists(args.csv_path):
        df = pd.read_csv(args.csv_path)
        slide_ids = [str(s).replace(args.slide_ext, '') for s in df['slide_id'].tolist()]
        print(f'Loaded {len(slide_ids)} slides from CSV')
    else:
        # 自动从h5文件获取slide列表
        h5_dir = os.path.join(args.data_h5_dir, 'patches')
        if not os.path.exists(h5_dir):
            h5_dir = args.data_h5_dir
        h5_files = list(Path(h5_dir).glob('*.h5'))
        slide_ids = [f.stem for f in h5_files]
        print(f'Auto-detected {len(slide_ids)} slides from h5 files')

    # 过滤已处理的slide
    if not args.no_auto_skip:
        original_count = len(slide_ids)
        slide_ids = [s for s in slide_ids if f'{s}.pt' not in dest_files]
        skipped = original_count - len(slide_ids)
        print(f'Skipped {skipped} already processed slides')
        print(f'Slides to process: {len(slide_ids)}')

    if not slide_ids:
        print('No slides to process!')
        return

    # 准备共享参数
    shared_args = {
        'data_h5_dir': args.data_h5_dir,
        'data_slide_dir': args.data_slide_dir,
        'slide_ext': args.slide_ext,
        'feat_dir': args.feat_dir,
        'batch_size': args.batch_size,
    }

    # 创建任务队列和结果队列
    task_queue = mp.Queue()
    result_queue = mp.Queue()

    # 启动GPU工作进程
    workers = []
    for gpu_id in gpu_ids:
        p = mp.Process(
            target=gpu_worker,
            args=(gpu_id, task_queue, result_queue, shared_args,
                  args.model_name, args.target_patch_size, args.use_aslide)
        )
        p.start()
        workers.append(p)

    # 等待所有worker初始化
    print('Waiting for workers to initialize...')
    time.sleep(10)

    # 添加任务到队列
    for slide_id in slide_ids:
        task_queue.put(slide_id)

    # 添加结束信号
    for _ in workers:
        task_queue.put(None)

    # 收集结果
    success_count = 0
    fail_count = 0
    pbar = tqdm(total=len(slide_ids), desc="Processing")

    completed = 0
    while completed < len(slide_ids):
        result = result_queue.get()
        success, slide_id, msg = result

        if success:
            success_count += 1
            pbar.set_postfix_str(f'{slide_id}: {msg}')
        else:
            fail_count += 1
            tqdm.write(f'[FAILED] {slide_id}: {msg}')

        completed += 1
        pbar.update(1)

    pbar.close()

    # 等待所有worker结束
    for p in workers:
        p.join()

    print('\n' + '=' * 60)
    print('Feature extraction complete!')
    print(f'  Total: {len(slide_ids)}')
    print(f'  Success: {success_count}')
    print(f'  Failed: {fail_count}')
    print('=' * 60)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()

"""
多GPU DDP特征提取 (支持OpenSlide和ASlide) - 修复版v2

修复内容:
1. 完全移除DDP同步，每个GPU独立运行，不会互相等待
2. 优化任务分配，先过滤已完成的再分配，确保负载均衡
3. 添加 --force 选项强制重新提取
4. 支持单GPU直接运行

使用方法:
    # 多GPU运行
    torchrun --nproc_per_node=4 extract_features_ddp_fixed.py \
        --data_h5_dir /data/wsi/BreastCytologyDataset-process/液基 \
        --data_slide_dir /data/wsi/BreastCytologyDataset/液基 \
        --feat_dir /data/wsi/BreastCytologyDataset-process/液基/features \
        --slide_ext .sdpc \
        --use_aslide \
        --model_name uni_v1

    # 强制重新提取所有特征
    torchrun --nproc_per_node=4 extract_features_ddp_fixed.py \
        ... --force

    # 单GPU直接运行 (不需要torchrun)
    python extract_features_ddp_fixed.py \
        ... 
"""

import time
import os
import sys
import argparse
import datetime
from pathlib import Path

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import h5py
from tqdm import tqdm

import numpy as np

from utils.file_utils import save_hdf5
from dataset_modules.dataset_h5 import Dataset_All_Bags, Whole_Slide_Bag_FP
from models import get_encoder

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


class Whole_Slide_Bag_FP_ASlide(Dataset):
    """基于ASlide的Whole Slide Bag Dataset"""

    def __init__(self, file_path, wsi, img_transforms=None):
        self.wsi = wsi
        self.roi_transforms = img_transforms
        self.file_path = file_path

        with h5py.File(self.file_path, "r") as f:
            dset = f['coords']
            self.patch_level = f['coords'].attrs['patch_level']
            self.patch_size = f['coords'].attrs['patch_size']
            self.length = len(dset)

        # 获取WSI尺寸信息用于边界检查
        self.level_dim = wsi.level_dimensions
        self.level_downsamples = self._compute_level_downsamples()

    def _compute_level_downsamples(self):
        """计算每个层级的下采样因子"""
        level_downsamples = []
        dim_0 = self.level_dim[0]
        for dim in self.level_dim:
            downsample = (dim_0[0] / float(dim[0]), dim_0[1] / float(dim[1]))
            level_downsamples.append(downsample)
        return level_downsamples

    def read_region_with_padding(self, location, level, size, padding_color=(255, 255, 255)):
        """读取区域，超出边界部分用指定颜色填充"""
        x, y = location
        width, height = size

        downsample = self.level_downsamples[level]
        level_w, level_h = self.level_dim[level]

        x_at_level = int(x / downsample[0])
        y_at_level = int(y / downsample[1])

        if (x_at_level >= 0 and y_at_level >= 0 and
            x_at_level + width <= level_w and y_at_level + height <= level_h):
            img = self.wsi.read_region(location, level, size)
            return img.convert('RGB')

        read_x = max(0, x_at_level)
        read_y = max(0, y_at_level)
        read_w = min(width, level_w - read_x)
        read_h = min(height, level_h - read_y)

        result = Image.new('RGB', (width, height), padding_color)

        if read_w > 0 and read_h > 0:
            read_location = (int(read_x * downsample[0]), int(read_y * downsample[1]))
            try:
                patch = self.wsi.read_region(read_location, level, (read_w, read_h))
                patch_rgb = patch.convert('RGB')
                paste_x = read_x - x_at_level
                paste_y = read_y - y_at_level
                result.paste(patch_rgb, (paste_x, paste_y))
            except Exception:
                pass

        return result

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as hdf5_file:
            coord = hdf5_file['coords'][idx]

        img = self.read_region_with_padding(
            (int(coord[0]), int(coord[1])),
            self.patch_level,
            (self.patch_size, self.patch_size),
            padding_color=(255, 255, 255)
        )

        if self.roi_transforms:
            img = self.roi_transforms(img)

        return {'img': img, 'coord': coord}


def find_slide_file(slide_dir, slide_id, slide_ext):
    """递归查找slide文件"""
    slide_dir = Path(slide_dir)

    direct_path = slide_dir / f"{slide_id}{slide_ext}"
    if direct_path.exists():
        return str(direct_path)

    for path in slide_dir.rglob(f"{slide_id}{slide_ext}"):
        return str(path)

    for path in slide_dir.rglob(f"{slide_id}{slide_ext.upper()}"):
        return str(path)
    for path in slide_dir.rglob(f"{slide_id}{slide_ext.lower()}"):
        return str(path)

    return None


def get_completed_slides(feat_dir):
    """获取已完成的slide列表"""
    pt_dir = os.path.join(feat_dir, 'pt_files')
    if not os.path.exists(pt_dir):
        return set()
    completed = set()
    for f in os.listdir(pt_dir):
        if f.endswith('.pt'):
            try:
                pt_path = os.path.join(pt_dir, f)
                if os.path.getsize(pt_path) > 0:
                    completed.add(f.replace('.pt', ''))
            except:
                pass
    return completed


def compute_w_loader(output_path, loader, model, rank=0, slide_id="", verbose=0):
    if verbose > 0:
        print(f'processing a total of {len(loader)} batches')

    mode = 'w'
    # 添加内层进度条显示当前 slide 的 batch 处理进度
    batch_pbar = tqdm(
        enumerate(loader),
        total=len(loader),
        desc=f"[GPU{rank}] {slide_id[:20]}",
        leave=False,
        position=rank * 2 + 1,  # 避免与外层进度条重叠
        ncols=80
    )

    for count, data in batch_pbar:
        with torch.inference_mode():
            batch = data['img']
            coords = data['coord'].numpy().astype(np.int32)
            batch = batch.to(device, non_blocking=True)

            features = model(batch)
            features = features.cpu().numpy().astype(np.float32)

            asset_dict = {'features': features, 'coords': coords}
            save_hdf5(output_path, asset_dict, attr_dict=None, mode=mode)
            mode = 'a'

    batch_pbar.close()
    return output_path


def main(args, rank, world_size):
    global device
    device = torch.device(f'cuda:{rank}')
    torch.cuda.set_device(device)

    # 如果使用ASlide，添加路径
    if args.use_aslide:
        aslide_path = os.path.join(os.path.dirname(__file__), '..', 'ASlide-main')
        if os.path.exists(aslide_path):
            sys.path.insert(0, aslide_path)
        from Aslide import Slide

    if rank == 0:
        print('=' * 60)
        print('DDP Feature Extraction (Fixed Version v2)')
        print('=' * 60)
        print(f'World size: {world_size} GPUs')
        print(f'Backend: {"ASlide" if args.use_aslide else "OpenSlide"}')
        print(f'Model: {args.model_name}')
        print(f'Batch size: {args.batch_size}')
        print(f'Force mode: {args.force}')
        print('=' * 60)

    # 获取slide列表
    if args.csv_path and os.path.exists(args.csv_path):
        bags_dataset = Dataset_All_Bags(args.csv_path)
        slide_ids = [bags_dataset[i] for i in range(len(bags_dataset))]
    else:
        h5_dir = os.path.join(args.data_h5_dir, 'patches')
        if not os.path.exists(h5_dir):
            h5_dir = args.data_h5_dir
        h5_files = sorted(list(Path(h5_dir).glob('*.h5')))  # 排序确保顺序一致
        slide_ids = [f.stem for f in h5_files]
        if rank == 0:
            print(f'Auto-detected {len(slide_ids)} slides from h5 files')

    # 创建输出目录
    os.makedirs(args.feat_dir, exist_ok=True)
    os.makedirs(os.path.join(args.feat_dir, 'pt_files'), exist_ok=True)
    os.makedirs(os.path.join(args.feat_dir, 'h5_files'), exist_ok=True)

    # 获取已完成的slides
    if args.force:
        completed_slides = set()
        if rank == 0:
            print('Force mode: will re-extract all features')
    else:
        completed_slides = get_completed_slides(args.feat_dir)
        if rank == 0 and len(completed_slides) > 0:
            print(f'Found {len(completed_slides)} already completed slides, will skip them')

    # 过滤掉已完成的slides，然后再分配
    pending_slides = [s for s in slide_ids if s not in completed_slides]
    
    if rank == 0:
        print(f'Total slides: {len(slide_ids)}, Pending: {len(pending_slides)}, Completed: {len(completed_slides)}')

    if len(pending_slides) == 0:
        if rank == 0:
            print('All slides already processed! Use --force to re-extract.')
        return

    # 均匀分配待处理的任务给每个rank
    my_slides = [pending_slides[i] for i in range(len(pending_slides)) if i % world_size == rank]
    
    print(f'[Rank {rank}] Assigned {len(my_slides)} slides to process')

    if len(my_slides) == 0:
        print(f'[Rank {rank}] No slides to process, exiting.')
        return

    model, img_transforms = get_encoder(args.model_name, target_img_size=args.target_patch_size)
    _ = model.eval()
    model = model.to(device)

    loader_kwargs = {'num_workers':8, 'pin_memory': True} if device.type == "cuda" else {}

    success_count = 0
    fail_count = 0

    pbar = tqdm(my_slides, desc=f"Rank {rank} total", position=rank * 2, leave=True)

    for slide_id in pbar:
        bag_name = slide_id + '.h5'

        # 查找h5文件
        h5_file_path = os.path.join(args.data_h5_dir, 'patches', bag_name)
        if not os.path.exists(h5_file_path):
            h5_file_path = os.path.join(args.data_h5_dir, bag_name)

        # 查找slide文件
        slide_file_path = find_slide_file(args.data_slide_dir, slide_id, args.slide_ext)

        if slide_file_path is None:
            print(f"\n[Rank {rank}] Slide file not found: {slide_id}")
            fail_count += 1
            continue

        if not os.path.exists(h5_file_path):
            print(f"\n[Rank {rank}] H5 file not found: {h5_file_path}")
            fail_count += 1
            continue

        output_path = os.path.join(args.feat_dir, 'h5_files', bag_name)
        time_start = time.time()

        try:
            if args.use_aslide:
                wsi = Slide(slide_file_path)
                dataset = Whole_Slide_Bag_FP_ASlide(
                    file_path=h5_file_path,
                    wsi=wsi,
                    img_transforms=img_transforms
                )
            else:
                import openslide
                wsi = openslide.open_slide(slide_file_path)
                dataset = Whole_Slide_Bag_FP(
                    file_path=h5_file_path,
                    wsi=wsi,
                    img_transforms=img_transforms
                )

            loader = DataLoader(dataset=dataset, batch_size=args.batch_size, **loader_kwargs)
            output_file_path = compute_w_loader(output_path, loader=loader, model=model, rank=rank, slide_id=slide_id, verbose=0)

            if args.use_aslide:
                wsi.close()
            else:
                wsi.close()

        except Exception as e:
            print(f"\n[Rank {rank}] Error processing {slide_id}: {e}")
            fail_count += 1
            continue

        time_elapsed = time.time() - time_start

        try:
            with h5py.File(output_file_path, "r") as file:
                features = file['features'][:]
            features = torch.from_numpy(features)
            bag_base, _ = os.path.splitext(bag_name)
            torch.save(features, os.path.join(args.feat_dir, 'pt_files', bag_base + '.pt'))
            success_count += 1
            pbar.set_postfix({'time': f'{time_elapsed:.1f}s', 'done': success_count, 'fail': fail_count})

        except Exception as e:
            print(f"\n[Rank {rank}] Error saving features for {slide_id}: {e}")
            fail_count += 1
            continue

    pbar.close()

    # 写入完成日志
    log_file = os.path.join(args.feat_dir, f'log_rank{rank}.txt')
    with open(log_file, 'w') as f:
        f.write(f'Rank {rank} completed at {datetime.datetime.now()}\n')
        f.write(f'Success: {success_count}, Fail: {fail_count}\n')
        f.write(f'Processed slides:\n')
        for s in my_slides:
            f.write(f'  {s}\n')

    print(f'\n[Rank {rank}] Completed: success={success_count}, fail={fail_count}')


if __name__ == '__main__':

    # 支持两种运行方式：torchrun 或直接运行（单GPU）
    if "LOCAL_RANK" in os.environ:
        # torchrun 方式
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        rank = int(os.environ.get("RANK", 0))
    else:
        # 单GPU直接运行
        local_rank = 0
        world_size = 1
        rank = 0
        print("Running in single GPU mode (use torchrun for multi-GPU)")

    parser = argparse.ArgumentParser(description='DDP Feature Extraction (Fixed Version v2)')
    parser.add_argument('--data_h5_dir', type=str, required=True,
                        help='Directory containing h5 files')
    parser.add_argument('--data_slide_dir', type=str, required=True,
                        help='Directory containing slide files')
    parser.add_argument('--slide_ext', type=str, default='.svs',
                        help='Slide file extension (default: .svs)')
    parser.add_argument('--csv_path', type=str, default=None,
                        help='CSV file with slide_id column (optional)')
    parser.add_argument('--feat_dir', type=str, required=True,
                        help='Directory to save features')
    parser.add_argument('--model_name', type=str, default='uni_v1',
                        choices=['resnet50_trunc', 'uni_v1', 'conch_v1', 'conch_v1_5'],
                        help='Encoder model name')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='Batch size per GPU (default: 512)')
    parser.add_argument('--target_patch_size', type=int, default=224,
                        help='Target patch size for model input')
    parser.add_argument('--use_aslide', action='store_true',
                        help='Use ASlide backend (for sdpc format)')
    parser.add_argument('--force', action='store_true',
                        help='Force re-extract all features (ignore completed)')
    args = parser.parse_args()

    main(args, rank, world_size)
    
    print(f"[Rank {rank}] Process finished.")
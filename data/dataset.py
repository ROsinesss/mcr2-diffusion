"""
数据集构建模块
===============
支持两种数据模式:
  1. CIFAR-10 像素空间 (32×32×3): 用于快速调试和验证
  2. ImageNet VAE潜变量 (32×32×4): 使用预计算的潜变量进行训练

预计算潜变量说明:
  对于ImageNet 256×256训练，需要先使用VAE编码器将所有图像编码为潜变量
  并保存为 .npy 文件。支持两种存储格式:
    - 单文件: latents.npy (N, 4, 32, 32) + labels.npy (N,)
    - 多文件: 每个样本一个 .npz 文件 (latent + label)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10


def build_cifar10(data_dir: str, image_size: int = 32, train: bool = True) -> Dataset:
    """
    构建 CIFAR-10 数据集

    数据预处理:
        1. 调整大小 (如有需要)
        2. 随机水平翻转 (仅训练)
        3. 归一化到 [-1, 1] 范围

    参数:
        data_dir: 数据存储/下载路径
        image_size: 目标图像尺寸 (默认32)
        train: 是否为训练集

    返回:
        dataset: CIFAR-10 数据集对象
    """
    transform_list = []

    if image_size != 32:
        transform_list.append(transforms.Resize(image_size))

    if train:
        transform_list.append(transforms.RandomHorizontalFlip())

    transform_list.extend([
        transforms.ToTensor(),          # [0, 255] -> [0, 1]
        transforms.Normalize([0.5] * 3, [0.5] * 3),  # [0, 1] -> [-1, 1]
    ])

    transform = transforms.Compose(transform_list)
    dataset = CIFAR10(root=data_dir, train=train, download=True, transform=transform)
    return dataset


class LatentDataset(Dataset):
    """
    预计算VAE潜变量数据集

    支持两种存储格式:
        格式1 (单文件): 
            data_dir/latents.npy - 所有潜变量 (N, C, H, W)
            data_dir/labels.npy  - 所有标签 (N,)

        格式2 (多文件):
            data_dir/000000.npz, 000001.npz, ...
            每个文件包含 'latent' 和 'label' 两个字段

    参数:
        data_dir: 潜变量文件所在目录
    """

    def __init__(self, data_dir: str):
        super().__init__()
        self.data_dir = data_dir

        # 检测存储格式
        latent_path = os.path.join(data_dir, "latents.npy")
        if os.path.exists(latent_path):
            # 格式1: 单文件加载 (全部载入内存)
            self.mode = "single"
            print(f"[数据] 加载单文件潜变量: {latent_path}")
            self.latents = np.load(latent_path)  # (N, C, H, W)
            self.labels = np.load(os.path.join(data_dir, "labels.npy"))  # (N,)
            print(f"[数据] 潜变量形状: {self.latents.shape}, 标签数量: {len(self.labels)}")
        else:
            # 格式2: 多文件 (按需加载)
            self.mode = "individual"
            self.files = sorted([
                f for f in os.listdir(data_dir) if f.endswith(".npz")
            ])
            print(f"[数据] 发现 {len(self.files)} 个独立潜变量文件")

    def __len__(self) -> int:
        if self.mode == "single":
            return len(self.latents)
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.mode == "single":
            latent = torch.from_numpy(self.latents[idx]).float()
            label = int(self.labels[idx])
        else:
            data = np.load(os.path.join(self.data_dir, self.files[idx]))
            latent = torch.from_numpy(data["latent"]).float()
            label = int(data["label"])
        return latent, label


def build_dataset(config: dict, train: bool = True) -> Dataset:
    """
    根据配置构建数据集 (工厂函数)

    参数:
        config: 包含 data 字段的配置字典
        train: 是否为训练集

    返回:
        dataset: 对应的数据集对象
    """
    data_cfg = config["data"]
    name = data_cfg["name"]
    data_dir = data_cfg["data_dir"]

    if name == "cifar10":
        return build_cifar10(
            data_dir=data_dir,
            image_size=data_cfg.get("image_size", 32),
            train=train,
        )
    elif name == "imagenet_latent":
        return LatentDataset(data_dir=data_dir)
    else:
        raise ValueError(f"未知的数据集名称: {name}，支持 'cifar10' 或 'imagenet_latent'")


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int = 4,
    distributed: bool = False,
    shuffle: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """
    构建 DataLoader (支持分布式训练)

    参数:
        dataset: 数据集对象
        batch_size: 批量大小
        num_workers: 数据加载工作进程数
        distributed: 是否使用分布式采样器 (DDP)
        shuffle: 是否打乱数据 (分布式模式下由采样器控制)
        drop_last: 是否丢弃最后一个不完整批次

    返回:
        dataloader: DataLoader对象
    """
    sampler = None
    if distributed:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        shuffle = False  # 使用采样器时不能再shuffle

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )

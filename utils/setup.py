"""
训练基础设施工具模块
====================
提供训练过程中所需的各种工具函数:
  - 配置加载: YAML配置文件解析
  - 随机种子: 确保实验可复现
  - 分布式训练: DDP初始化与清理
  - EMA管理: 指数移动平均模型参数
  - 检查点: 模型/优化器状态保存与恢复
"""

import os
import copy
import random
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def load_config(config_path: str) -> dict:
    """
    加载YAML配置文件

    参数:
        config_path: YAML文件路径

    返回:
        config: 解析后的配置字典
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    print(f"[配置] 已加载: {config_path}")
    return config


def set_seed(seed: int):
    """
    设置全局随机种子 (确保实验可复现)

    同时设置: Python random, NumPy, PyTorch (CPU+GPU)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 确定性模式 (可能影响性能)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[随机种子] seed = {seed}")


def setup_distributed() -> tuple[int, int, torch.device]:
    """
    初始化分布式训练环境 (DDP)

    从环境变量推断 rank 和 world_size:
        RANK: 全局进程编号
        WORLD_SIZE: 总进程数
        LOCAL_RANK: 本机GPU编号

    返回:
        (rank, world_size, device): 当前进程的标识和设备
    """
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        device = torch.device(f"cuda:{local_rank}")
        print(f"[DDP] 进程 {rank}/{world_size}, 设备: {device}")
    else:
        # 单卡模式
        rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[单卡] 设备: {device}")

    return rank, world_size, device


def cleanup_distributed():
    """清理分布式训练环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


def setup_training(model: nn.Module, config: dict, device: torch.device, rank: int = 0, world_size: int = 1):
    """
    配置训练组件: 模型→设备, 优化器, 学习率调度器

    参数:
        model: DiT模型
        config: 训练配置
        device: 计算设备
        rank: DDP进程编号
        world_size: DDP总进程数

    返回:
        model: 配置好的模型 (DDP包装或单卡)
        optimizer: AdamW优化器
        scheduler: 学习率调度器 (余弦退火)
    """
    model = model.to(device)

    # DDP包装
    if world_size > 1:
        model = DDP(model, device_ids=[rank])

    train_cfg = config["training"]

    # AdamW 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 0.0),
        betas=tuple(train_cfg.get("betas", [0.9, 0.95])),
    )

    # 余弦退火学习率调度
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_cfg["epochs"],
        eta_min=train_cfg["lr"] * 0.01,  # 最小学习率为初始的1%
    )

    return model, optimizer, scheduler


def create_ema(model: nn.Module) -> nn.Module:
    """
    创建 EMA (指数移动平均) 模型副本

    EMA模型在推理时通常能获得更好的生成质量。

    参数:
        model: 原始模型 (或DDP包装后的模型)

    返回:
        ema_model: 深拷贝的EMA模型 (在CPU上，训练时不参与梯度计算)
    """
    # 获取原始模型 (解除DDP包装)
    raw_model = model.module if hasattr(model, "module") else model
    ema_model = copy.deepcopy(raw_model)

    # EMA模型不需要梯度
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ema_model.eval()
    print("[EMA] 已创建EMA模型副本")
    return ema_model


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.9999):
    """
    更新 EMA 模型参数

    公式: θ_ema = decay · θ_ema + (1 - decay) · θ_model

    参数:
        ema_model: EMA模型
        model: 当前训练模型
        decay: 衰减率 (越接近1则EMA更新越慢)
    """
    raw_model = model.module if hasattr(model, "module") else model
    for ema_p, model_p in zip(ema_model.parameters(), raw_model.parameters()):
        ema_p.data.mul_(decay).add_(model_p.data.to(ema_p.device), alpha=1 - decay)


def save_checkpoint(
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    step: int,
    output_dir: str,
    filename: str = None,
):
    """
    保存训练检查点

    保存内容:
        - 模型参数 (解除DDP包装)
        - EMA模型参数
        - 优化器状态
        - 学习率调度器状态
        - 当前epoch和step

    参数:
        model: 训练模型
        ema_model: EMA模型
        optimizer: 优化器
        scheduler: 学习率调度器
        epoch: 当前epoch
        step: 全局步数
        output_dir: 保存目录
        filename: 文件名 (默认 checkpoint_epoch{epoch}.pt)
    """
    os.makedirs(output_dir, exist_ok=True)
    if filename is None:
        filename = f"checkpoint_epoch{epoch:04d}.pt"

    raw_model = model.module if hasattr(model, "module") else model

    checkpoint = {
        "model": raw_model.state_dict(),
        "ema_model": ema_model.state_dict() if ema_model is not None else None,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "step": step,
    }

    save_path = os.path.join(output_dir, filename)
    torch.save(checkpoint, save_path)
    print(f"[检查点] 已保存: {save_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    ema_model: nn.Module = None,
    optimizer: torch.optim.Optimizer = None,
    scheduler=None,
    device: torch.device = None,
) -> dict:
    """
    加载训练检查点

    参数:
        checkpoint_path: 检查点文件路径
        model: 模型 (将加载参数)
        ema_model: EMA模型 (可选)
        optimizer: 优化器 (可选)
        scheduler: 学习率调度器 (可选)
        device: 加载到的设备

    返回:
        info: 包含 epoch 和 step 信息的字典
    """
    map_location = device if device else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)

    # 加载模型参数
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(checkpoint["model"])

    # 加载EMA模型
    if ema_model is not None and checkpoint.get("ema_model") is not None:
        ema_model.load_state_dict(checkpoint["ema_model"])

    # 加载优化器
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    # 加载调度器
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    epoch = checkpoint.get("epoch", 0)
    step = checkpoint.get("step", 0)
    print(f"[检查点] 已加载: {checkpoint_path} (epoch={epoch}, step={step})")

    return {"epoch": epoch, "step": step}

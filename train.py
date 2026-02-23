"""
MCR²-Diffusion 训练脚本
========================
结合 "Diffuse and Disperse" (Wang & He, 2025) 框架
与 MCR² 编码率损失训练扩散Transformer (DiT)。

总损失: L_total = L_diff + λ · L_disp
  - L_diff: 扩散重建损失 (MSE)
  - L_disp: -R(Z, ε), 负编码率 (最大化内部表征分散性)

使用方式:
  单卡训练:
    python train.py --config configs/cifar10.yaml --output_dir outputs/cifar10

  多卡DDP训练:
    torchrun --nproc_per_node=4 train.py --config configs/cifar10.yaml --output_dir outputs/cifar10

  从检查点恢复:
    python train.py --config configs/cifar10.yaml --resume outputs/cifar10/checkpoint_epoch0050.pt
"""

import os
import argparse
import time
import torch
import torch.nn as nn
from tqdm import tqdm

# 项目内部模块
from models import DiT, DiT_S_2, DiT_B_2, DiT_L_2, DiT_XL_2
from losses import MCR2DiffusionLoss
from data import build_dataset, build_dataloader
from utils import (
    load_config,
    set_seed,
    setup_distributed,
    setup_training,
    create_ema,
    update_ema,
    save_checkpoint,
    load_checkpoint,
    WandBLogger,
    DiffusionSampler,
    generate_samples,
)


# ============================================================================
# 模型工厂: 根据配置名称创建模型
# ============================================================================
MODEL_REGISTRY = {
    "DiT-S/2": DiT_S_2,
    "DiT-B/2": DiT_B_2,
    "DiT-L/2": DiT_L_2,
    "DiT-XL/2": DiT_XL_2,
}


def build_model(config: dict) -> DiT:
    """
    根据配置构建DiT模型

    支持两种方式:
      1. 使用预定义工厂函数 (DiT-S/2, DiT-B/2, ...)
      2. 直接从参数构建

    参数:
        config: 模型配置字典

    返回:
        model: DiT模型实例
    """
    model_cfg = config["model"]
    name = model_cfg["name"]

    if name in MODEL_REGISTRY:
        # 使用预定义配置
        model = MODEL_REGISTRY[name](
            input_size=model_cfg["input_size"],
            in_channels=model_cfg["in_channels"],
            num_classes=model_cfg["num_classes"],
            class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
            learn_sigma=model_cfg.get("learn_sigma", False),
        )
    else:
        # 直接从完整参数构建
        model = DiT(
            input_size=model_cfg["input_size"],
            patch_size=model_cfg.get("patch_size", 2),
            in_channels=model_cfg["in_channels"],
            hidden_size=model_cfg["hidden_size"],
            depth=model_cfg["depth"],
            num_heads=model_cfg["num_heads"],
            mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
            num_classes=model_cfg["num_classes"],
            class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
            learn_sigma=model_cfg.get("learn_sigma", False),
        )

    # 打印模型参数量
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[模型] {name} 已创建, 参数量: {num_params:.2f}M")
    return model


# ============================================================================
# 训练一个 Epoch
# ============================================================================

def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: MCR2DiffusionLoss,
    sampler: DiffusionSampler,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    config: dict,
    logger: WandBLogger,
    ema_model: nn.Module = None,
    global_step: int = 0,
) -> int:
    """
    训练一个epoch

    流程:
      1. 从数据加载器取 (x, y)
      2. 采样随机时间步 t 和噪声 ε
      3. 前向扩散: x_t = q_sample(x, t, ε)
      4. 模型预测 + 提取中间特征: pred, features = model(x_t, t, y)
      5. 计算联合损失: L = L_diff + λ·L_disp
      6. 反向传播 + 梯度裁剪 + 优化器更新
      7. EMA更新 + 日志记录

    参数:
        model: 训练模型
        dataloader: 数据加载器
        criterion: MCR²联合损失
        sampler: DiffusionSampler (用于q_sample)
        optimizer: 优化器
        device: 设备
        epoch: 当前epoch
        config: 配置
        logger: WandB日志器
        ema_model: EMA模型 (可选)
        global_step: 全局步计数

    返回:
        global_step: 更新后的全局步计数
    """
    model.train()
    train_cfg = config["training"]
    mcr2_cfg = config["mcr2"]
    log_every = config.get("logging", {}).get("log_every", 100)

    feature_layer_idx = mcr2_cfg.get("feature_layer", None)
    prediction_type = train_cfg.get("prediction_type", "epsilon")

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", leave=False)
    for batch_idx, (x, y) in enumerate(pbar):
        x = x.to(device)
        y = y.to(device)

        # ---- 1. 采样时间步和噪声 ----
        B = x.shape[0]
        t = torch.randint(0, sampler.num_timesteps, (B,), device=device)
        noise = torch.randn_like(x)

        # ---- 2. 前向扩散: x_t = √(ᾱ_t)·x + √(1-ᾱ_t)·ε ----
        if prediction_type == "epsilon":
            x_t = sampler.q_sample(x, t, noise)
            target = noise  # 预测目标: 噪声 ε
        elif prediction_type == "velocity":
            # Flow Matching: x_t = (1-t')·x + t'·ε, 速度 v = ε - x
            t_float = t.float() / sampler.num_timesteps
            t_expand = t_float.view(-1, 1, 1, 1)
            x_t = (1 - t_expand) * x + t_expand * noise
            target = noise - x  # 预测目标: 速度 v = ε - x
        else:
            raise ValueError(f"未知的预测类型: {prediction_type}")

        # ---- 3. 模型前向传播 (同时提取中间特征) ----
        pred, features = model(
            x_t, t, y,
            return_features=True,
            feature_layer_idx=feature_layer_idx,
        )

        # ---- 4. 计算联合损失 ----
        loss, info = criterion(pred, target, features)

        # ---- 5. 反向传播 ----
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        max_grad_norm = train_cfg.get("max_grad_norm", 1.0)
        if max_grad_norm > 0:
            raw_model = model.module if hasattr(model, "module") else model
            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_grad_norm)
            info["grad_norm"] = grad_norm.item()

        optimizer.step()

        # ---- 6. EMA更新 ----
        if ema_model is not None:
            ema_decay = train_cfg.get("ema_decay", 0.9999)
            update_ema(ema_model, model, decay=ema_decay)

        # ---- 7. 日志记录 ----
        global_step += 1
        if global_step % log_every == 0:
            info["lr"] = optimizer.param_groups[0]["lr"]
            logger.log_step(info, step=global_step)

        # 更新进度条
        pbar.set_postfix({
            "loss": f"{info['loss_total']:.4f}",
            "R(Z)": f"{info['coding_rate']:.4f}",
            "‖Z‖": f"{info['representation_norm']:.2f}",
        })

    return global_step


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="MCR²-Diffusion 训练脚本")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径 (YAML)")
    parser.add_argument("--output_dir", type=str, default="outputs", help="输出目录")
    parser.add_argument("--resume", type=str, default=None, help="恢复训练的检查点路径")
    parser.add_argument("--no_wandb", action="store_true", help="禁用WandB日志")
    args = parser.parse_args()

    # ---- 加载配置 ----
    config = load_config(args.config)

    # ---- 分布式训练初始化 ----
    rank, world_size, device = setup_distributed()

    # ---- 设置随机种子 ----
    set_seed(config["training"].get("seed", 42))

    # ---- 构建模型 ----
    model = build_model(config)

    # ---- 配置训练组件 ----
    model, optimizer, scheduler = setup_training(model, config, device, rank, world_size)

    # ---- 创建EMA模型 ----
    ema_model = None
    if config["training"].get("use_ema", True):
        ema_model = create_ema(model)
        ema_model = ema_model.to(device)

    # ---- 构建损失函数 ----
    mcr2_cfg = config["mcr2"]
    criterion = MCR2DiffusionLoss(
        lambda_=mcr2_cfg.get("lambda_", 0.5),
        eps=mcr2_cfg.get("eps", 0.5),
        normalize=mcr2_cfg.get("normalize", True),
        pool_mode=mcr2_cfg.get("pool_mode", "avg"),
    )

    # ---- 构建扩散采样器 ----
    diff_cfg = config.get("diffusion", {})
    diffusion_sampler = DiffusionSampler(
        num_timesteps=diff_cfg.get("num_timesteps", 1000),
        beta_start=diff_cfg.get("beta_start", 0.0001),
        beta_end=diff_cfg.get("beta_end", 0.02),
        beta_schedule=diff_cfg.get("beta_schedule", "linear"),
        prediction_type=config["training"].get("prediction_type", "epsilon"),
    )

    # ---- 构建数据集 ----
    dataset = build_dataset(config, train=True)
    dataloader = build_dataloader(
        dataset,
        batch_size=config["training"]["batch_size"],
        num_workers=config["data"].get("num_workers", 4),
        distributed=(world_size > 1),
    )

    # ---- WandB日志 ----
    use_wandb = config.get("logging", {}).get("use_wandb", True) and not args.no_wandb
    logger = WandBLogger(
        project=config.get("logging", {}).get("project", "mcr2-diffusion"),
        config=config,
        enabled=(use_wandb and rank == 0),
    )

    # ---- 恢复训练 ----
    start_epoch = 0
    global_step = 0
    if args.resume:
        info = load_checkpoint(
            args.resume, model, ema_model, optimizer, scheduler, device
        )
        start_epoch = info["epoch"] + 1
        global_step = info["step"]
        print(f"[恢复] 从 epoch {start_epoch}, step {global_step} 继续训练")

    # ---- 训练循环 ----
    train_cfg = config["training"]
    log_cfg = config.get("logging", {})
    eval_cfg = config.get("eval", {})

    print(f"\n{'='*60}")
    print(f"  MCR²-Diffusion 训练开始")
    print(f"  模型: {config['model']['name']}")
    print(f"  数据集: {config['data']['name']}")
    print(f"  Epochs: {start_epoch} → {train_cfg['epochs']}")
    print(f"  λ (分散损失权重): {mcr2_cfg.get('lambda_', 0.5)}")
    print(f"  ε (编码率精度): {mcr2_cfg.get('eps', 0.5)}")
    print(f"  设备: {device}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, train_cfg["epochs"]):
        # DDP: 设置采样器epoch (确保每个epoch的数据打乱不同)
        if hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch)

        # 训练一个epoch
        epoch_start = time.time()
        global_step = train_one_epoch(
            model=model,
            dataloader=dataloader,
            criterion=criterion,
            sampler=diffusion_sampler,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            config=config,
            logger=logger,
            ema_model=ema_model,
            global_step=global_step,
        )
        epoch_time = time.time() - epoch_start

        # 更新学习率
        scheduler.step()

        if rank == 0:
            print(f"Epoch {epoch}/{train_cfg['epochs']} 完成, "
                  f"耗时: {epoch_time:.1f}s, LR: {scheduler.get_last_lr()[0]:.6f}")

            # ---- 定期生成样本 ----
            sample_every = log_cfg.get("sample_every", 10)
            if (epoch + 1) % sample_every == 0:
                print(f"[采样] 正在生成样本图像...")
                eval_model = ema_model if ema_model is not None else model
                eval_model_raw = eval_model.module if hasattr(eval_model, "module") else eval_model
                eval_model_raw.eval()

                with torch.no_grad():
                    B_sample = 16
                    shape = (
                        B_sample,
                        config["model"]["in_channels"],
                        config["model"]["input_size"],
                        config["model"]["input_size"],
                    )
                    sample_labels = torch.arange(
                        min(B_sample, config["model"]["num_classes"]),
                        device=device,
                    )
                    if len(sample_labels) < B_sample:
                        sample_labels = sample_labels.repeat(
                            B_sample // len(sample_labels) + 1
                        )[:B_sample]

                    sampling_cfg = config.get("sampling", {})
                    stype = sampling_cfg.get("sampler", "ddpm")

                    if stype == "ddpm":
                        samples = diffusion_sampler.ddpm_sample(
                            eval_model_raw, shape,
                            config["model"]["num_classes"], device,
                            cfg_scale=sampling_cfg.get("cfg_scale", 1.0),
                            class_labels=sample_labels,
                        )
                    else:
                        samples = diffusion_sampler.ode_sample(
                            eval_model_raw, shape,
                            config["model"]["num_classes"], device,
                            num_steps=sampling_cfg.get("num_steps", 250),
                            cfg_scale=sampling_cfg.get("cfg_scale", 1.5),
                            class_labels=sample_labels,
                            method=stype,
                        )

                    logger.log_images(samples, caption=f"Epoch {epoch}", step=global_step)

            # ---- 定期保存检查点 ----
            save_every = log_cfg.get("save_every", 50)
            if (epoch + 1) % save_every == 0:
                save_checkpoint(
                    model, ema_model, optimizer, scheduler,
                    epoch, global_step, args.output_dir,
                )

    # ---- 训练结束 ----
    if rank == 0:
        # 保存最终检查点
        save_checkpoint(
            model, ema_model, optimizer, scheduler,
            train_cfg["epochs"] - 1, global_step, args.output_dir,
            filename="checkpoint_final.pt",
        )
        logger.finish()
        print("\n训练完成!")


if __name__ == "__main__":
    main()

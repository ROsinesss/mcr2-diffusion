"""
MCR²-Diffusion 评估脚本
========================
从检查点加载模型，生成样本并计算 FID / IS 指标。

使用方式:
  python eval.py \
    --config configs/cifar10.yaml \
    --checkpoint outputs/cifar10/checkpoint_final.pt \
    --output_dir eval_results \
    --num_samples 50000

可选参数:
  --use_ema        使用EMA模型权重 (推荐)
  --sampler        采样方法: ddpm, euler, heun
  --num_steps      采样步数
  --cfg_scale      CFG强度
  --fid_real_dir   真实图像目录 (用于FID计算)
"""

import os
import argparse
import torch

from models import DiT, DiT_S_2, DiT_B_2, DiT_L_2, DiT_XL_2
from utils import (
    load_config,
    set_seed,
    load_checkpoint,
    DiffusionSampler,
    FIDCalculator,
    generate_samples,
)


# 模型工厂 (与train.py一致)
MODEL_REGISTRY = {
    "DiT-S/2": DiT_S_2,
    "DiT-B/2": DiT_B_2,
    "DiT-L/2": DiT_L_2,
    "DiT-XL/2": DiT_XL_2,
}


def build_model(config: dict) -> DiT:
    """根据配置构建模型 (与train.py中的逻辑一致)"""
    model_cfg = config["model"]
    name = model_cfg["name"]

    if name in MODEL_REGISTRY:
        model = MODEL_REGISTRY[name](
            input_size=model_cfg["input_size"],
            in_channels=model_cfg["in_channels"],
            num_classes=model_cfg["num_classes"],
            class_dropout_prob=model_cfg.get("class_dropout_prob", 0.1),
            learn_sigma=model_cfg.get("learn_sigma", False),
        )
    else:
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
    return model


def main():
    parser = argparse.ArgumentParser(description="MCR²-Diffusion 评估脚本")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    parser.add_argument("--checkpoint", type=str, required=True, help="检查点路径")
    parser.add_argument("--output_dir", type=str, default="eval_results", help="输出目录")
    parser.add_argument("--num_samples", type=int, default=50000, help="生成样本数量")
    parser.add_argument("--batch_size", type=int, default=64, help="采样批量大小")
    parser.add_argument("--use_ema", action="store_true", help="使用EMA模型权重")
    parser.add_argument("--sampler", type=str, default=None,
                        help="采样方法 (ddpm/euler/heun), 默认使用配置文件设置")
    parser.add_argument("--num_steps", type=int, default=None,
                        help="采样步数, 默认使用配置文件设置")
    parser.add_argument("--cfg_scale", type=float, default=None,
                        help="CFG强度, 默认使用配置文件设置")
    parser.add_argument("--fid_real_dir", type=str, default=None,
                        help="真实图像目录 (用于FID计算)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    # ---- 设置 ----
    config = load_config(args.config)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 构建模型 ----
    model = build_model(config)
    model = model.to(device)

    # ---- 加载检查点 ----
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    if args.use_ema and checkpoint.get("ema_model") is not None:
        model.load_state_dict(checkpoint["ema_model"])
        print("[评估] 使用 EMA 模型权重")
    else:
        model.load_state_dict(checkpoint["model"])
        print("[评估] 使用训练模型权重")

    model.eval()

    epoch = checkpoint.get("epoch", "?")
    step = checkpoint.get("step", "?")
    print(f"[评估] 检查点来自 epoch={epoch}, step={step}")

    # ---- 构建采样器 ----
    diff_cfg = config.get("diffusion", {})
    diffusion_sampler = DiffusionSampler(
        num_timesteps=diff_cfg.get("num_timesteps", 1000),
        beta_start=diff_cfg.get("beta_start", 0.0001),
        beta_end=diff_cfg.get("beta_end", 0.02),
        beta_schedule=diff_cfg.get("beta_schedule", "linear"),
        prediction_type=config["training"].get("prediction_type", "epsilon"),
    )

    # 采样参数 (命令行优先，否则使用配置文件)
    sampling_cfg = config.get("sampling", {})
    sampler_type = args.sampler or sampling_cfg.get("sampler", "ddpm")
    num_steps = args.num_steps or sampling_cfg.get("num_steps", 1000)
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else sampling_cfg.get("cfg_scale", 1.0)

    print(f"\n{'='*60}")
    print(f"  MCR²-Diffusion 评估")
    print(f"  模型: {config['model']['name']}")
    print(f"  采样器: {sampler_type}, 步数: {num_steps}, CFG: {cfg_scale}")
    print(f"  生成数量: {args.num_samples}")
    print(f"  设备: {device}")
    print(f"{'='*60}\n")

    # ---- 可选: VAE解码器 (ImageNet潜变量模式) ----
    vae_decoder = None
    vae_scale_factor = 1.0
    vae_cfg = config.get("vae", None)
    if vae_cfg is not None:
        try:
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained(vae_cfg["pretrained"]).to(device)
            vae.eval()
            vae_decoder = vae.decode
            vae_scale_factor = vae_cfg.get("scale_factor", 0.18215)
            print(f"[VAE] 已加载解码器: {vae_cfg['pretrained']}")
        except ImportError:
            print("[警告] diffusers 未安装，无法使用VAE解码器")
        except Exception as e:
            print(f"[警告] VAE加载失败: {e}")

    # ---- 生成样本 ----
    image_shape = (
        config["model"]["in_channels"],
        config["model"]["input_size"],
        config["model"]["input_size"],
    )

    sample_dir = os.path.join(args.output_dir, "samples")
    print(f"[生成] 开始生成 {args.num_samples} 张样本...")
    generate_samples(
        model=model,
        sampler=diffusion_sampler,
        num_samples=args.num_samples,
        image_shape=image_shape,
        num_classes=config["model"]["num_classes"],
        device=device,
        output_dir=sample_dir,
        batch_size=args.batch_size,
        cfg_scale=cfg_scale,
        sampler_type=sampler_type,
        num_steps=num_steps,
        vae_decoder=vae_decoder,
        vae_scale_factor=vae_scale_factor,
    )

    # ---- 计算 FID & IS ----
    calculator = FIDCalculator()

    if args.fid_real_dir:
        print(f"\n[FID] 计算中...")
        fid_value = calculator.compute_fid(args.fid_real_dir, sample_dir)
        print(f"  FID = {fid_value:.4f}")
    else:
        print("\n[FID] 未指定 --fid_real_dir，跳过FID计算")
        fid_value = None

    print(f"\n[IS] 计算中...")
    is_mean, is_std = calculator.compute_is(sample_dir)
    print(f"  IS = {is_mean:.4f} ± {is_std:.4f}")

    # ---- 输出总结 ----
    print(f"\n{'='*60}")
    print(f"  评估完成!")
    print(f"  样本保存于: {sample_dir}")
    if fid_value is not None:
        print(f"  FID: {fid_value:.4f}")
    print(f"  IS:  {is_mean:.4f} ± {is_std:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

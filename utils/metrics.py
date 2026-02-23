"""
评估指标与扩散采样模块
========================

包含:
  1. FIDCalculator: 封装 clean-fid 与 torch-fidelity 计算 FID 和 IS
  2. DiffusionSampler: 支持 DDPM离散采样 和 Flow Matching ODE连续采样
  3. generate_samples: 批量生成样本图像 (可选VAE解码)

采样方法说明:
  - DDPM: x_{t-1} = μ(x_t, t) + σ_t · z, 从 T 到 0 逐步去噪
  - Flow Matching (ODE): dx/dt = v(x, t), 使用 Euler 或 Heun 积分
"""

import os
import math
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from tqdm import tqdm


class DiffusionSampler:
    """
    扩散采样器

    支持两种模式:
      1. DDPM离散去噪 (prediction_type="epsilon")
      2. Flow Matching ODE积分 (prediction_type="velocity")

    DDPM采样:
        给定 β 调度，计算 α_bar，从纯噪声 x_T 逐步去噪到 x_0

    Flow Matching ODE:
        从 t=1 (噪声) 积分到 t=0 (数据):
        x(t-dt) = x(t) - dt * v(x(t), t)

    参数:
        num_timesteps: 扩散步数 T
        beta_start: β 起始值
        beta_end: β 终止值
        beta_schedule: β 调度方式 ("linear" 或 "cosine")
        prediction_type: 预测类型 ("epsilon" 或 "velocity")
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        prediction_type: str = "epsilon",
    ):
        self.num_timesteps = num_timesteps
        self.prediction_type = prediction_type

        # ---- 计算 DDPM 调度参数 ----
        if beta_schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif beta_schedule == "cosine":
            steps = torch.arange(num_timesteps + 1, dtype=torch.float64) / num_timesteps
            alpha_bar = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
            betas = torch.clamp(betas, max=0.999).float()
        else:
            raise ValueError(f"未知的β调度方式: {beta_schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register = {}
        self.register["betas"] = betas
        self.register["alphas_cumprod"] = alphas_cumprod
        self.register["sqrt_alphas_cumprod"] = torch.sqrt(alphas_cumprod)
        self.register["sqrt_one_minus_alphas_cumprod"] = torch.sqrt(1.0 - alphas_cumprod)
        self.register["sqrt_recip_alphas_cumprod"] = torch.sqrt(1.0 / alphas_cumprod)
        self.register["sqrt_recip_alphas_cumprod_minus_one"] = torch.sqrt(1.0 / alphas_cumprod - 1)

        # 后验方差
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register["posterior_variance"] = posterior_variance
        self.register["posterior_log_variance_clipped"] = torch.log(
            torch.clamp(posterior_variance, min=1e-20)
        )
        self.register["posterior_mean_coef1"] = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register["posterior_mean_coef2"] = (
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        )

    def _get(self, name: str, t: torch.Tensor) -> torch.Tensor:
        """索引调度参数"""
        vals = self.register[name].to(t.device)
        return vals.gather(-1, t).reshape(-1, 1, 1, 1)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """
        前向扩散: 给定 x_0 和时间步 t，添加噪声得到 x_t

        q(x_t | x_0) = √(ᾱ_t) · x_0 + √(1 - ᾱ_t) · ε
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_alpha = self._get("sqrt_alphas_cumprod", t)
        sqrt_one_minus_alpha = self._get("sqrt_one_minus_alphas_cumprod", t)
        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise

    @torch.no_grad()
    def ddpm_sample(
        self,
        model: nn.Module,
        shape: tuple,
        num_classes: int,
        device: torch.device,
        cfg_scale: float = 1.0,
        class_labels: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        DDPM反向采样: 从 x_T ~ N(0,I) 逐步去噪到 x_0

        参数:
            model: DiT模型
            shape: 采样形状 (B, C, H, W)
            num_classes: 类别数 (用于随机标签)
            device: 计算设备
            cfg_scale: Classifier-Free Guidance强度
            class_labels: 指定类别标签 (可选)

        返回:
            samples: 生成的样本 (B, C, H, W)
        """
        B = shape[0]
        x = torch.randn(shape, device=device)

        # 准备类别标签
        if class_labels is None:
            class_labels = torch.randint(0, num_classes, (B,), device=device)

        model.eval()
        for i in tqdm(reversed(range(self.num_timesteps)), desc="DDPM采样", total=self.num_timesteps):
            t = torch.full((B,), i, device=device, dtype=torch.long)

            # 模型预测
            if cfg_scale > 1.0:
                # CFG: 拼接无条件标签
                y_uncond = torch.full_like(class_labels, num_classes)
                y_combined = torch.cat([class_labels, y_uncond])
                x_combined = torch.cat([x, x])
                t_combined = torch.cat([t, t])
                pred, _ = model(x_combined, t_combined, y_combined, return_features=False)
                pred_cond, pred_uncond = pred.chunk(2)
                pred_noise = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
            else:
                pred_noise, _ = model(x, t, class_labels, return_features=False)

            # 从 epsilon 预测恢复 x_0
            x_0_pred = (
                self._get("sqrt_recip_alphas_cumprod", t) * x
                - self._get("sqrt_recip_alphas_cumprod_minus_one", t) * pred_noise
            )
            x_0_pred = torch.clamp(x_0_pred, -1, 1)

            # 计算后验均值
            mean = (
                self._get("posterior_mean_coef1", t) * x_0_pred
                + self._get("posterior_mean_coef2", t) * x
            )

            # 添加噪声 (最后一步不加)
            if i > 0:
                noise = torch.randn_like(x)
                log_var = self._get("posterior_log_variance_clipped", t)
                x = mean + torch.exp(0.5 * log_var) * noise
            else:
                x = mean

        return x

    @torch.no_grad()
    def ode_sample(
        self,
        model: nn.Module,
        shape: tuple,
        num_classes: int,
        device: torch.device,
        num_steps: int = 250,
        cfg_scale: float = 1.5,
        class_labels: torch.Tensor = None,
        method: str = "heun",
    ) -> torch.Tensor:
        """
        Flow Matching ODE采样

        从 t=1 (纯噪声) 积分到 t=0 (数据):
            dx/dt = v(x, t)  →  x(t-dt) = x(t) - dt · v(x(t), t)

        支持 Euler 和 Heun (二阶) 积分器。

        参数:
            model: DiT模型
            shape: 采样形状 (B, C, H, W)
            num_classes: 类别数
            device: 计算设备
            num_steps: ODE积分步数
            cfg_scale: CFG强度
            class_labels: 指定类别标签 (可选)
            method: 积分方法 "euler" 或 "heun"

        返回:
            samples: 生成的样本 (B, C, H, W)
        """
        B = shape[0]
        x = torch.randn(shape, device=device)

        if class_labels is None:
            class_labels = torch.randint(0, num_classes, (B,), device=device)

        # 时间点: 从 1 到 0
        dt = 1.0 / num_steps
        time_steps = torch.linspace(1.0, dt, num_steps, device=device)

        model.eval()

        def get_velocity(x_in, t_val):
            """获取模型预测的速度场"""
            t_batch = torch.full((B,), t_val * self.num_timesteps, device=device, dtype=torch.long)
            t_batch = t_batch.clamp(0, self.num_timesteps - 1)

            if cfg_scale > 1.0:
                y_uncond = torch.full_like(class_labels, num_classes)
                y_combined = torch.cat([class_labels, y_uncond])
                x_combined = torch.cat([x_in, x_in])
                t_combined = torch.cat([t_batch, t_batch])
                pred, _ = model(x_combined, t_combined, y_combined, return_features=False)
                pred_cond, pred_uncond = pred.chunk(2)
                return pred_uncond + cfg_scale * (pred_cond - pred_uncond)
            else:
                pred, _ = model(x_in, t_batch, class_labels, return_features=False)
                return pred

        for i, t_val in enumerate(tqdm(time_steps, desc=f"ODE采样({method})")):
            t_float = t_val.item()

            if method == "euler":
                # 一阶 Euler: x(t-dt) = x(t) - dt · v(x(t), t)
                v = get_velocity(x, t_float)
                x = x - dt * v

            elif method == "heun":
                # 二阶 Heun: 预测-校正
                v1 = get_velocity(x, t_float)
                x_pred = x - dt * v1
                t_next = max(t_float - dt, 0.0)
                if t_next > 0:
                    v2 = get_velocity(x_pred, t_next)
                    x = x - dt * 0.5 * (v1 + v2)
                else:
                    x = x - dt * v1
            else:
                raise ValueError(f"未知的ODE积分方法: {method}")

        return x


class FIDCalculator:
    """
    FID (Frechet Inception Distance) 和 IS (Inception Score) 计算器

    封装 clean-fid 和 torch-fidelity 库，提供统一的评估接口。

    使用方式:
        calculator = FIDCalculator()
        fid = calculator.compute_fid(real_dir, fake_dir)
        is_mean, is_std = calculator.compute_is(fake_dir)
    """

    def __init__(self):
        pass

    def compute_fid(self, real_dir: str, fake_dir: str) -> float:
        """
        计算 FID 值

        使用 clean-fid 库 (更准确的FID实现)

        参数:
            real_dir: 真实图像文件夹路径
            fake_dir: 生成图像文件夹路径

        返回:
            fid_value: FID值 (越低越好)
        """
        try:
            from cleanfid import fid
            score = fid.compute_fid(real_dir, fake_dir)
            return score
        except ImportError:
            print("[警告] clean-fid 未安装，尝试使用 torch-fidelity")
            return self._fid_fallback(real_dir, fake_dir)

    def _fid_fallback(self, real_dir: str, fake_dir: str) -> float:
        """备用FID计算 (使用 torch-fidelity)"""
        try:
            import torch_fidelity
            metrics = torch_fidelity.calculate_metrics(
                input1=real_dir,
                input2=fake_dir,
                fid=True,
            )
            return metrics["frechet_inception_distance"]
        except ImportError:
            print("[错误] 请安装 clean-fid 或 torch-fidelity")
            return float("inf")

    def compute_is(self, fake_dir: str) -> tuple[float, float]:
        """
        计算 Inception Score

        参数:
            fake_dir: 生成图像文件夹路径

        返回:
            (is_mean, is_std): IS均值和标准差 (越高越好)
        """
        try:
            import torch_fidelity
            metrics = torch_fidelity.calculate_metrics(
                input1=fake_dir,
                isc=True,
            )
            return metrics.get("inception_score_mean", 0.0), metrics.get("inception_score_std", 0.0)
        except ImportError:
            print("[错误] 请安装 torch-fidelity 以计算 Inception Score")
            return 0.0, 0.0


def generate_samples(
    model: nn.Module,
    sampler: DiffusionSampler,
    num_samples: int,
    image_shape: tuple,
    num_classes: int,
    device: torch.device,
    output_dir: str,
    batch_size: int = 64,
    cfg_scale: float = 1.0,
    sampler_type: str = "ddpm",
    num_steps: int = 1000,
    vae_decoder=None,
    vae_scale_factor: float = 0.18215,
) -> str:
    """
    批量生成样本图像并保存为PNG文件

    参数:
        model: DiT模型
        sampler: DiffusionSampler对象
        num_samples: 总生成数量
        image_shape: 单个样本形状 (C, H, W)
        num_classes: 类别数
        device: 计算设备
        output_dir: 输出目录
        batch_size: 每批生成数量
        cfg_scale: CFG强度
        sampler_type: 采样方法 ("ddpm", "euler", "heun")
        num_steps: 采样步数
        vae_decoder: VAE解码器 (可选，用于潜变量→像素转换)
        vae_scale_factor: VAE缩放因子

    返回:
        output_dir: 保存路径
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    generated = 0
    while generated < num_samples:
        current_batch = min(batch_size, num_samples - generated)
        shape = (current_batch,) + image_shape

        # 采样
        if sampler_type == "ddpm":
            samples = sampler.ddpm_sample(
                model, shape, num_classes, device, cfg_scale=cfg_scale
            )
        else:
            samples = sampler.ode_sample(
                model, shape, num_classes, device,
                num_steps=num_steps, cfg_scale=cfg_scale,
                method=sampler_type,
            )

        # 可选: VAE解码 (潜变量 → 像素)
        if vae_decoder is not None:
            with torch.no_grad():
                samples = samples / vae_scale_factor
                samples = vae_decoder(samples).sample

        # 保存为PNG
        samples = (samples.clamp(-1, 1) + 1) / 2 * 255  # [-1,1] -> [0,255]
        samples = samples.byte().cpu().permute(0, 2, 3, 1).numpy()

        for i, img_array in enumerate(samples):
            img = Image.fromarray(img_array if img_array.shape[-1] == 3 else img_array.squeeze(-1))
            img.save(os.path.join(output_dir, f"{generated + i:06d}.png"))

        generated += current_batch
        print(f"[采样] 已生成 {generated}/{num_samples} 张图像")

    return output_dir

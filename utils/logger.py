"""
WandB 实验日志模块
===================
封装 Weights & Biases 日志功能，提供统一的实验追踪接口。

记录内容:
  - 训练损失 (总损失、扩散损失、分散损失)
  - MCR²编码率和表征范数
  - 生成样本图像
  - FID/IS 评估指标
  - 学习率和梯度范数
"""

import wandb
import torch
import numpy as np
from PIL import Image


class WandBLogger:
    """
    WandB 日志记录器

    参数:
        project (str): WandB项目名
        config (dict): 实验配置 (将记录为超参数)
        enabled (bool): 是否启用WandB (为False时所有操作变为空操作)
        run_name (str): 运行名称 (可选)
    """

    def __init__(
        self,
        project: str = "mcr2-diffusion",
        config: dict = None,
        enabled: bool = True,
        run_name: str = None,
    ):
        self.enabled = enabled
        if enabled:
            wandb.init(
                project=project,
                config=config,
                name=run_name,
            )
            print(f"[日志] WandB已初始化 - 项目: {project}")
        else:
            print("[日志] WandB已禁用，使用控制台输出")

    def log_step(self, info: dict, step: int):
        """
        记录单步训练信息

        参数:
            info (dict): 包含以下字段:
                - loss_total: 总损失
                - loss_diff: 扩散重建损失
                - loss_disp: 分散损失 (-R(Z))
                - coding_rate: 编码率 R(Z)
                - representation_norm: 表征L2范数
            step (int): 全局步数
        """
        if self.enabled:
            log_dict = {
                "train/loss_total": info.get("loss_total", 0),
                "train/loss_diffusion": info.get("loss_diff", 0),
                "train/loss_dispersive": info.get("loss_disp", 0),
                "mcr2/coding_rate": info.get("coding_rate", 0),
                "mcr2/representation_norm": info.get("representation_norm", 0),
            }
            # 可选: 学习率、梯度范数
            if "lr" in info:
                log_dict["train/learning_rate"] = info["lr"]
            if "grad_norm" in info:
                log_dict["train/grad_norm"] = info["grad_norm"]

            wandb.log(log_dict, step=step)

    def log_images(self, images: torch.Tensor, caption: str = "生成样本", step: int = 0):
        """
        记录生成的样本图像

        参数:
            images: 图像张量 (B, C, H, W), 值域 [-1, 1]
            caption: 图像说明
            step: 全局步数
        """
        if self.enabled:
            # 从 [-1, 1] 转换到 [0, 1]
            images = (images.clamp(-1, 1) + 1) / 2
            images = images.cpu()

            # 转换为WandB图像列表
            wandb_images = []
            for img in images[:16]:  # 最多记录16张
                img_np = img.permute(1, 2, 0).numpy()
                img_np = (img_np * 255).astype(np.uint8)
                if img_np.shape[-1] == 1:
                    img_np = img_np.squeeze(-1)
                wandb_images.append(wandb.Image(img_np, caption=caption))

            wandb.log({"samples": wandb_images}, step=step)

    def log_fid(self, fid_value: float, step: int):
        """记录 FID 值"""
        if self.enabled:
            wandb.log({"eval/fid": fid_value}, step=step)
            print(f"[评估] 步数 {step}: FID = {fid_value:.2f}")

    def log_is(self, is_mean: float, is_std: float, step: int):
        """记录 Inception Score"""
        if self.enabled:
            wandb.log({
                "eval/is_mean": is_mean,
                "eval/is_std": is_std,
            }, step=step)
            print(f"[评估] 步数 {step}: IS = {is_mean:.2f} ± {is_std:.2f}")

    def finish(self):
        """结束WandB运行"""
        if self.enabled:
            wandb.finish()
            print("[日志] WandB运行已结束")

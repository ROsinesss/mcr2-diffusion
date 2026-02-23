"""
MCR²-Diffusion 损失函数模块
============================
实现最大编码率缩减 (MCR²) 损失，结合扩散模型训练。

核心公式:
    编码率 R(Z, ε) = (1/2) · log det(I + d/(m·ε²) · Z·Zᵀ)

当 d >> m 时，使用 Sylvester 行列式恒等式:
    log det(I_d + α·Z·Zᵀ) = log det(I_m + α·Zᵀ·Z)

其中 α = d/(m·ε²)，Z ∈ ℝ^{d×m} (d=特征维度, m=样本数)

参考文献:
    - Yu et al., 2020. "Learning Diverse and Discriminative Representations via
      the Principle of Maximal Coding Rate Reduction" (arXiv:2006.08558)
    - Wang & He, 2025. "Diffuse and Disperse: A Coding Rate Approach to
      Diffusion-based Generative Models" (arXiv:2506.09027)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MCR2Loss(nn.Module):
    """
    MCR² 编码率损失 (仅 R(Z) 部分，即 "分散项")

    计算给定表征矩阵 Z 的编码率 R(Z, ε)，用于鼓励扩散模型
    在中间层产生更加分散（diverse）的内部表征。

    数学原理:
        R(Z, ε) = (1/2) · log det(I + d/(m·ε²) · Z·Zᵀ)
        使用 Sylvester 恒等式优化为:
        R(Z, ε) = (1/2) · log det(I_m + d/(m·ε²) · Zᵀ·Z)

    参数说明:
        eps (float): 编码率精度参数 ε，控制编码精度，默认0.5
        normalize (bool): 是否对Z做L2归一化到单位球面，防止尺度爆炸
    """

    def __init__(self, eps: float = 0.5, normalize: bool = True):
        super().__init__()
        self.eps = eps
        self.normalize = normalize

    def compute_coding_rate(self, Z: torch.Tensor) -> torch.Tensor:
        """
        计算编码率 R(Z, ε)

        参数:
            Z: 表征矩阵, 形状为 (m, d)，m=样本数, d=特征维度

        返回:
            R: 标量，编码率值 (越大表示表征越分散)

        实现细节:
            1. 可选L2归一化: 将Z的每个样本投影到单位球面
            2. Sylvester恒等式: 当 d >> m 时，计算 m×m 矩阵而非 d×d
            3. 数值稳定: 使用 torch.linalg.slogdet + 对角抖动
        """
        m, d = Z.shape

        # 可选: L2归一化到单位球面，防止表征范数无限增长
        if self.normalize:
            Z = F.normalize(Z, p=2, dim=1)

        # 缩放因子 α = d / (m · ε²)
        alpha = d / (m * self.eps ** 2)

        # Sylvester 恒等式: 计算 I_m + α · Zᵀ·Z (m×m矩阵)
        # 当 d >> m 时，这比计算 d×d 矩阵高效得多
        ZtZ = Z.t() @ Z if d >= m else Z @ Z.t()
        identity_size = min(m, d)
        I = torch.eye(identity_size, device=Z.device, dtype=Z.dtype)

        # 添加对角抖动确保数值稳定性
        M = I + alpha * ZtZ + 1e-6 * I

        # 使用 slogdet 计算 log det (数值稳定)
        sign, logdet = torch.linalg.slogdet(M)

        # 编码率 R = (1/2) · log det(M)
        coding_rate = 0.5 * logdet

        return coding_rate

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        """
        前向传播: 计算编码率 R(Z)

        参数:
            Z: 表征矩阵 (m, d)

        返回:
            coding_rate: 标量
        """
        return self.compute_coding_rate(Z)


class MCR2DiffusionLoss(nn.Module):
    """
    MCR²-Diffusion 联合损失

    结合扩散模型的重建损失与MCR²分散损失:
        L_total = L_diff + λ · L_disp
        L_diff  = MSE(预测噪声, 真实噪声)   [epsilon预测]
                = MSE(预测速度, 真实速度)     [velocity预测]
        L_disp  = -R(Z, ε)                   [负编码率，最大化分散性]

    参数说明:
        lambda_ (float): 分散损失权重，D&D论文默认0.5
        eps (float): 编码率精度超参数，默认0.5
        normalize (bool): 是否L2归一化中间特征
        pool_mode (str): 特征池化方式
            - "avg": 全局平均池化 -> (m, C)
            - "flatten": 展平空间维度 -> (m, C*H*W)
    """

    def __init__(
        self,
        lambda_: float = 0.5,
        eps: float = 0.5,
        normalize: bool = True,
        pool_mode: str = "avg",
    ):
        super().__init__()
        self.lambda_ = lambda_
        self.pool_mode = pool_mode
        self.mcr2 = MCR2Loss(eps=eps, normalize=normalize)

    def _pool_features(self, features: torch.Tensor) -> torch.Tensor:
        """
        池化中间层特征

        参数:
            features: 形状为 (B, N, C) 的特征张量
                B = 批量大小, N = 序列长度 (patch数), C = 通道数

        返回:
            pooled: 形状为 (B, D) 的池化后特征
        """
        if self.pool_mode == "avg":
            # 全局平均池化: (B, N, C) -> (B, C)
            return features.mean(dim=1)
        elif self.pool_mode == "flatten":
            # 展平: (B, N, C) -> (B, N*C)
            return features.flatten(start_dim=1)
        else:
            raise ValueError(f"未知的池化模式: {self.pool_mode}，支持 'avg' 或 'flatten'")

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        计算联合损失

        参数:
            pred: 模型预测 (噪声或速度), 形状 (B, C, H, W)
            target: 真实目标 (噪声或速度), 形状 (B, C, H, W)
            features: 中间层特征, 形状 (B, N, C)

        返回:
            loss: 总损失标量
            info: 包含各项损失和监控指标的字典
        """
        # ---- 扩散重建损失 (MSE) ----
        loss_diff = F.mse_loss(pred, target)

        # ---- MCR² 分散损失 ----
        # 池化中间层特征
        Z = self._pool_features(features)

        # 计算编码率 R(Z)
        coding_rate = self.mcr2(Z)

        # 分散损失 = -R(Z)，取负号以最大化编码率
        loss_disp = -coding_rate

        # ---- 总损失 ----
        loss_total = loss_diff + self.lambda_ * loss_disp

        # ---- 监控信息 ----
        # 表征范数: 监控表征空间的尺度变化 (D&D论文发现加入分散损失后范数显著增大)
        with torch.no_grad():
            rep_norm = Z.norm(dim=1).mean()

        info = {
            "loss_total": loss_total.item(),
            "loss_diff": loss_diff.item(),
            "loss_disp": loss_disp.item(),
            "coding_rate": coding_rate.item(),
            "representation_norm": rep_norm.item(),
        }

        return loss_total, info

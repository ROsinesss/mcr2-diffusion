"""
Diffusion Transformer (DiT) 模型实现
=====================================
基于 Peebles & Xie (2023) 的 DiT 架构:
  "Scalable Diffusion Models with Transformers"

关键组件:
  - PatchEmbed: 将输入图像/潜变量切分为patch序列
  - TimestepEmbedder: 正弦余弦位置编码 + MLP映射时间步
  - LabelEmbedder: 类别标签嵌入(支持CFG随机丢弃)
  - DiTBlock: 带 AdaLN-Zero 调制的 Transformer 块
  - FinalLayer: 最终归一化 + 线性投影

特别修改:
  - forward() 支持 return_features=True，用于提取中间层表征
  - 用于 MCR²-Diffusion 框架中与分散损失结合

参考实现: https://github.com/facebookresearch/DiT
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ============================================================================
# 辅助函数
# ============================================================================

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN 调制: x * (1 + scale) + shift"""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> torch.Tensor:
    """
    生成2D正弦余弦位置编码

    参数:
        embed_dim: 嵌入维度 (必须为偶数)
        grid_size: 网格边长 (共 grid_size² 个位置)

    返回:
        pos_embed: 形状 (grid_size², embed_dim)
    """
    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    grid = torch.meshgrid(grid_h, grid_w, indexing="ij")  # (H, W) 各两个
    grid = torch.stack(grid, dim=0).reshape(2, -1)  # (2, H*W)

    half_dim = embed_dim // 2
    emb_h = _get_1d_sincos_pos_embed(half_dim, grid[0])  # (H*W, D/2)
    emb_w = _get_1d_sincos_pos_embed(half_dim, grid[1])  # (H*W, D/2)
    return torch.cat([emb_h, emb_w], dim=1)  # (H*W, D)


def _get_1d_sincos_pos_embed(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    """1D正弦余弦位置编码"""
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000**omega)  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = torch.outer(pos.double(), omega)  # (M, D/2) 外积
    emb_sin = torch.sin(out)
    emb_cos = torch.cos(out)
    return torch.cat([emb_sin, emb_cos], dim=1).float()  # (M, D)


# ============================================================================
# 核心模块
# ============================================================================

class PatchEmbed(nn.Module):
    """
    图像Patch嵌入层

    将输入图像 (B, C, H, W) 通过卷积切分为patch序列 (B, N, D)
    N = (H/patch_size) * (W/patch_size)
    """

    def __init__(self, input_size: int = 32, patch_size: int = 2,
                 in_channels: int = 3, embed_dim: int = 384):
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.grid_size = input_size // patch_size
        self.num_patches = self.grid_size ** 2

        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, N, D)"""
        x = self.proj(x)  # (B, D, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x


class TimestepEmbedder(nn.Module):
    """
    时间步嵌入器

    使用正弦余弦编码将标量时间步映射为高维向量，
    再经过MLP进一步变换:
        t → sincos_embed → MLP → 嵌入向量
    """

    def __init__(self, hidden_size: int, frequency_embed_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embed_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embed_size = frequency_embed_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        """
        正弦余弦时间步编码 (同Transformer位置编码)

        参数:
            t: 时间步张量 (B,)
            dim: 输出维度
            max_period: 最大周期
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embed_size)
        return self.mlp(t_freq)


class LabelEmbedder(nn.Module):
    """
    类别标签嵌入器 (支持 Classifier-Free Guidance)

    训练时以概率 dropout_prob 随机将标签替换为特殊的"无条件"标记，
    推理时可通过传入 num_classes 索引来触发无条件生成。
    """

    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + int(use_cfg_embedding), hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels: torch.Tensor, force_drop_ids: torch.Tensor = None) -> torch.Tensor:
        """随机/强制将标签替换为无条件标记"""
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels: torch.Tensor, train: bool, force_drop_ids: torch.Tensor = None) -> torch.Tensor:
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        return self.embedding_table(labels)


class Attention(nn.Module):
    """
    多头自注意力模块

    使用 PyTorch 2.0 的 F.scaled_dot_product_attention 实现高效注意力
    """

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # 各 (B, heads, N, head_dim)

        # 使用 PyTorch 2.0 的高效注意力实现 (自动选择Flash/Memory-Efficient)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class Mlp(nn.Module):
    """前馈网络 (FFN): Linear -> GELU -> Linear"""

    def __init__(self, in_features: int, hidden_features: int = None):
        super().__init__()
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class DiTBlock(nn.Module):
    """
    DiT Transformer 块 (AdaLN-Zero 变体)

    结构:
        AdaLN(x, c) -> Attention -> 残差连接
        AdaLN(x, c) -> MLP -> 残差连接

    AdaLN-Zero: 用条件向量c (时间步+类别) 生成 scale, shift, gate 参数,
    gate 初始化为零，使得训练初期每个块为恒等映射。
    """

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim)

        # AdaLN调制参数: 为两个子层各生成 (shift, scale, gate)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: 序列特征 (B, N, D)
            c: 条件向量 (B, D) = 时间步嵌入 + 类别嵌入
        """
        # 生成6个调制参数
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)

        # 注意力子层 (AdaLN-Zero)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))

        # MLP子层 (AdaLN-Zero)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

        return x


class FinalLayer(nn.Module):
    """
    DiT最终层: AdaLN调制 + 线性投影到输出维度

    输出维度 = patch_size² × out_channels
    """

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


# ============================================================================
# DiT 主模型
# ============================================================================

class DiT(nn.Module):
    """
    Diffusion Transformer (DiT) 主模型

    架构流程:
        输入图像 -> PatchEmbed -> + 位置编码
        时间步 t -> TimestepEmbedder -> 条件向量
        类别标签 y -> LabelEmbedder -> 条件向量
        条件向量 c = t_emb + y_emb
        序列tokens通过 N 个 DiTBlock(tokens, c) 处理
        FinalLayer -> unpatchify -> 输出

    MCR²-Diffusion 扩展:
        当 return_features=True 时，在指定层 (feature_layer_idx) 捕获中间表征，
        用于计算编码率分散损失。

    参数:
        input_size (int): 输入图像/潜变量的空间尺寸
        patch_size (int): Patch大小
        in_channels (int): 输入通道数
        hidden_size (int): Transformer隐藏层维度
        depth (int): Transformer块的数量
        num_heads (int): 注意力头数
        mlp_ratio (float): MLP隐藏层维度倍率
        num_classes (int): 条件类别数
        class_dropout_prob (float): CFG标签丢弃概率
        learn_sigma (bool): 是否同时预测方差
    """

    def __init__(
        self,
        input_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        num_classes: int = 10,
        class_dropout_prob: float = 0.1,
        learn_sigma: bool = False,
    ):
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.num_classes = num_classes

        # ---- Patch嵌入 + 位置编码 ----
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size)
        num_patches = self.x_embedder.num_patches

        # ---- 时间步 & 类别嵌入 ----
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)

        # ---- 固定的2D正弦余弦位置编码 ----
        pos_embed = get_2d_sincos_pos_embed(hidden_size, self.x_embedder.grid_size)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0))  # (1, N, D)

        # ---- Transformer块 ----
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)
        ])

        # ---- 最终输出层 ----
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        # ---- 权重初始化 ----
        self._initialize_weights()

    def _initialize_weights(self):
        """DiT权重初始化策略 (遵循官方实现)"""
        # 通用初始化
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(_basic_init)

        # Patch嵌入: Xavier均匀初始化 (作为线性层处理)
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embedder.proj.bias)

        # 时间步嵌入MLP: 正态初始化
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # 类别嵌入表: 正态初始化
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # AdaLN-Zero: 将gate投影的权重和偏置初始化为零
        # 确保训练初期每个DiTBlock近似恒等映射
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

        # 最终层: 线性投影初始化为零
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        将patch序列还原为图像张量

        参数:
            x: (B, N, patch_size² * C_out)

        返回:
            imgs: (B, C_out, H, W)
        """
        c = self.out_channels
        p = self.patch_size
        h = w = self.x_embedder.grid_size

        x = x.reshape(-1, h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(-1, c, h * p, w * p)
        return imgs

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        return_features: bool = False,
        feature_layer_idx: int = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        DiT前向传播

        参数:
            x: 输入图像/潜变量 (B, C, H, W)
            t: 时间步 (B,)
            y: 类别标签 (B,)，整数索引
            return_features: 是否返回中间层特征 (用于MCR²损失)
            feature_layer_idx: 从哪一层提取特征 (从0开始计数)
                默认为 depth//4 - 1 (第一个四分之一位置，D&D论文推荐)

        返回:
            output: 模型预测 (B, C_out, H, W)
            features: 中间层特征 (B, N, D)，仅当 return_features=True 时返回
        """
        # 默认特征提取层: 第一个四分之一位置
        if feature_layer_idx is None:
            feature_layer_idx = self.depth // 4 - 1

        # Patch嵌入 + 位置编码
        x = self.x_embedder(x) + self.pos_embed  # (B, N, D)

        # 条件向量 = 时间步嵌入 + 类别嵌入
        c = self.t_embedder(t) + self.y_embedder(y, self.training)  # (B, D)

        # 逐层前向传播
        features = None
        for i, block in enumerate(self.blocks):
            x = block(x, c)
            # 在指定层捕获中间表征
            if return_features and i == feature_layer_idx:
                features = x  # (B, N, D)

        # 最终层: AdaLN + 线性投影
        x = self.final_layer(x, c)  # (B, N, patch_size²*C_out)

        # 还原为图像格式
        x = self.unpatchify(x)  # (B, C_out, H, W)

        return x, features

    def forward_with_cfg(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cfg_scale: float = 1.5,
    ) -> torch.Tensor:
        """
        Classifier-Free Guidance 推理

        同时计算条件和无条件预测，进行线性外插:
        output = uncond + cfg_scale * (cond - uncond)

        参数:
            x: 输入 (B, C, H, W)
            t: 时间步 (B,)
            y: 类别标签 (B,)
            cfg_scale: CFG强度系数

        返回:
            out: CFG后的预测 (B, C_out, H, W)
        """
        # 拼接一份无条件输入
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out, _ = self.forward(combined, t, y, return_features=False)

        # 分离条件/无条件预测
        cond_out, uncond_out = model_out.chunk(2, dim=0)

        # CFG线性外插
        return uncond_out + cfg_scale * (cond_out - uncond_out)


# ============================================================================
# DiT 模型工厂函数 (预定义配置)
# ============================================================================

def DiT_S_2(**kwargs) -> DiT:
    """DiT-S/2: 小型模型, 适合CIFAR-10调试"""
    return DiT(patch_size=2, hidden_size=384, depth=12, num_heads=6, **kwargs)

def DiT_B_2(**kwargs) -> DiT:
    """DiT-B/2: 基础模型, 适合ImageNet"""
    return DiT(patch_size=2, hidden_size=768, depth=12, num_heads=12, **kwargs)

def DiT_L_2(**kwargs) -> DiT:
    """DiT-L/2: 大型模型"""
    return DiT(patch_size=2, hidden_size=1024, depth=24, num_heads=16, **kwargs)

def DiT_XL_2(**kwargs) -> DiT:
    """DiT-XL/2: 超大型模型"""
    return DiT(patch_size=2, hidden_size=1152, depth=28, num_heads=16, **kwargs)

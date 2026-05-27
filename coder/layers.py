"""
Foundational layers for ArtRestore-Diffusion.

Components shared across the UNet denoising backbone:
  - count_params          : Parameter counting utility
  - TimestepEmbedding     : Sinusoidal timestep → MLP projection
  - ResBlock              : Standard SD-style residual block
  - SpatialAttention      : Self-attention over spatial dimensions
  - Downsample            : Strided conv spatial reduction
  - Upsample              : Nearest-neighbour up + conv
  - GroupNorm32           : GroupNorm with fixed 32 groups
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from config import ArtRestoreConfig


# ═══════════════════════════════════════════════════════════════
# Utility
# ═══════════════════════════════════════════════════════════════

def count_params(model: nn.Module) -> None:
    """Print total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total:,} | Trainable: {trainable:,}")


# ═══════════════════════════════════════════════════════════════
# GroupNorm
# ═══════════════════════════════════════════════════════════════

class GroupNorm32(nn.GroupNorm):
    """GroupNorm with 32 groups (standard for SD)."""

    def __init__(self, channels: int):
        super().__init__(num_groups=min(32, channels), num_channels=channels)


# ═══════════════════════════════════════════════════════════════
# Timestep Embedding
# ═══════════════════════════════════════════════════════════════

class TimestepEmbedding(nn.Module):
    """
    Sinusoidal timestep embedding projected through a 2-layer MLP.

    t: (B,) → (B, dim)
    """

    def __init__(self, dim: int, max_period: int = 10_000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

        half_dim = dim // 2
        self.freqs = nn.Parameter(
            torch.exp(-math.log(max_period) * torch.arange(half_dim) / half_dim),
            requires_grad=False,
        )  # (half_dim,)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (B,) — integer timestep indices
        Returns: (B, dim)
        """
        B = t.shape[0]
        t = t.float()                                             # (B,)
        freqs = self.freqs.unsqueeze(0)                           # (1, half_dim)
        args = t.unsqueeze(-1) * freqs                            # (B, half_dim)
        embedding = torch.cat([args.cos(), args.sin()], dim=-1)   # (B, dim)
        return self.mlp(embedding)                                # (B, dim)


# ═══════════════════════════════════════════════════════════════
# ResBlock (standard SD-style)
# ═══════════════════════════════════════════════════════════════

class ResBlock(nn.Module):
    """
    Standard SD residual block:
      GroupNorm → SiLU → Conv3×3 → +temb → GroupNorm → SiLU → Conv3×3 → +skip

    in_channels, out_channels: channel dims
    temb_channels: timestep embedding dimension
    dropout: dropout rate
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = GroupNorm32(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.temb_proj = nn.Linear(temb_channels, out_channels)

        self.norm2 = GroupNorm32(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Skip connection if channel dim changes
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:    (B, in_channels, H, W) — input features.
            temb: (B, temb_channels) — timestep embedding.

        Returns:
            (B, out_channels, H, W) — residual output, skip connection added.
        """
        B, C, H, W = x.shape

        h = self.norm1(x)                                          # (B, C, H, W)
        h = F.silu(h)                                              # (B, C, H, W)
        h = self.conv1(h)                                          # (B, out_channels, H, W)

        # Add timestep embedding
        temb_out = self.temb_proj(F.silu(temb))                    # (B, out_channels)
        h = h + temb_out[:, :, None, None]                         # (B, out_channels, H, W)

        h = self.norm2(h)                                          # (B, out_channels, H, W)
        h = F.silu(h)                                              # (B, out_channels, H, W)
        h = self.dropout(h)                                        # (B, out_channels, H, W)
        h = self.conv2(h)                                          # (B, out_channels, H, W)

        return h + self.skip(x)                                    # (B, out_channels, H, W)


# ═══════════════════════════════════════════════════════════════
# Spatial Self-Attention
# ═══════════════════════════════════════════════════════════════

class SpatialAttention(nn.Module):
    """
    Multi-head self-attention over spatial dimensions.

    Operates at a fixed channel dim with n_heads * d_head = channels.
    Uses fp32 precision in the attention dot product for numerical safety
    when running in bf16 mode.

    Shape invariants:
        - Batch B ≥ 1; spatial H, W ≥ 1
        - dtype in {float32, bfloat16}; float16 not supported
    """

    def __init__(self, channels: int, n_heads: int, d_head: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.inner_dim = n_heads * d_head
        # QKV projection maps input channels → inner_dim × 3 (no channel constraint)
        self.norm = GroupNorm32(channels)
        self.qkv = nn.Conv1d(channels, self.inner_dim * 3, kernel_size=1)
        self.proj = nn.Conv1d(self.inner_dim, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) — input feature map.

        Returns:
            (B, C, H, W) — attention output, residual already added.
        """
        B, C, H, W = x.shape
        residual = x

        h = self.norm(x)                                           # (B, C, H, W)
        h = h.view(B, C, H * W)                                    # (B, C, N)  N = H*W
        qkv = self.qkv(h)                                          # (B, 3*inner_dim, N)
        q, k, v = qkv.chunk(3, dim=1)                              # each (B, inner_dim, N)

        # Reshape for multi-head attention
        q = q.view(B, self.n_heads, self.d_head, H * W)            # (B, n_heads, d_head, N)
        k = k.view(B, self.n_heads, self.d_head, H * W)            # (B, n_heads, d_head, N)
        v = v.view(B, self.n_heads, self.d_head, H * W)            # (B, n_heads, d_head, N)

        # Transpose for attention: (B, n_heads, N, d_head)
        q = q.transpose(-1, -2).contiguous()                       # (B, n_heads, N, d_head)
        k = k.transpose(-1, -2).contiguous()                       # (B, n_heads, N, d_head)
        v = v.transpose(-1, -2).contiguous()                       # (B, n_heads, N, d_head)

        # Scaled dot-product attention (with float32 safety)
        attn = (q.float() @ k.float().transpose(-2, -1))           # (B, n_heads, N, N)
        attn = attn / math.sqrt(self.d_head)
        attn = attn.softmax(dim=-1).to(x.dtype)                    # (B, n_heads, N, N)
        h = attn @ v                                               # (B, n_heads, N, d_head)

        # Reshape back
        h = h.transpose(-2, -1).contiguous()                       # (B, n_heads, d_head, N)
        h = h.reshape(B, self.inner_dim, H * W)                    # (B, inner_dim, N)
        h = self.proj(h)                                           # (B, C, N)
        h = h.view(B, C, H, W)                                     # (B, C, H, W)

        return residual + h


# ═══════════════════════════════════════════════════════════════
# Downsample / Upsample
# ═══════════════════════════════════════════════════════════════

class Downsample(nn.Module):
    """Strided convolution for spatial downsampling (×0.5)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) — input features.
        Returns:
            (B, C, H/2, W/2) — downsampled features.
        """
        return self.conv(x)


class Upsample(nn.Module):
    """Nearest neighbour upsampling + conv (×2)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) — input features.
        Returns:
            (B, C, 2*H, 2*W) — upsampled features.
        """
        B, C, H, W = x.shape
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")     # (B, C, 2*H, 2*W)
        return self.conv(x)                                        # (B, C, 2*H, 2*W)

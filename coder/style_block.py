"""
Artist Style Injection Block for ArtRestore-Diffusion.

Components:
  - ArtistEmbedding   : Embedding table + contrastive projection
  - ArtistStyleBlock  : Dual injection via AdaLN + cross-attention
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from config import ArtRestoreConfig


class ArtistEmbedding(nn.Module):
    """
    Mapping from artist ID to style embedding vector.

    Provides:
      1. Learned embedding table (n_artists × artist_embed_dim)
      2. Projection MLP for cross-attention injection
    """

    def __init__(self, config: ArtRestoreConfig):
        super().__init__()
        self.embed_dim = config.artist_embed_dim
        self.n_artists = config.n_artists

        # Learned artist embedding table
        self.embedding = nn.Embedding(config.n_artists, config.artist_embed_dim)

        # Null embedding for CFG unconditional pass
        self.null_embedding = nn.Parameter(torch.zeros(1, config.artist_embed_dim))

        # Style projection for cross-attention (K, V)
        self.style_kv_proj = nn.Sequential(
            nn.Linear(config.artist_embed_dim, config.artist_embed_dim * 2),
            nn.SiLU(),
            nn.Linear(config.artist_embed_dim * 2, config.artist_embed_dim * 2),
        )

        # AdaLN parameter prediction (scale + shift per channel)
        self.adaln_proj = nn.Sequential(
            nn.Linear(config.artist_embed_dim, config.artist_embed_dim * 2),
            nn.SiLU(),
            nn.Linear(config.artist_embed_dim * 2, config.artist_embed_dim),
        )

    def forward(
        self,
        artist_ids: torch.Tensor,
        use_null: bool = False,
    ) -> torch.Tensor:
        """
        artist_ids: (B,) — integer indices into embedding table
        use_null:   bool — if True, return null embedding (for CFG unconditional)

        Returns: (B, artist_embed_dim)
        """
        if use_null:
            B = artist_ids.shape[0]
            return self.null_embedding.expand(B, -1)                # (B, embed_dim)

        return self.embedding(artist_ids)                           # (B, embed_dim)


class ArtistStyleBlock(nn.Module):
    """
    Dual-pathway artist style injection:

    1. AdaLN: artist_embed → scale/shift for per-instance normalization
    2. Cross-attention: UNet features (Q) ← artist embedding (K, V)

    Operates on UNet feature maps at attention-supported resolutions.
    Handles varying channel counts via lazy projection initialization.
    """

    def __init__(self, config: ArtRestoreConfig):
        super().__init__()
        self.embed_dim = config.artist_embed_dim
        self.base_channels = config.base_channels

        # Pathway 1: AdaLN — predict scale/shift from style embedding
        self.adaln = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 2),
            nn.SiLU(),
            nn.Linear(self.embed_dim * 2, self.embed_dim * 2),
            nn.SiLU(),
        )
        self.adaln_to_params = nn.Linear(self.embed_dim * 2, 2)

        # Lazy projections for cross-attention (created on first forward for each C)
        self._cross_proj_cache: Dict[int, nn.Module] = {}

        # Pre-compute frequency for timestep embedding slicing
        half_dim = config.base_channels * 2  # temb_channels // 2
        self.temb_slice = half_dim

    def _get_cross_proj(self, C: int, device: torch.device, dtype: torch.dtype) -> nn.Module:
        """Lazy initialization of K,V projection for a given channel count C."""
        if C not in self._cross_proj_cache:
            proj = nn.Linear(self.embed_dim, C * 2).to(device=device, dtype=dtype)
            nn.init.normal_(proj.weight, std=0.02)
            nn.init.zeros_(proj.bias)
            self._cross_proj_cache[C] = proj
        return self._cross_proj_cache[C]

    def forward(
        self,
        h: torch.Tensor,
        artist_embed: torch.Tensor,
        t_embed: torch.Tensor,
    ) -> torch.Tensor:
        """
        h:            (B, C, H, W) — UNet feature map
        artist_embed: (B, D_artist) — artist style embedding
        t_embed:      (B, D_time)   — timestep embedding

        Returns: (B, C, H, W) — style-modulated features
        """
        B, C, H, W = h.shape

        # ── Pathway 1: AdaLN ──────────────────────────────────────
        style_combined = artist_embed + t_embed[:, :self.embed_dim]  # (B, D_artist)

        adaln_hidden = self.adaln(style_combined)                    # (B, D_artist*2)
        scale_shift = self.adaln_to_params(adaln_hidden)             # (B, 2)
        scale = scale_shift[:, 0:1, None, None]                      # (B, 1, 1, 1)
        shift = scale_shift[:, 1:2, None, None]                      # (B, 1, 1, 1)

        # Per-instance normalization (mean/std over spatial dims per channel)
        mean = h.mean(dim=[2, 3], keepdim=True)                      # (B, C, 1, 1)
        var = h.var(dim=[2, 3], keepdim=True, unbiased=False)        # (B, C, 1, 1)
        h_norm = (h - mean) / (var + 1e-5).sqrt()                    # (B, C, H, W)

        h_adaln = scale * h_norm.float() + shift.float()             # (B, C, H, W)
        h_adaln = h_adaln.to(h.dtype)

        # ── Pathway 2: Cross-Attention (at actual channel dim C) ───
        # Flatten spatial dimensions: (B, C, H, W) → (B, N, C)
        h_flat = h_adaln.view(B, C, H * W).transpose(-1, -2)        # (B, N, C)

        # Q: UNet features (no projection needed — already at dim C)
        q = h_flat                                                    # (B, N, C)

        # K, V: project artist embedding to dim C (lazy for varying C)
        kv_proj = self._get_cross_proj(C, h.device, h.dtype)
        kv = kv_proj(artist_embed)                                    # (B, C*2)
        k, v = kv.chunk(2, dim=-1)                                    # each (B, C)
        k = k.unsqueeze(1)                                            # (B, 1, C)
        v = v.unsqueeze(1)                                            # (B, 1, C)

        # Scaled dot-product attention (float32 safety)
        scale_factor = math.sqrt(C)
        attn = (q.float() @ k.float().transpose(-2, -1)) / scale_factor  # (B, N, 1)
        attn = F.softmax(attn, dim=1).to(h.dtype)                      # (B, N, 1)
        attn_out = attn * v                                             # (B, N, C)

        attn_out = attn_out.transpose(-1, -2).reshape(B, C, H, W)      # (B, C, H, W)

        # ── Combine: residual with AdaLN path + cross-attention ──
        return h_adaln + attn_out                                      # (B, C, H, W)

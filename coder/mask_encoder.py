"""
Mask-Adaptive Conditioning Module for ArtRestore-Diffusion.

Components:
  - MaskEncoder: Lightweight CNN processing mask at multiple scales
                 → FiLM scale/shift per UNet resolution
  - MaskFiLM    : Feature-wise Linear Modulation (γ * h + β)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from config import ArtRestoreConfig
from layers import GroupNorm32


class MaskEncoder(nn.Module):
    """
    Multi-scale mask encoder producing FiLM parameters at 4 resolution levels.

    Processes a damage mask through 4 strided conv layers. Each layer outputs
    a pair (film_scale, film_shift) used to modulate UNet features at that
    spatial scale.

    Mask: (B, 1, H, W) → List of 4 Tuples (film_scale, film_shift, (h, w))
    """

    def __init__(self, config: ArtRestoreConfig):
        super().__init__()
        dim = config.mask_encoder_dim
        n_layers = config.mask_encoder_layers
        film_dim = config.film_embed_dim

        self.n_layers = n_layers
        self.dim = dim

        # Progressive downsampling encoder
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n_layers):
            in_ch = 1 if i == 0 else dim
            conv = nn.Conv2d(in_ch, dim, kernel_size=3, stride=2, padding=1)
            self.convs.append(conv)
            self.norms.append(GroupNorm32(dim))

        # FiLM prediction heads (one per scale)
        self.to_scale = nn.ModuleList([
            nn.Conv2d(dim, film_dim, kernel_size=1) for _ in range(n_layers)
        ])
        self.to_shift = nn.ModuleList([
            nn.Conv2d(dim, film_dim, kernel_size=1) for _ in range(n_layers)
        ])

    def forward(self, mask: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        mask: (B, 1, H, W) — binary or continuous damage mask

        Returns: list of 4 tuples, each (film_scale, film_shift):
            film_scale: (B, film_embed_dim, H/2^(i+1), W/2^(i+1))
            film_shift: (B, film_embed_dim, H/2^(i+1), W/2^(i+1))
        """
        B, _, H, W = mask.shape
        features = []

        h = mask
        for i in range(self.n_layers):
            h = self.convs[i](h)                                   # (B, dim, H/2^(i+1), W/2^(i+1))
            h = self.norms[i](h)                                   # (B, dim, H/2^(i+1), W/2^(i+1))
            h = F.silu(h)                                          # (B, dim, H/2^(i+1), W/2^(i+1))

            film_scale = self.to_scale[i](h)                       # (B, film_dim, H/2^(i+1), W/2^(i+1))
            film_shift = self.to_shift[i](h)                       # (B, film_dim, H/2^(i+1), W/2^(i+1))

            features.append((film_scale, film_shift))

        return features


class MaskFiLM(nn.Module):
    """
    Apply FiLM modulation: γ * h + β

    FiLM params are spatially interpolated and then averaged across
    the film_dim channel dimension to produce scalar per-location
    scale/shift that broadcast across all feature channels.
    """

    def forward(
        self,
        h: torch.Tensor,
        film_scale: torch.Tensor,
        film_shift: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply FiLM modulation: γ * h + β, damage-type agnostic.

        The same module handles binary (crack, scratch, hole), continuous (fade),
        and rectangular (text overlay) masks — all are valid spatial inputs to the
        mask encoder CNN.

        Args:
            h:          (B, C, H_feat, W_feat) — UNet feature map.
            film_scale: (B, film_dim, H_film, W_film) — FiLM scale from mask encoder.
            film_shift: (B, film_dim, H_film, W_film) — FiLM shift from mask encoder.

        Returns:
            (B, C, H_feat, W_feat) — modulated features, residual NOT yet added.
        """
        B, C, Hf, Wf = h.shape

        # Interpolate FiLM params to match feature resolution
        if film_scale.shape[-2:] != (Hf, Wf):
            film_scale = F.interpolate(
                film_scale, size=(Hf, Wf), mode="bilinear", align_corners=False
            )                                                      # (B, film_dim, Hf, Wf)
            film_shift = F.interpolate(
                film_shift, size=(Hf, Wf), mode="bilinear", align_corners=False
            )                                                      # (B, film_dim, Hf, Wf)

        # Average across film_dim to get scalar per-location scale/shift
        # This broadcast across all C channels, avoiding channel-dim mismatch
        film_scale = film_scale.mean(dim=1, keepdim=True)          # (B, 1, Hf, Wf)
        film_shift = film_shift.mean(dim=1, keepdim=True)          # (B, 1, Hf, Wf)

        return film_scale * h + film_shift                         # (B, C, Hf, Wf)

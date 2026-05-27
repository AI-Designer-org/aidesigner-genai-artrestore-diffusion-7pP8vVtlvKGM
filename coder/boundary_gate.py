"""
Boundary Seam Gating for ArtRestore-Diffusion.

Learned per-pixel blending at mask boundaries to prevent visible seams
where restored content meets preserved content.

Components:
  - BoundaryGate: Predicts blend weight from local features + distance map
  - distance_transform: Compute distance from each pixel to nearest mask edge
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from config import ArtRestoreConfig


class BoundaryGate(nn.Module):
    """
    Learned per-pixel blending at mask boundaries.

    For pixels within `boundary_width` of the mask edge, predicts a blend
    weight that interpolates between the original feature and a smoothed
    (blurred) version. Far from the boundary, the gate passes features
    through unchanged.

    Design rationale:
      - blend_weight near 0 at boundary → strong smoothing (interpolation)
      - blend_weight near 1 far from boundary → identity (no change)
    """

    def __init__(self, config: ArtRestoreConfig):
        super().__init__()
        self.boundary_width = config.boundary_width
        self.base_channels = config.base_channels
        self.hidden_dim = config.gate_hidden_dim

        # Gate conv layers (fixed hidden and output, lazy first conv)
        # First conv's in_channels is C+2 where C varies; created lazily in forward
        self.conv2 = nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(self.hidden_dim, 1, kernel_size=3, padding=1)
        self.act = nn.SiLU()

        # Initialize bias of final conv to predict blend_weight ≈ 0.3
        with torch.no_grad():
            self.conv3.bias.fill_(-0.85)  # sigmoid(-0.85) ≈ 0.3

        # Cache for lazy first conv
        self._conv1 = None

        # Smoothing convolution (fixed Gaussian blur)
        self.register_buffer("gaussian_kernel", self._make_gaussian_kernel(
            kernel_size=min(config.boundary_width // 2 * 2 + 1, 15),
            sigma=config.boundary_width / 4.0,
        ))

    def _get_conv1(self, C: int, device: torch.device, dtype: torch.dtype) -> nn.Conv2d:
        """Lazy first conv that adapts to varying channel count C."""
        if self._conv1 is None or self._conv1.in_channels != C + 2:
            self._conv1 = nn.Conv2d(C + 2, self.hidden_dim, kernel_size=3, padding=1
                                     ).to(device=device, dtype=dtype)
        return self._conv1

    def _make_gaussian_kernel(self, kernel_size: int, sigma: float) -> torch.Tensor:
        """Create a 2D Gaussian blur kernel."""
        if kernel_size % 2 == 0:
            kernel_size += 1  # ensure odd
        ax = torch.arange(kernel_size).float() - kernel_size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, kernel_size, kernel_size)         # (1, 1, K, K)
        return kernel

    def forward(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        distance_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply learned per-pixel blending at mask boundaries.

        Pixels within boundary_width of the mask edge are blended between
        original features and Gaussian-blurred features based on a learned
        per-pixel blend weight. Pixels far from the boundary pass through
        unchanged (blend_weight ≈ 1).

        Args:
            h:            (B, C, H, W) — UNet feature map.
            mask:         (B, 1, H, W) — damage mask (resized to feature resolution).
            distance_map: (B, 1, H, W) — distance to nearest mask edge.

        Returns:
            (B, C, H, W) — gated features, residual NOT yet added by this module
                          (the calling ArtRestoreBlock handles the residual).

        Shape invariants:
            - h, mask, distance_map must share spatial dimensions (H, W)
            - mask values in [0, 1] (binary or continuous)
            - distance_map ≥ 0 for damaged pixels, 0 for intact
        """
        B, C, H, W = h.shape

        # ── Step 1: Identify gate zone ──────────────────────────────
        # Pixels within boundary_width of mask edge
        gate_zone = (distance_map < self.boundary_width).float()     # (B, 1, H, W)

        # ── Step 2: Predict blend weight ────────────────────────────
        gate_input = torch.cat([h, mask, distance_map], dim=1)       # (B, C+2, H, W)
        conv1 = self._get_conv1(C, h.device, h.dtype)
        blend_logits = self.conv3(self.act(self.conv2(self.act(conv1(gate_input)))))
                                                                      # (B, 1, H, W)
        blend_weight = torch.sigmoid(blend_logits)                   # (B, 1, H, W) in [0, 1]

        # ── Step 3: Smooth features ─────────────────────────────────
        # Apply Gaussian blur to feature map
        h_smoothed = self._gaussian_blur(h)                          # (B, C, H, W)

        # ── Step 4: Blend ───────────────────────────────────────────
        # Within gate_zone: interpolate between smoothed and original
        # Outside gate_zone: identity (blend_weight ≈ 1)
        blend_mask = gate_zone * (1.0 - blend_weight)                # (B, 1, H, W)
        h_gated = h * (1.0 - blend_mask) + h_smoothed * blend_mask   # (B, C, H, W)

        return h_gated

    def _gaussian_blur(self, x: torch.Tensor) -> torch.Tensor:
        """Apply adaptive Gaussian blur to each channel independently."""
        B, C, H, W = x.shape
        # Use a kernel size that fits within the spatial dimensions
        K = min(self.gaussian_kernel.shape[-1], max(3, H // 2 * 2 + 1, W // 2 * 2 + 1))
        if K % 2 == 0:
            K -= 1
        sigma = max(1.0, K / 4.0)

        if K < 3 or K > H or K > W:
            # Feature map too small for meaningful blur; return as-is
            return x

        # Create kernel dynamically to match spatial size
        ax = torch.arange(K, device=x.device, dtype=x.dtype).float() - K // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, K, K)                               # (1, 1, K, K)

        pad = K // 2
        x_reshaped = x.reshape(1, B * C, H, W)                         # (1, B*C, H, W)
        padded = F.pad(x_reshaped, (pad, pad, pad, pad), mode="reflect")
        kernel_expanded = kernel.expand(B * C, 1, -1, -1)              # (B*C, 1, K, K)
        blurred = F.conv2d(padded, kernel_expanded, groups=B * C)      # (1, B*C, H, W)
        return blurred.reshape(B, C, H, W)                              # (B, C, H, W)

    def _get_padding(self) -> Tuple[int, int, int, int]:
        """Compute padding for the Gaussian kernel to preserve size."""
        K = self.gaussian_kernel.shape[-1]
        pad = K // 2
        return (pad, pad, pad, pad)


def distance_transform(mask: torch.Tensor) -> torch.Tensor:
    """
    Compute the distance from each pixel to the nearest mask edge.

    Uses a multi-step approach with erosion to find the boundary,
    then computes L1 distance via convolution-based approximation.

    mask: (B, 1, H, W) — binary mask (1=damaged, 0=intact)

    Returns: (B, 1, H, W) — distance map (pixels from nearest edge)
    """
    B, _, H, W = mask.shape
    device = mask.device

    # Find mask edge: pixels that differ from their neighbours
    # Use a simple laplacian-like approach
    kernel = torch.tensor([[[[0, 1, 0], [1, 0, 1], [0, 1, 0]]]],
                          dtype=mask.dtype, device=device)            # (1, 1, 3, 3)
    neighbor_sum = F.conv2d(mask, kernel, padding=1)                 # (B, 1, H, W)

    # Edge pixels: damaged pixels (mask=1) with at least one intact neighbor
    edge = (mask > 0.5).float() * (neighbor_sum < 4.0).float()       # (B, 1, H, W)

    # Compute distance to nearest edge using multiple dilation steps
    distance = torch.zeros_like(mask)                                 # (B, 1, H, W)
    current = edge.clone()

    # Iterative dilation to compute approximate distance transform
    # For small boundary_width (≤16), this is efficient enough
    max_dist = 64  # cap for safety
    for d in range(1, max_dist + 1):
        # Check which unmasked pixels have been reached
        newly_reached = current * (distance == 0).float() * (mask > 0.5).float()
        distance = distance + newly_reached * d

        # Dilate current edge
        current = F.conv2d(current, kernel.expand(1, 1, 3, 3), padding=1)
        current = (current > 0).float()

        # Stop if all damaged pixels have been assigned
        if (distance > 0).sum() >= (mask > 0.5).sum():
            break

    # For intact pixels (mask=0), distance is 0
    distance = distance * mask

    return distance                                                   # (B, 1, H, W)

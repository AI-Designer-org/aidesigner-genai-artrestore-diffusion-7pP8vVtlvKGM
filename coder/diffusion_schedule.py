"""
Noise scheduler and DDIM sampling for ArtRestore-Diffusion.

Provides:
  - NoiseScheduler: Linear beta schedule, q_sample, DDIM step
"""

import math
import torch
from typing import Tuple
from config import ArtRestoreConfig


class NoiseScheduler:
    """
    Linear beta schedule (standard SD) with DDIM sampling.

    All alpha/beta tensors are (timesteps,) buffers.
    """

    def __init__(self, config: ArtRestoreConfig):
        self.config = config

        # Linear beta schedule
        betas = torch.linspace(config.beta_start, config.beta_end, config.timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)                        # (T,)
        self.register_buffer("alphas", alphas)                      # (T,)
        self.register_buffer("alphas_cumprod", alphas_cumprod)      # (T,)

        # Pre-compute useful values
        self.register_buffer(
            "sqrt_alphas_cumprod", alphas_cumprod.sqrt()
        )                                                          # (T,)
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt()
        )                                                          # (T,)

    def register_buffer(self, name: str, tensor: torch.Tensor):
        """Register as attribute (not as nn.Module buffer since this is not an nn.Module)."""
        setattr(self, name, tensor)

    def to(self, device: torch.device):
        """Move all buffers to device."""
        for name in ["betas", "alphas", "alphas_cumprod",
                     "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod"]:
            setattr(self, name, getattr(self, name).to(device))
        return self

    # ─────────────────────────────────────────────────────────────
    # Forward process (noising)
    # ─────────────────────────────────────────────────────────────

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward diffusion: x0 → x_t = sqrt(ᾱ_t) * x0 + sqrt(1 - ᾱ_t) * ε

        x0:    (B, C, H, W) — clean latent
        t:     (B,) — integer timestep indices
        noise: (B, C, H, W) — Gaussian noise
        Returns: (B, C, H, W)
        """
        B, C, H, W = x0.shape
        # Gather per-sample alpha cumprod
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t]                # (B,)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t]      # (B,)

        # Reshape for broadcasting
        sqrt_alpha_bar = sqrt_alpha_bar[:, None, None, None]        # (B, 1, 1, 1)
        sqrt_one_minus = sqrt_one_minus[:, None, None, None]        # (B, 1, 1, 1)

        return sqrt_alpha_bar * x0 + sqrt_one_minus * noise         # (B, C, H, W)

    # ─────────────────────────────────────────────────────────────
    # DDIM sampling step
    # ─────────────────────────────────────────────────────────────

    def ddim_step(
        self,
        z_t: torch.Tensor,
        noise_pred: torch.Tensor,
        t: torch.Tensor,
        t_prev: torch.Tensor,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """
        Single DDIM denoising step: z_t → z_{t-1}.

        Implements: z_{t-1} = √ᾱ_{t-1} * (z_t - √(1-ᾱ_t) * ε_θ) / √ᾱ_t
                             + √(1-ᾱ_{t-1} - σ²) * ε_θ
                             + σ * ε_t

        where σ = η * √((1-ᾱ_{t-1}) / (1-ᾱ_t)) * √(1-ᾱ_t / ᾱ_{t-1})
        For DDIM (η=0), σ=0 and the last term disappears.

        Uses fp32 precision in the x0_pred division for numerical safety.
        Clamps sigma to [0, 1] to prevent numerical instability.

        Args:
            z_t:        (B, C, H, W) — noisy latent at timestep t
            noise_pred: (B, C, H, W) — predicted noise ε_θ
            t:          (B,) — current timestep
            t_prev:     (B,) — previous timestep (t-1 or strided)
            eta:        stochasticity (0.0 for deterministic DDIM)

        Returns:
            (B, C, H, W) — denoised latent at t_prev. When eta=0, deterministic.

        Shape invariants:
            - z_t and noise_pred must have the same shape
            - t and t_prev must be same-length integer tensors
            - dtype in {float32, bfloat16}; uses fp32 internally for safety
        """
        B, C, H, W = z_t.shape

        # Gather schedule values
        alpha_bar = self.alphas_cumprod[t]                          # (B,)
        alpha_bar_prev = self.alphas_cumprod[t_prev]                # (B,)

        # Reshape for broadcasting
        alpha_bar = alpha_bar[:, None, None, None]                  # (B, 1, 1, 1)
        alpha_bar_prev = alpha_bar_prev[:, None, None, None]        # (B, 1, 1, 1)

        # Predict x0 (clean latent)
        # x0_pred = (z_t - √(1-ᾱ_t) * ε_θ) / √ᾱ_t
        sqrt_alpha_bar = alpha_bar.sqrt()                           # (B, 1, 1, 1)
        sqrt_one_minus = (1.0 - alpha_bar).sqrt()                   # (B, 1, 1, 1)

        # Float32 safety for division
        x0_pred = (z_t.float() - sqrt_one_minus.float() * noise_pred.float()) \
                  / sqrt_alpha_bar.float()                           # (B, C, H, W)
        x0_pred = x0_pred.to(z_t.dtype)                             # (B, C, H, W)

        # Direction pointing to z_t
        # direction = √(1-ᾱ_{t-1} - σ²) * ε_θ
        sigma = eta * torch.sqrt(
            (1.0 - alpha_bar_prev) / (1.0 - alpha_bar + 1e-8)
        ) * torch.sqrt(1.0 - alpha_bar / alpha_bar_prev + 1e-8)     # (B, 1, 1, 1)

        # Clamp sigma for numerical safety
        sigma = sigma.clamp(0.0, 1.0)

        coeff = (1.0 - alpha_bar_prev - sigma**2).clamp(min=0.0).sqrt()

        z_t_prev = (
            alpha_bar_prev.sqrt() * x0_pred
            + coeff * noise_pred
        )                                                           # (B, C, H, W)

        # Add stochastic noise (if eta > 0)
        if eta > 0:
            z_t_prev = z_t_prev + sigma * torch.randn_like(z_t_prev)

        return z_t_prev.to(z_t.dtype)                              # (B, C, H, W)

    # ─────────────────────────────────────────────────────────────
    # DDIM sampling schedule (strided subsequence)
    # ─────────────────────────────────────────────────────────────

    def get_ddim_schedule(self, num_steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create a strided subsequence of timesteps for DDIM sampling.

        Returns:
            ts:      (num_steps,) — timesteps in descending order [T-1, ..., 0]
            ts_prev: (num_steps,) — previous timesteps [T-1-s, ..., -1]
                                   (t_prev = -1 means fully denoised)
        """
        step_ratio = self.config.timesteps // num_steps
        ts = torch.arange(0, self.config.timesteps, step_ratio)     # (num_steps,)
        ts = ts.flip(0)                                             # descending
        ts_prev = torch.cat([ts[1:], torch.tensor([-1])])           # shift by 1

        return ts, ts_prev

    # ─────────────────────────────────────────────────────────────
    # Predicted original latent (for style loss)
    # ─────────────────────────────────────────────────────────────

    def predict_x0(
        self,
        z_t: torch.Tensor,
        noise_pred: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute predicted clean latent x0 from z_t and noise prediction.

        x0_pred = (z_t - √(1-ᾱ_t) * ε_θ) / √ᾱ_t

        z_t:        (B, C, H, W)
        noise_pred: (B, C, H, W)
        t:          (B,)
        Returns:    (B, C, H, W)
        """
        alpha_bar = self.alphas_cumprod[t]                          # (B,)
        alpha_bar = alpha_bar[:, None, None, None]                  # (B, 1, 1, 1)

        sqrt_alpha_bar = alpha_bar.sqrt()
        sqrt_one_minus = (1.0 - alpha_bar).sqrt()

        x0_pred = (z_t.float() - sqrt_one_minus.float() * noise_pred.float()) \
                  / sqrt_alpha_bar.float()
        return x0_pred.to(z_t.dtype)                               # (B, C, H, W)

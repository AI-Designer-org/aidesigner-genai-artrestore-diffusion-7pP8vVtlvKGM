"""
Inference pipeline for ArtRestore-Diffusion.

Provides:
  - ArtRestorePipeline: Full restoration + attribution pipeline
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from config import ArtRestoreConfig
from model import ArtRestoreModel
from diffusion_schedule import NoiseScheduler
from boundary_gate import distance_transform
from attribution import AttributionRenderer
from exemplar_memory import ExemplarMemoryBank
from layers import count_params


class ArtRestorePipeline:
    """
    End-to-end restoration pipeline.

    Usage:
        pipeline = ArtRestorePipeline(model, noise_scheduler, config)
        restored, attribution = pipeline.restore(
            damaged_img, mask, artist_id, exemplar_bank
        )
    """

    def __init__(
        self,
        model: ArtRestoreModel,
        noise_scheduler: NoiseScheduler,
        config: ArtRestoreConfig,
        device: torch.device = torch.device("cpu"),
    ):
        self.model = model.to(device).eval()
        self.noise_scheduler = noise_scheduler.to(device)
        self.config = config
        self.device = device
        self.attribution_renderer = AttributionRenderer(config)

    @torch.no_grad()
    def restore(
        self,
        damaged_img: torch.Tensor,
        mask: torch.Tensor,
        artist_id: torch.Tensor,
        exemplar_bank: Optional[ExemplarMemoryBank] = None,
        return_attn: bool = True,
        use_cfg: bool = True,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Restore a damaged artwork.

        damaged_img: (B, 3, H, W) — RGB, normalized to [-1, 1]
        mask:        (B, 1, H, W) — 1=damaged (to restore), 0=intact
        artist_id:   (B,) — artist index
        exemplar_bank: ExemplarMemoryBank or None
        return_attn: bool — extract attribution maps
        use_cfg:     bool — apply classifier-free guidance

        Returns:
            restored_img: (B, 3, H, W)
            attribution: dict with attribution maps
        """
        B, _, H, W = damaged_img.shape

        # ── 1. VAE encode ────────────────────────────────────────────
        z_damaged = self.model.encode(damaged_img)                     # (B, 4, Hl, Wl)
        Hl, Wl = z_damaged.shape[-2], z_damaged.shape[-1]

        # Resize mask to latent resolution
        mask_latent = F.interpolate(
            mask, size=(Hl, Wl), mode="nearest",
        )                                                              # (B, 1, Hl, Wl)

        # ── 2. Pre-compute conditioning ──────────────────────────────
        distance_map = distance_transform(mask)                         # (B, 1, H, W)

        # Pre-compute exemplar bank retrieval for all UNet layers
        bank_keys_list, bank_vals_list = self._prepare_exemplar_retrieval(
            artist_id, exemplar_bank, Hl, Wl,
        )

        # ── 3. Initialise noisy latent ───────────────────────────────
        z_t = torch.randn_like(z_damaged)                               # (B, 4, Hl, Wl)
        # Replace known regions with encoded damaged image
        z_t = z_damaged * (1.0 - mask_latent) + z_t * mask_latent       # (B, 4, Hl, Wl)

        # ── 4. DDIM Sampling ─────────────────────────────────────────
        # Get strided timestep schedule
        ts, ts_prev = self.noise_scheduler.get_ddim_schedule(
            self.config.sampling_steps,
        )
        ts = ts.to(self.device)
        ts_prev = ts_prev.to(self.device)

        all_attn_weights = []

        for step_idx in range(len(ts)):
            t = ts[step_idx].expand(B)                                 # (B,)
            t_prev = ts_prev[step_idx].expand(B)                       # (B,)

            # Noise prediction via UNet
            if use_cfg:
                noise_pred, attn_w = self._cfg_forward(
                    z_t, t, mask, artist_id, bank_keys_list, bank_vals_list,
                    distance_map, return_attn,
                )
            else:
                noise_pred, attn_w = self.model(
                    z_t, t, mask, artist_id,
                    bank_keys_list=bank_keys_list,
                    bank_vals_list=bank_vals_list,
                    distance_map=distance_map,
                    return_attn=return_attn,
                )
                noise_pred = noise_pred[0] if isinstance(noise_pred, tuple) else noise_pred

            # Collect attention weights at extraction steps
            if return_attn and attn_w:
                all_attn_weights.append(attn_w)

            # DDIM step
            z_t = self.noise_scheduler.ddim_step(
                z_t, noise_pred, t, t_prev, eta=0.0,
            )                                                           # (B, 4, Hl, Wl)

            # Re-apply known regions at each step
            z_t = z_damaged * (1.0 - mask_latent) + z_t * mask_latent

        # ── 5. Decode ────────────────────────────────────────────────
        restored_latent = z_t                                           # (B, 4, Hl, Wl)
        restored_img = self.model.decode(restored_latent)               # (B, 3, H, W)

        # ── 6. Render Attribution Maps ───────────────────────────────
        attribution = {}
        if return_attn and all_attn_weights:
            # Average attention across all DDIM steps
            avg_attn_per_layer = []
            n_steps = len(all_attn_weights)

            for layer_idx in range(len(all_attn_weights[0])):
                layer_weights = [
                    all_attn_weights[step][layer_idx]
                    for step in range(n_steps)
                    if all_attn_weights[step][layer_idx] is not None
                ]
                if layer_weights:
                    avg = torch.stack(layer_weights, dim=0).mean(dim=0)
                    avg_attn_per_layer.append(avg)
                else:
                    avg_attn_per_layer.append(None)

            attribution = self.attribution_renderer.render(
                attn_weights_list=avg_attn_per_layer,
                bank_meta_list=None,
                mask=mask,
                img_size=(H, W),
            )

        # Style certificate placeholder
        attribution["restored_img"] = restored_img
        attribution["restored_latent"] = restored_latent

        return restored_img, attribution

    def _cfg_forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        artist_id: torch.Tensor,
        bank_keys_list: Optional[List[torch.Tensor]],
        bank_vals_list: Optional[List[torch.Tensor]],
        distance_map: torch.Tensor,
        return_attn: bool,
    ) -> Tuple[torch.Tensor, List]:
        """
        Classifier-free guidance forward pass.

        Returns: (guided_noise_pred, attn_weights)
        """
        B = z_t.shape[0]

        # Conditional pass
        noise_cond, attn_cond = self.model(
            z_t, t, mask, artist_id,
            bank_keys_list=bank_keys_list,
            bank_vals_list=bank_vals_list,
            distance_map=distance_map,
            return_attn=return_attn,
        )

        # Unconditional pass (null artist embedding)
        # Create null artist IDs (we handle this inside the model via use_null)
        noise_uncond, _ = self.model(
            z_t, t, mask, artist_id,
            bank_keys_list=None,              # no exemplar for unconditional
            bank_vals_list=None,
            distance_map=distance_map,
            return_attn=False,
        )

        # Apply CFG: eps_cfg = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
        noise_pred = noise_uncond + self.config.cfg_scale \
                     * (noise_cond - noise_uncond)                     # (B, 4, Hl, Wl)

        return noise_pred, attn_cond

    def _prepare_exemplar_retrieval(
        self,
        artist_id: torch.Tensor,
        exemplar_bank: Optional[ExemplarMemoryBank],
        Hl: int,
        Wl: int,
    ) -> Tuple[Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        """
        Pre-compute exemplar retrieval for all UNet layers that need it.

        For each sample, retrieves top-k bank items for each spatial location
        at the appropriate UNet resolutions.
        """
        if exemplar_bank is None:
            return None, None

        B = artist_id.shape[0]
        k = self.config.n_exemplar_neighbors
        D = self.config.exemplar_dim

        # Determine which UNet spatial resolutions need exemplar memory
        attn_res = [r for r in self.config.attn_resolutions
                    if r <= max(self.config.attn_resolutions)]

        keys_list = []
        vals_list = []

        for target_res in attn_res:
            # Spatial resolution at this UNet level
            # For a latent of size Hl, after level downsamples:
            # spatial_h = Hl / (2^level)
            # We want the resolution that matches target_res
            level = int(math.log2(Hl // target_res)) if target_res <= Hl else 0

            if level < 0 or target_res > Hl:
                continue

            spatial_h = Hl // (2 ** level) if level >= 0 else Hl
            spatial_w = Wl // (2 ** level) if level >= 0 else Wl
            Nq = spatial_h * spatial_w

            # For each sample, retrieve from bank
            level_keys = []
            level_vals = []

            for b in range(B):
                aid = artist_id[b].item()
                queries = torch.randn(1, Nq, D, device=self.device)

                rk, rv, _ = exemplar_bank.ann_search(queries, aid, k=k)
                level_keys.append(rk)
                level_vals.append(rv)

            keys_list.append(torch.cat(level_keys, dim=0))             # (B, Nq, k, D)
            vals_list.append(torch.cat(level_vals, dim=0))

        return keys_list if keys_list else None, vals_list if vals_list else None

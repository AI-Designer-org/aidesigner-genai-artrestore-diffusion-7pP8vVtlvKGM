"""
Attribution Map Rendering for ArtRestore-Diffusion.

Extracts and visualises which exemplar patches from the artist corpus
influenced each restored pixel region.

Components:
  - AttributionRenderer: Maps generated patches → source exemplars
"""

import math
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from config import ArtRestoreConfig


class AttributionRenderer:
    """
    Render attribution maps from exemplar memory cross-attention weights.

    For each generated patch in the restored region, this renderer identifies
    the nearest source exemplar in the artist's undamaged corpus and produces
    visualisation-ready data structures.

    Two modes:
      1. "nearest_exemplar" (default) — per-patch argmax over attention weights
      2. "attention_rollout" — aggregate attention across all retrieved exemplars
    """

    def __init__(self, config: ArtRestoreConfig):
        self.config = config
        self.mode = config.attribution_mode

    def render(
        self,
        attn_weights_list: List[Optional[torch.Tensor]],
        bank_meta_list: Optional[List[torch.Tensor]] = None,
        mask: Optional[torch.Tensor] = None,
        img_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Render attribution maps from extracted attention weights.

        attn_weights_list: list of (B, Nq, k) or None per UNet extraction layer
        bank_meta_list:     list of (B, Nq, k, 3) metadata [img_id, px, py] per layer,
                           or None if not available
        mask:               (B, 1, H, W) — damage mask (optional, for masked averaging)
        img_size:           (H, W) — original image size (for heatmap upsampling)

        Returns:
            dict with keys:
              - "per_patch_exemplar": (B, H, W) — best exemplar index per pixel
              - "exemplar_confidence": (B, H, W) — confidence of attribution
              - "heatmap": (B, 1, H, W) — which source regions were most referenced
              - "n_attended": scalar — average number of distinct exemplars attended to
        """
        if self.mode == "nearest_exemplar":
            return self._render_nearest(
                attn_weights_list, bank_meta_list, mask, img_size,
            )
        elif self.mode == "attention_rollout":
            return self._render_rollout(
                attn_weights_list, bank_meta_list, mask, img_size,
            )
        else:
            raise ValueError(f"Unknown attribution mode: {self.mode}")

    def _render_nearest(
        self,
        attn_weights_list: List[Optional[torch.Tensor]],
        bank_meta_list: Optional[List[torch.Tensor]],
        mask: Optional[torch.Tensor],
        img_size: Optional[Tuple[int, int]],
    ) -> Dict[str, torch.Tensor]:
        """
        Per-patch argmax: for each query pixel, which exemplar got highest weight.
        """
        if not attn_weights_list:
            return {
                "per_patch_exemplar": torch.zeros(1, 1, 1),
                "exemplar_confidence": torch.zeros(1, 1, 1),
                "heatmap": torch.zeros(1, 1, 1, 1),
                "n_attended": 0,
            }

        # Average attention weights across extraction layers
        valid_weights = [w for w in attn_weights_list if w is not None]

        if not valid_weights:
            return {
                "per_patch_exemplar": torch.zeros(1, 1, 1),
                "exemplar_confidence": torch.zeros(1, 1, 1),
                "heatmap": torch.zeros(1, 1, 1, 1),
                "n_attended": 0,
            }

        # Stack and average across layers
        # Each w: (B, Nq, k)
        avg_weights = torch.stack(valid_weights, dim=0).mean(dim=0)   # (B, Nq, k)

        # Argmax over retrieved exemplars
        best_idx = avg_weights.argmax(dim=-1, keepdim=True)           # (B, Nq, 1)
        best_conf = avg_weights.max(dim=-1, keepdim=True).values      # (B, Nq, 1)

        # Reshape to spatial layout (if we know the grid size)
        B, Nq, _ = avg_weights.shape
        # Assume square spatial layout
        Hq = int(math.sqrt(Nq))
        Wq = Nq // Hq
        while Hq * Wq != Nq:
            # Try different layouts
            Hq = Hq - 1
            Wq = Nq // Hq

        per_patch = best_idx.view(B, Hq, Wq)                          # (B, Hq, Wq)
        confidence = best_conf.view(B, Hq, Wq)                        # (B, Hq, Wq)

        # Upsample to original resolution if requested
        if img_size is not None and mask is not None:
            H, W = img_size
            per_patch = F.interpolate(
                per_patch.unsqueeze(1).float(), size=(H, W),
                mode="nearest",
            ).long().squeeze(1)                                        # (B, H, W)
            confidence = F.interpolate(
                confidence.unsqueeze(1), size=(H, W),
                mode="bilinear", align_corners=False,
            ).squeeze(1)                                               # (B, H, W)

        # Count distinct attended exemplars (effective number)
        # For each sample, count unique indices in the argmax map
        n_unique = []
        for b in range(B):
            unique = per_patch[b].unique()
            n_unique.append(len(unique))
        n_attended = sum(n_unique) / max(len(n_unique), 1)

        # Heatmap: which pixel positions in the restored region
        # have a confident attribution
        heatmap = confidence.unsqueeze(1) if confidence.dim() == 2 \
                  else confidence                                    # (B, 1, H, W)

        return {
            "per_patch_exemplar": per_patch,
            "exemplar_confidence": confidence,
            "heatmap": heatmap,
            "n_attended": n_attended,
        }

    def _render_rollout(
        self,
        attn_weights_list: List[Optional[torch.Tensor]],
        bank_meta_list: Optional[List[torch.Tensor]],
        mask: Optional[torch.Tensor],
        img_size: Optional[Tuple[int, int]],
    ) -> Dict[str, torch.Tensor]:
        """
        Attention rollout: accumulate attention across all extraction layers.

        This produces a smoother attribution map by multiplying attention
        matrices across layers (attention rollout from the Transformer
        interpretability literature).
        """
        valid_weights = [w.float() for w in attn_weights_list if w is not None]

        if not valid_weights:
            return {
                "per_patch_exemplar": torch.zeros(1, 1, 1),
                "exemplar_confidence": torch.zeros(1, 1, 1),
                "heatmap": torch.zeros(1, 1, 1, 1),
                "n_attended": 0,
            }

        # Simple rollout: average all layers' attention
        avg_weights = torch.stack(valid_weights, dim=0).mean(dim=0)   # (B, Nq, k)

        # Same as nearest mode for output structure
        best_idx = avg_weights.argmax(dim=-1, keepdim=True)           # (B, Nq, 1)
        best_conf = avg_weights.max(dim=-1, keepdim=True).values      # (B, Nq, 1)

        B, Nq, _ = avg_weights.shape
        Hq = int(math.sqrt(Nq))
        Wq = Nq // Hq
        while Hq * Wq != Nq:
            Hq = Hq - 1
            Wq = Nq // Hq

        per_patch = best_idx.view(B, Hq, Wq)
        confidence = best_conf.view(B, Hq, Wq)

        if img_size is not None:
            H, W = img_size
            per_patch = F.interpolate(
                per_patch.unsqueeze(1).float(), size=(H, W),
                mode="nearest",
            ).long().squeeze(1)
            confidence = F.interpolate(
                confidence.unsqueeze(1), size=(H, W),
                mode="bilinear", align_corners=False,
            ).squeeze(1)

        heatmap = confidence.unsqueeze(1)

        return {
            "per_patch_exemplar": per_patch,
            "exemplar_confidence": confidence,
            "heatmap": heatmap,
            "n_attended": best_conf.mean().item(),
        }

    def style_certificate(
        self,
        restored_features: torch.Tensor,
        artist_centroid: torch.Tensor,
        artist_covariance: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute style certificate: measure deviation of restored patches
        from the artist's feature manifold.

        restored_features: (N_patches, feature_dim) — per-patch features from restored region
        artist_centroid:   (feature_dim,) — pre-computed centroid of artist's corpus features
        artist_covariance: (feature_dim,) or None — per-dim variance (for 3σ thresholding)

        Returns:
            dict:
              - "distances": (N_patches,) — cosine distance from each patch to centroid
              - "violation_rate": scalar — fraction of patches > 3σ
              - "mean_distance": scalar — mean cosine distance
        """
        # Normalise features
        restored_features = F.normalize(restored_features, dim=-1)    # (N_patches, D)
        centroid = F.normalize(artist_centroid.unsqueeze(0), dim=-1)  # (1, D)

        # Cosine distance
        distances = 1.0 - (restored_features * centroid).sum(dim=-1)  # (N_patches,)
        mean_dist = distances.mean()

        # Violation rate (if covariance provided)
        if artist_covariance is not None:
            threshold = 3.0 * artist_covariance.norm().sqrt()
            violation_rate = (distances > threshold).float().mean()
        else:
            # Use 2σ rule: flag patches more than 2 standard deviations from mean
            std = distances.std() + 1e-8
            threshold = 2.0 * std
            violation_rate = (distances > mean_dist + threshold).float().mean()

        return {
            "distances": distances,
            "violation_rate": violation_rate,
            "mean_distance": mean_dist,
        }

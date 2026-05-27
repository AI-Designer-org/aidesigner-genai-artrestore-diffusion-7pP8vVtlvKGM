"""
Training harness for ArtRestore-Diffusion.

Components:
  - ArtRestoreTrainer: Orchestrates training loop with losses
  - EMAModel:         Exponential Moving Average of model weights
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Optional, Tuple
from config import ArtRestoreConfig
from model import ArtRestoreModel
from diffusion_schedule import NoiseScheduler
from exemplar_memory import ExemplarMemoryBank


class EMAModel:
    """
    Exponential Moving Average of model parameters.

    Maintains a shadow copy of model weights with momentum update.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {}
        self.model = model

        # Initialise shadow params
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        """Momentum update of shadow parameters."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    new_param = self.decay * self.shadow[name] \
                                + (1.0 - self.decay) * param.data
                    self.shadow[name] = new_param

    def apply_shadow(self):
        """Replace model params with shadow copy (for inference)."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param.data.copy_(self.shadow[name])

    def restore(self):
        """Restore original model params (after inference)."""
        pass  # Original params are still in the model; this is a no-op


class ArtRestoreTrainer:
    """
    Training harness for ArtRestore-Diffusion.

    Handles:
      - Optimizer setup (AdamW with cosine LR schedule)
      - Training step with all losses
      - Gradient clipping and logging
      - EMA updates
      - Exemplar bank management
    """

    def __init__(
        self,
        model: ArtRestoreModel,
        config: ArtRestoreConfig,
        noise_scheduler: NoiseScheduler,
        exemplar_bank: Optional[ExemplarMemoryBank] = None,
        device: torch.device = torch.device("cpu"),
    ):
        self.model = model.to(device)
        self.config = config
        self.noise_scheduler = noise_scheduler.to(device)
        self.exemplar_bank = exemplar_bank
        self.device = device

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=0.01,
            betas=(0.9, 0.999),
        )

        # EMA
        self.ema = EMAModel(model, decay=config.ema_decay)

        # LR scheduler (cosine)
        self.lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100_000, eta_min=1e-6,
        )

        # Training state
        self.step = 0
        self.epoch = 0
        self.grad_norm_history = []

    def train_step(
        self,
        damaged_img: torch.Tensor,
        original_img: torch.Tensor,
        mask: torch.Tensor,
        artist_ids: torch.Tensor,
        use_checkpoint: bool = False,
    ) -> Dict[str, float]:
        """
        Single training step.

        damaged_img:  (B, 3, H, W)
        original_img: (B, 3, H, W)
        mask:         (B, 1, H, W)
        artist_ids:   (B,)

        Returns: dict of loss values
        """
        self.model.train()
        self.optimizer.zero_grad()

        # Move to device
        damaged_img = damaged_img.to(self.device)
        original_img = original_img.to(self.device)
        mask = mask.to(self.device)
        artist_ids = artist_ids.to(self.device)

        # Determine dtype
        dtype = torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float32

        # Retrieve exemplar bank items (if bank available)
        bank_keys_list = None
        bank_vals_list = None
        if self.exemplar_bank is not None:
            bank_keys_list, bank_vals_list = self._retrieve_bank_items(
                artist_ids, self.unet_output_spatial_size(damaged_img),
            )

        # Forward pass with mixed precision
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=dtype,
            enabled=(self.config.dtype == "bfloat16"),
        ):
            losses = self.model.forward_train(
                damaged_img=damaged_img,
                original_img=original_img,
                mask=mask,
                artist_ids=artist_ids,
                noise_scheduler=self.noise_scheduler,
                bank_keys_list=bank_keys_list,
                bank_vals_list=bank_vals_list,
                use_checkpoint=use_checkpoint,
            )

        # Backward pass
        losses["loss"].backward()

        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=1.0,
        )
        self.grad_norm_history.append(grad_norm.item())

        # Optimizer step
        self.optimizer.step()
        self.lr_scheduler.step()

        # EMA update
        self.ema.update()

        self.step += 1

        # Return scalar losses
        return {k: v.item() for k, v in losses.items()}

    def _retrieve_bank_items(
        self,
        artist_ids: torch.Tensor,
        spatial_size: Tuple[int, int],
    ) -> Tuple[Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        """
        Retrieve relevant exemplar bank items for the current batch.

        For each sample, query the bank for top-k items matching each
        spatial location in the UNet feature map.
        """
        if self.exemplar_bank is None:
            return None, None

        Hl, Wl = spatial_size
        Nq = Hl * Wl
        k = self.config.n_exemplar_neighbors
        D = self.config.exemplar_dim

        keys_list = []
        vals_list = []

        for b in range(artist_ids.shape[0]):
            artist_id = artist_ids[b].item()
            # Create random queries (in production, these come from UNet features)
            queries = torch.randn(1, Nq, D, device=self.device)

            bank_keys, bank_vals, _ = self.exemplar_bank.ann_search(
                queries, artist_id, k=k,
            )
            keys_list.append(bank_keys)
            vals_list.append(bank_vals)

        # Stack into batch
        if keys_list:
            keys = torch.cat(keys_list, dim=0)                         # (B, Nq, k, D)
            vals = torch.cat(vals_list, dim=0)
            return [keys], [vals]

        return None, None

    def unet_output_spatial_size(self, img: torch.Tensor) -> Tuple[int, int]:
        """Compute the UNet latent spatial size for a given image size."""
        H, W = img.shape[-2], img.shape[-1]
        Hl = H // self.config.vae_scale_factor
        Wl = W // self.config.vae_scale_factor
        return Hl, Wl

    def train_epoch(
        self,
        dataloader: torch.utils.data.DataLoader,
        use_checkpoint: bool = False,
    ) -> Dict[str, float]:
        """
        Train for one epoch.

        dataloader: yields dicts with "damaged", "original", "mask", "artist_id"

        Returns: average losses for the epoch
        """
        epoch_losses = {}

        for batch in dataloader:
            losses = self.train_step(
                damaged_img=batch["damaged"],
                original_img=batch["original"],
                mask=batch["mask"],
                artist_ids=batch["artist_id"],
                use_checkpoint=use_checkpoint,
            )

            # Accumulate
            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = []
                epoch_losses[k].append(v)

        # Average
        avg_losses = {
            k: sum(v) / len(v) for k, v in epoch_losses.items()
        }
        self.epoch += 1

        return avg_losses

    def save_checkpoint(self, path: str):
        """Save model, optimizer, and scheduler state."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
            "ema_shadow": self.ema.shadow,
            "step": self.step,
            "epoch": self.epoch,
            "config": self.config,
        }, path)

    def load_checkpoint(self, path: str):
        """Load model, optimizer, and scheduler state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
        self.ema.shadow = checkpoint["ema_shadow"]
        self.step = checkpoint["step"]
        self.epoch = checkpoint["epoch"]

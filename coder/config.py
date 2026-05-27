"""
ArtRestore-Diffusion: Model configuration dataclass.
Imported by all model components.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class ArtRestoreConfig:
    # ─── VAE / Latent Space (frozen SD VAE) ──────────────────────────
    in_channels: int = 3
    latent_channels: int = 4          # SD VAE latent channels
    vae_scale_factor: int = 8         # H,W → H/8, W/8

    # ─── UNet Denoising Backbone ─────────────────────────────────────
    base_channels: int = 320
    channel_mult: Tuple[int, ...] = (1, 2, 4, 4)   # → [320, 640, 1280, 1280]
    n_res_blocks: int = 2
    attn_resolutions: Tuple[int, ...] = (8, 16, 32)  # spatial sizes for attention
    n_heads: int = 8
    d_head: int = 64

    # ─── Mask-Adaptive Conditioning ──────────────────────────────────
    mask_encoder_dim: int = 64        # lightweight CNN hidden dim
    mask_encoder_layers: int = 4
    film_embed_dim: int = 256         # FiLM modulation feature dim

    # ─── Artist Style Embedding ──────────────────────────────────────
    artist_embed_dim: int = 512
    n_artists: int = 20               # fixed for contrastive pre-training
    style_injection: str = "cross_attn+adaln"  # injection points

    # ─── Style Exemplar Memory ───────────────────────────────────────
    exemplar_dim: int = 256           # query/key/value dim for memory attn
    memory_feat_source: str = "unet_mid"   # which UNet level feeds features to bank
    memory_bank_capacity: int = 500_000    # max patches per artist (scalable via FAISS)
    n_exemplar_neighbors: int = 16         # top-k retrieved per query
    n_exemplar_attended: int = 4           # top-k after attention (re-ranked)
    memory_update_rate: float = 0.995      # momentum update for bank features

    # ─── Boundary Seam Gating ────────────────────────────────────────
    boundary_width: int = 16          # pixels from mask edge for gate zone
    gate_hidden_dim: int = 128

    # ─── Diffusion Schedule ──────────────────────────────────────────
    timesteps: int = 1000
    beta_start: float = 1.5e-4
    beta_end: float = 1.95e-2
    sampling_steps: int = 50          # DDIM sampling steps at inference
    cfg_scale: float = 5.0            # classifier-free guidance scale

    # ─── Training ────────────────────────────────────────────────────
    dropout: float = 0.1
    use_bias: bool = False
    dtype: str = "bfloat16"
    lr: float = 1e-4
    ema_decay: float = 0.9999
    style_loss_weight: float = 0.1     # auxiliary style consistency loss
    exemplar_attn_loss_weight: float = 0.01  # entropy regulariser on exemplar attn

    # ─── Attribution ─────────────────────────────────────────────────
    attn_extraction_layers: Tuple[int, ...] = (6, 9, 12)  # UNet layers for attn vis
    attribution_mode: str = "nearest_exemplar"  # "nearest_exemplar" | "attention_rollout"

    # ─── Small test mode (for smoke test) ────────────────────────────
    test_mode: bool = False

    def __post_init__(self):
        if self.test_mode:
            self.base_channels = 32
            self.channel_mult = (1, 2, 2)
            self.mask_encoder_dim = 16
            self.film_embed_dim = 32
            self.artist_embed_dim = 32
            self.n_artists = 3
            self.exemplar_dim = 16
            self.n_exemplar_neighbors = 4
            self.n_exemplar_attended = 2
            self.timesteps = 100
            self.sampling_steps = 10
            self.attn_resolutions = (4, 8)
            self.attn_extraction_layers = (1, 2)

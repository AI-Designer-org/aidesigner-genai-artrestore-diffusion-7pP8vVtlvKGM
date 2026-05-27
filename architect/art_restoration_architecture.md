# ArtRestore-Diffusion: Unified Architecture for Style-Consistent Art Restoration

**Domain:** GenAI (latent diffusion), CV (inpainting), Trustworthiness/XAI (attribution)
**Status:** Architecture blueprint
**Upstream research contract:** `/artifacts/j_7pP8vVtlvKGM/work/research/art_restoration_research.md` (loaded)

---

## 1. Design Philosophy

The architecture is based on three core commitments derived from the research lifecycle contract:

1. **Unified across damage types** — A single forward pass handles cracks, scratches, large missing regions, fading, and text overlay. No per-type expert heads, no damage classification. The mask channel itself provides the shape information; the model learns to adapt.
2. **Style-certifiable** — Artist-specific style consistency is enforced not by a soft loss but by conditioning the denoising trajectory on a learned artist embedding and providing direct feature-level access to an exemplar memory bank from the artist's undamaged corpus.
3. **Interpretable by construction** — The cross-attention weights to the style exemplar memory are extracted and rendered into attribution maps: for every generated patch, we show which real artwork patch the model used as reference.

---

## 2. ModelConfig

```python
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
```

---

## 3. Core Components — Pseudocode

### 3.1 Mask-Adaptive Conditioning Module

```python
def mask_encoder(mask: Tensor, config) -> List[Tensor]:
    """
    mask: (B, 1, H, W) — binary or continuous (fade)
    Returns multi-scale FiLM features at each UNet resolution.
    """
    h = mask
    features = []
    for i in range(config.mask_encoder_layers):
        h = conv2d(h, in_c=1 if i == 0 else config.mask_encoder_dim,
                    out_c=config.mask_encoder_dim, kernel=3, stride=2)
        h = silu(h)
        # project to FiLM scale/shift at each UNet resolution
        film_scale = conv2d(h, config.mask_encoder_dim, config.film_embed_dim, kernel=1)
        film_shift = conv2d(h, config.mask_encoder_dim, config.film_embed_dim, kernel=1)
        features.append((film_scale, film_shift))
    return features  # length = mask_encoder_layers, spatial halved each layer

def mask_film(h: Tensor, film_scale: Tensor, film_shift: Tensor) -> Tensor:
    """Feature-wise Linear Modulation from mask features."""
    return film_scale * h + film_shift
```

**Design rationale:** A lightweight CNN processes the mask at multiple scales, producing FiLM parameters at each UNet resolution. This is damage-type agnostic — the same module handles thin cracks, large holes, soft fade maps, and rectangular text overlays because they are all just spatial masks.

### 3.2 Artist Style Embedding Injection

```python
def artist_style_block(h: Tensor, artist_embed: Tensor, t_embed: Tensor, config) -> Tensor:
    """
    h: (B, C, H, W) — UNet feature map
    artist_embed: (B, artist_embed_dim) — from contrastive encoder
    t_embed: (B, d_timestep) — sinusoidal timestep embedding
    
    Style injection via:
    1. AdaLN: artist_embed → scale/shift for group norm
    2. Cross-attention: h queries attend to artist_embed keys/values
    """
    B, C, H, W = h.shape

    # ── Pathway 1: AdaLN ─────────────────────────────────────────────
    style_params = mlp(artist_embed, config.artist_embed_dim, C * 2)  # scale + shift
    scale, shift = style_params.chunk(2, dim=-1)
    scale = scale[:, :, None, None]  # (B, C, 1, 1)
    shift = shift[:, :, None, None]
    h_norm = group_norm(h)
    h_adaln = scale * h_norm + shift

    # ── Pathway 2: Cross-Attention ───────────────────────────────────
    # Treat artist embedding as key/value, UNet features as queries
    h_flat = h_adaln.flatten(-2).transpose(-1, -2)  # (B, H*W, C)
    
    # Project artist embedding to serve as K, V
    artist_proj = mlp(artist_embed + t_embed, config.artist_embed_dim, C * 2)
    k, v = artist_proj.chunk(2, dim=-1)
    k = k.unsqueeze(1)   # (B, 1, C) — single key per sample
    v = v.unsqueeze(1)   # (B, 1, C) — single value per sample
    
    attn_out = scaled_dot_product_attention(h_flat, k, v)  # (B, H*W, C)
    attn_out = attn_out.transpose(-1, -2).reshape(B, C, H, W)
    
    return h_adaln + attn_out + h  # full pre-activation residual
```

**Design rationale:** Dual injection (AdaLN + cross-attention) because they serve complementary roles. AdaLN provides global style modulation (colour palette, contrast, brush size) that uniformly affects all spatial locations. Cross-attention lets different spatial patches query different aspects of the style embedding — a sky region might care about different style attributes than a foreground figure.

### 3.3 Style Exemplar Memory with Cross-Attention

```python
class ExemplarMemoryAttention(nn.Module):
    """
    Cross-attention between UNet features and a pre-computed bank
    of patch-level features from undamaged artist works.
    
    At inference, the full bank is loaded via FAISS for fast retrieval.
    During training, a sub-sampled bank is used per batch.
    """

    def __init__(self, config):
        super().__init__()
        self.query_proj = nn.Linear(config.base_channels, config.exemplar_dim)
        self.key_proj = nn.Linear(config.exemplar_dim, config.exemplar_dim)
        self.value_proj = nn.Linear(config.exemplar_dim, config.exemplar_dim)
        self.out_proj = nn.Linear(config.exemplar_dim, config.base_channels)
        self.n_neighbors = config.n_exemplar_neighbors
        self.n_attended = config.n_exemplar_attended
        self.config = config

        # Momentum-updated encoder for bank features (teacher-student style)
        self.bank_encoder = ...  # copy of UNet mid-block, EMA-updated

        # Register buffer: this is populated at inference
        self.register_buffer("bank_keys", None)   # (N_bank, exemplar_dim)
        self.register_buffer("bank_vals", None)   # (N_bank, exemplar_dim)
        self.register_buffer("bank_meta", None)   # (N_bank, 3) — image_id, patch_x, patch_y

    def forward(
        self,
        h: Tensor,              # (B, C, H_feat, W_feat) — UNet feature map
        bank_keys: Tensor,      # (N, D) — FAISS-indexed keys
        bank_vals: Tensor,      # (N, D) — corresponding values
        return_attn: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        For each spatial location in h:
        1. Project to query
        2. Retrieve top-k nearest neighbors from bank (ANN via FAISS pre-filter)
        3. Attend over retrieved neighbors
        4. Project back to original dimension
        Returns updated h and optional attention weights.
        """
        B, C, Hf, Wf = h.shape
        h_flat = h.flatten(-2).transpose(-1, -2)   # (B, Hf*Wf, C)
        queries = self.query_proj(h_flat)           # (B, Nq, D)

        # ── Step 1: ANN retrieval ────────────────────────────────────
        # Use FAISS index (pre-built per artist) for approximate top-k
        # bank_keys: (N_bank, D), queries: (B, Nq, D)
        # (In practice, this is batched outside the nn.Module)
        retrieved_keys, retrieved_vals, retrieved_indices = batch_ann_search(
            queries, bank_keys, bank_vals, k=self.n_neighbors
        )  # shapes: (B, Nq, k, D), (B, Nq, k, D), (B, Nq, k)

        # ── Step 2: Cross-attention over retrieved neighbors ─────────
        q = self.query_proj(queries).unsqueeze(2)   # (B, Nq, 1, D)
        k = self.key_proj(retrieved_keys)           # (B, Nq, k, D)
        v = self.value_proj(retrieved_vals)         # (B, Nq, k, D)

        attn_logits = (q * k).sum(dim=-1) / (self.config.exemplar_dim ** 0.5)
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (B, Nq, k)

        # Attend: weighted sum of top-4 (re-rank)
        attn_vals = (attn_weights[:, :, :self.n_attended].unsqueeze(-1)
                     * v[:, :, :self.n_attended, :]).sum(dim=2)  # (B, Nq, D)

        # ── Step 3: Output projection + residual ─────────────────────
        out = self.out_proj(attn_vals)  # (B, Nq, C)
        out = out.transpose(-1, -2).reshape(B, C, Hf, Wf)
        h_updated = h + out

        if return_attn:
            # Build sparse attribution map
            # For each query, store which bank index got highest weight
            best_idx = retrieved_indices[torch.arange(B)[:, None, None],
                                         torch.arange(Nq)[None, :, None],
                                         attn_weights.argmax(dim=-1, keepdim=True)]
            return h_updated, best_idx

        return h_updated, None
```

**Design rationale:** Retrieval-augmented denoising. Rather than relying solely on a compressed artist embedding, the model can directly attend to real undamaged patches from the artist's corpus. This creates a built-in attribution mechanism — every generated patch can be traced to the nearest exemplar in the bank. The FAISS-based ANN keeps retrieval fast even with 500K entries.

**Inductive bias statement:** "We retrieve exemplars at the feature level rather than in pixel space because features encode semantic+stylistic content while being compact enough for efficient approximate nearest-neighbor search, and the attention weights provide a natural attribution mechanism."

### 3.4 Boundary Seam Gating

```python
def boundary_gate(h: Tensor, mask: Tensor, distance_map: Tensor, config) -> Tensor:
    """
    h: (B, C, H, W) — UNet feature at a given resolution
    mask: (B, 1, H, W) — the original damage mask, resized
    distance_map: (B, 1, H, W) — distance from each pixel to nearest mask edge
    """
    # Only apply gating within boundary_width of mask border
    gate_zone = (distance_map < config.boundary_width).float()
    
    # Predict blending weight from local features
    gate_input = torch.cat([h, mask, distance_map], dim=1)
    blend_weight = torch.sigmoid(
        conv2d(gate_input, 
               in_c=config.base_channels + 2,
               out_c=1,
               kernel=3, padding=1)
    )  # (B, 1, H, W), values in [0, 1]
    
    # blend_weight is near 0 at mask boundary → smooth interpolation
    # blend_weight is near 1 far from boundary → identity
    
    # Feature averaging across boundary (simple local blur baseline)
    h_smoothed = gaussian_blur(h, kernel_size=config.boundary_width // 2)
    
    # Gate: interpolate between smoothed and original
    blend_mask = gate_zone * (1 - blend_weight)
    h_gated = h * (1 - blend_mask) + h_smoothed * blend_mask
    
    return h_gated
```

**Design rationale:** Mask boundaries in latent diffusion inpainting often produce visible seams because the decoder must stitch together independently generated content with preserved content. The learned gate predicts how much smoothing is needed per pixel based on local features and distance from the mask edge. This is differentiable and trained end-to-end.

### 3.5 Full Denoising Block

```python
def art_restore_block(x, t, mask, mask_feats, artist_embed, 
                      exemplar_memory, distance_map, config, layer_idx):
    """
    One complete block of the ArtRestore UNet.
    
    Args:
        x: (B, C, H, W) — input feature map
        t: (B,) — timestep
        mask: (B, 1, H, W) — damage mask at this resolution
        mask_feats: list of (film_scale, film_shift) from mask_encoder
        artist_embed: (B, D_artist) — artist embedding
        exemplar_memory: (N_bank, D_exemplar) — bank keys and values
        distance_map: (B, 1, H, W) — distance to mask boundary
        config: ArtRestoreConfig
        layer_idx: int — which UNet layer (controls exemplar attn placement)
    """
    residual = x

    # ── 1. Group Norm + SiLU + Conv ──────────────────────────────────
    h = group_norm(x)
    h = silu(h)
    h = conv2d(h, config.base_channels, config.base_channels, kernel=3, padding=1)

    # ── 2. Mask-Adaptive FiLM ────────────────────────────────────────
    film_scale, film_shift = mask_feats[layer_idx // 2]  # roughly map layer → mask scale
    h = mask_film(h, film_scale, film_shift)

    # ── 3. Artist Style Injection (at attention resolutions) ─────────
    if x.shape[-1] in config.attn_resolutions:
        h = artist_style_block(h, artist_embed, t, config)

    # ── 4. Exemplar Memory Cross-Attention (at deepest levels only) ──
    if x.shape[-1] in config.attn_resolutions and x.shape[-1] <= config.attn_resolutions[-1]:
        h, attn_weights = exemplar_memory(h, return_attn=(layer_idx in config.attn_extraction_layers))

    # ── 5. Boundary Gate ─────────────────────────────────────────────
    h = boundary_gate(h, mask, distance_map, config)

    # ── 6. Residual + FeedForward ────────────────────────────────────
    h = residual + h
    residual = h
    h = group_norm(h)
    h = silu(h)
    h = conv2d(h, config.base_channels, config.base_channels * 4, kernel=1)
    h = silu(h)
    h = conv2d(h, config.base_channels * 4, config.base_channels, kernel=1)
    h = residual + h

    return h, attn_weights
```

### 3.6 Full Forward Pass (Training)

```python
def forward_train(damaged_img, mask, artist_ids, exemplar_bank, config):
    """
    damaged_img: (B, 3, H, W) — RGB, normalized [-1, 1]
    mask: (B, 1, H, W) — 1 = damaged (to restore), 0 = intact
    artist_ids: (B,) — index into artist embedding table
    exemplar_bank: dict mapping artist_id → (keys, vals, meta)
    
    Returns: loss dict
    """
    # ── 1. VAE encode ────────────────────────────────────────────────
    with torch.no_grad():
        # For training, we also need the original image for supervision
        original_img = ...  # paired undamaged version
        z_orig = vae_encode(original_img)              # (B, 4, H/8, W/8)
        z_damaged = vae_encode(damaged_img)            # (B, 4, H/8, W/8)
        mask_latent = interpolate(mask, size=z_orig.shape[-2:])  # (B, 1, H/8, W/8)

    # ── 2. Noise the original latent ─────────────────────────────────
    t = randint(0, config.timesteps, (B,))
    noise = randn_like(z_orig)
    z_t = sqrt_alpha_cumprod(t) * z_orig + sqrt_one_minus_alpha_cumprod(t) * noise

    # Replace damaged regions with noise
    z_t = z_t * (1 - mask_latent) + noise * mask_latent  # mask-blend

    # ── 3. Encode mask + artist ─────────────────────────────────────
    mask_feats = mask_encoder(mask, config)
    artist_embed = artist_embedding_table(artist_ids)  # (B, D_artist)
    distance_map = compute_distance_transform(mask)     # (B, 1, H, W)
    bank = exemplar_bank[artist_ids]  # per-sample bank subset

    # ── 4. Denoising UNet ────────────────────────────────────────────
    noise_pred, attn_weights_list = denoising_unet(
        z_t, t, mask_feats, artist_embed, bank, distance_map, config
    )

    # ── 5. Losses ────────────────────────────────────────────────────
    # 5a. Standard noise-prediction loss
    loss_noise = mse_loss(noise_pred, noise)

    # 5b. Style consistency loss (on predicted clean latent)
    z_0_pred = compute_predicted_original(z_t, noise_pred, t, config)
    style_pred = style_encoder(z_0_pred * (1 - mask_latent))  # intact regions only
    style_ref = style_encoder(z_orig * (1 - mask_latent))
    loss_style = cosine_distance(style_pred, style_ref) * config.style_loss_weight

    # 5c. Exemplar attention entropy (encourage focused attention, not diffuse)
    loss_attn = sum(
        -(-attn * attn.log()).sum(dim=-1).mean()  # entropy
        for attn in attn_weights_list
    ) * config.exemplar_attn_loss_weight

    return {
        "loss": loss_noise + loss_style + loss_attn,
        "loss_noise": loss_noise,
        "loss_style": loss_style,
        "loss_attn": loss_attn,
    }
```

### 3.7 Full Forward Pass (Inference / Restoration)

```python
@torch.no_grad()
def restore(damaged_img, mask, artist_id, exemplar_bank, config):
    """
    Restore a damaged artwork.
    Returns: restored_img (B, 3, H, W), attribution_maps
    """
    # ── 1. Encode ────────────────────────────────────────────────────
    z_damaged = vae_encode(damaged_img)
    mask_latent = interpolate(mask, size=z_damaged.shape[-2:])
    
    # ── 2. Pre-compute conditioning ──────────────────────────────────
    mask_feats = mask_encoder(mask, config)
    artist_embed = artist_embedding_table(artist_id)
    distance_map = compute_distance_transform(mask)
    bank_keys, bank_vals, bank_meta = exemplar_bank[artist_id]

    # ── 3. Diffuse from noise ────────────────────────────────────────
    z_t = randn_like(z_damaged)
    # Replace known regions with encoded damaged image (SD inpainting style)
    z_t = z_damaged * (1 - mask_latent) + z_t * mask_latent

    # DDIM sampling
    for t in reversed(timesteps_schedule(config.sampling_steps)):
        t_batch = full_like(artist_id, t)
        noise_pred = denoising_unet(
            z_t, t_batch, mask_feats, artist_embed, 
            (bank_keys, bank_vals), distance_map, config,
            extract_attn=True  # save cross-attention weights
        )  # also returns attn_weights at extraction layers
        
        z_t = ddim_step(z_t, noise_pred, t, config)

        # Re-apply known regions at each step
        z_t = z_damaged * (1 - mask_latent) + z_t * mask_latent

    # ── 4. Decode ────────────────────────────────────────────────────
    restored_latent = z_t
    restored_img = vae_decode(restored_latent)

    # ── 5. Render Attribution Maps ───────────────────────────────────
    attribution_maps = render_attribution(
        attn_weights=attn_weights_list,
        bank_meta=bank_meta,
        img_size=damaged_img.shape[-2:],
        mask=mask,
        config=config,
    )
    # attribution_maps: dict with keys:
    #   "per_patch_exemplar": (B, H*W) — bank index per generated patch
    #   "exemplar_thumbnails": list of cropped exemplar patches from bank
    #   "heatmap": (B, H, W) — which source regions were most referenced

    return restored_img, attribution_maps
```

---

## 4. Architecture Diagrams

### 4.1 High-Level Architecture

```
 ┌─────────────────────────────────────────────────────────────────────────┐
 │                        ArtRestore-Diffusion                             │
 │                                                                         │
 │  Damaged Image  Mask  Artist ID                                         │
 │       │           │       │                                              │
 │       ▼           ▼       ▼                                              │
 │  ┌──────────┐ ┌──────┐ ┌──────┐                                         │
 │  │VAE Enc.  │ │Mask  │ │Artist│                                         │
 │  │(frozen)  │ │Enc.  │ │Emb.  │                                         │
 │  └────┬─────┘ └──┬───┘ └──┬───┘                                         │
 │       │          │        │                                              │
 │       ▼          ▼        │                                              │
 │  ┌────────────────────┐   │                                              │
 │  │  Noised Latent z_t │   │                                              │
 │  │  mask-blended      │   │                                              │
 │  └─────────┬──────────┘   │                                              │
 │            │              │                                              │
 │            ▼              ▼                                              │
 │  ┌────────────────────────────────────────────┐                         │
 │  │         Denoising UNet (× T steps)         │                         │
 │  │                                            │                         │
 │  │  ┌──────────┐ ┌──────────┐ ┌────────────┐ │                         │
 │  │  │UNet Enc. │ │Middle    │ │UNet Dec.   │ │                         │
 │  │  │Levels 1-4│ │Block     │ │Levels 4-1  │ │                         │
 │  │  └────┬─────┘ └────┬─────┘ └──────┬─────┘ │                         │
 │  │       │            │              │        │                         │
 │  │       │  ┌─────────┴──────────┐   │        │                         │
 │  │       │  │ Exemplar Memory    │   │        │                         │
 │  │       │  │ Cross-Attention    │   │        │                         │
 │  │       │  └─────────┬──────────┘   │        │                         │
 │  │       │            │              │        │                         │
 │  │       ▼            ▼              ▼        │                         │
 │  │  ┌─────────────────────────────────────┐   │                         │
 │  │  │  Skip Connections + Boundary Gate   │   │                         │
 │  │  └─────────────────────────────────────┘   │                         │
 │  └────────────────────────────────────────────┘                         │
 │            │                                                             │
 │            ▼                                                             │
 │  ┌────────────────────────────────────┐                                 │
 │  │  VAE Decoder (frozen)              │                                 │
 │  └────────────────┬───────────────────┘                                 │
 │                   ▼                                                      │
 │  ┌────────────────────────────────────┐                                 │
 │  │  Restored Image (B, 3, H, W)      │                                 │
 │  └────────────────┬───────────────────┘                                 │
 │                   │                                                      │
 │                   ▼                                                      │
 │  ┌────────────────────────────────────┐                                 │
 │  │  Attribution Renderer              │                                 │
 │  │  (exemplar look-up → heatmap)      │                                 │
 │  └────────────────────────────────────┘                                 │
 └─────────────────────────────────────────────────────────────────────────┘
```

### 4.2 One Denoising Block Detail

```
    Feature In (B, C, H, W)
          │
          ▼
   ┌──────────────┐     ┌──────────────────┐
   │ GroupNorm     │     │ Mask Feats       │
   │ SiLU          │◄────│ (film_scale,     │
   │ Conv 3×3      │     │  film_shift)     │
   └──────┬───────┘     └──────────────────┘
          │
          ▼
   ┌──────────────┐
   │ Mask FiLM    │───── h = γ*h + β
   └──────┬───────┘
          │
          ▼
   ┌─────────────────────┐    ┌───────────────┐
   │ Artist Style Block  │◄───│ Artist Embed  │
   │ (AdaLN + CrossAttn) │    │ + t_embed     │
   └──────────┬──────────┘    └───────────────┘
          │
          ▼
   ┌─────────────────────┐    ┌──────────────────┐
   │ Exemplar Memory     │◄───│ Memory Bank      │
   │ Cross-Attention     │    │ (FAISS index)    │
   │ → attn_weights      │    └──────────────────┘
   └──────────┬──────────┘
          │
          ▼
   ┌─────────────────────┐    ┌──────────────────┐
   │ Boundary Gate       │◄───│ Distance Map     │
   │ (learned smoothing) │    │ + Mask           │
   └──────────┬──────────┘    └──────────────────┘
          │
          ▼
   ┌──────────────┐
   │ + Residual   │
   └──────┬───────┘
          │
          ▼
   ┌──────────────┐
   │ GroupNorm    │
   │ SiLU         │
   │ Conv 1×1 (×4)│
   │ SiLU         │
   │ Conv 1×1 (÷4)│
   └──────┬───────┘
          │
          ▼
   ┌──────────────┐
   │ + Residual   │
   └──────┬───────┘
          │
          ▼
    Feature Out (B, C, H, W)
```

### 4.3 Attribution Map Rendering

```
┌────────────────────────────────────────────────────────────────────────┐
│                    Attribution Pipeline (Inference Only)               │
│                                                                        │
│  For each selected UNet layer l ∈ attn_extraction_layers:             │
│                                                                        │
│   UNet Feat (B, C, Hf, Wf)                                            │
│        │                                                               │
│        ▼                                                               │
│   Q = flatten(UNet_feat)         Bank Keys (N_bank, D)                │
│        │                                │                              │
│        ├─── ANN Search (FAISS) ─────────┤                              │
│        │         top-16 results          │                              │
│        ▼                                                               │
│   Attn Weights: for each query pixel, weight over top-16 retrieved     │
│        │                                                               │
│        ▼                                                               │
│   For each query pixel p (in masked region):                           │
│     best_idx = argmax(attn_weights[p])                                 │
│     best_exemplar = bank_vals[best_idx]                                │
│     best_meta = bank_meta[best_idx]    (image_id, patch_x, patch_y)   │
│                                                                        │
│        ▼                                                               │
│   Render:                                                              │
│   ┌─────────────────────────────────────────────┐                      │
│   │ Restored Image          Exemplar Source      │                     │
│   │                                            │                      │
│   │  ┌──────────────────┐   ┌──────────────┐  │                      │
│   │  │                  │   │  ┌──┐ ┌──┐    │  │                      │
│   │  │                  │   │  │P1│ │P2│    │  │                      │
│   │  │   Restored       │   │  └──┘ └──┘    │  │                      │
│   │  │   region with    │   │  ┌──┐ ┌──┐    │  │                      │
│   │  │   patch grid     │   │  │P3│ │P4│    │  │                      │
│   │  │   overlaid       │   │  └──┘ └──┘    │  │                      │
│   │  └──────────────────┘   └──────────────┘  │                      │
│   │                                            │                      │
│   │  Click patch → highlight source exemplar   │                      │
│   └─────────────────────────────────────────────┘                      │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Inductive Bias Justification

| Design choice | Inductive bias statement | Status |
|---|---|---|
| **Latent diffusion backbone (SD)** | Using a pretrained VAE compresses high-resolution paintings into a manageable 4-channel latent space (8× reduction), enabling high-resolution restoration at tractable GPU memory while leveraging rich visual priors from SD's large-scale pretraining. | `grounded` |
| **Mask as additional input channel** | Concatenating the mask as a model input (not as separate expert heads) forces the architecture to handle all damage types uniformly, since binary (crack, scratch, hole, text) and continuous (fade) masks are all valid inputs to the same convolution stack. | `grounded` |
| **Mask FiLM at multiple scales** | FiLM (feature-wise linear modulation) lets the mask adaptively rescale UNet feature channels at each resolution, which is more parameter-efficient than concatenation and naturally handles the multi-scale nature of damage (fine cracks at high res, large holes at low res). | `grounded` |
| **Artist embedding via AdaLN + cross-attention** | AdaLN provides global colour/contrast/brushstroke modulation uniformly across the canvas, while cross-attention lets different spatial regions query different style attributes — a sky region and a foreground figure may need different style emphasis even within the same painting. | `hypothesis` |
| **Style exemplar memory cross-attention** | Retrieving real undamaged patches from the artist's corpus at the feature level provides stronger style signal than a compressed parametric embedding alone, and the attention weights naturally serve as an attribution mechanism. | `hypothesis` |
| **FAISS ANN for memory retrieval** | Approximate nearest-neighbor search is necessary because a brute-force comparison over 500K bank entries per pixel per step is computationally prohibitive; the small approximation error (<5% recall loss with IVF-PQ) is acceptable since the cross-attention re-ranks the retrieved set. | `grounded` |
| **Boundary gating** | Mask boundaries are the highest-risk region for visible seams because the decoder must stitch independently generated content with preserved content; a learned per-pixel gate that interpolates between smoothed and raw features is differentiable and can be trained end-to-end rather than relying on post-hoc Poisson blending. | `hypothesis` |
| **Momentum-updated bank encoder** | Updating the bank feature extractor via EMA (teacher-student) prevents representation drift between training and inference, which would otherwise cause retrieval quality to degrade over time. | `grounded` (MoCo-style proven in contrastive learning) |
| **DDIM sampling (50 steps)** | Using 50 deterministic DDIM steps instead of 1000 stochastic DDPM steps gives a 20× speedup at inference while maintaining visual quality for inpainting, which is critical for a tool meant to be used interactively by restorers. | `grounded` (DDIM proven in SD ecosystem) |
| **Classifier-free guidance (CFG=5.0)** | A higher CFG scale (5.0 vs. SD's typical 7.5) balances style fidelity and creativity; lower than 7.5 because the artist embedding and exemplar memory already provide strong conditioning, and excessive CFG can produce oversaturated, unnatural paint textures. | `hypothesis` |

---

## 6. Research-to-Architecture Traceability

| Research contract item | Architecture decision | Evidence status | Validation hook |
|---|---|---|---|
| **Gap 1: No unified architecture** (grounded) | Single `mask_encoder` CNN + FiLM injection handles all mask types; no per-damage-type routing | `grounded` | Ablation: per-type LPIPS must be within 0.05 of each other (falsification condition 4) |
| **Gap 2: No style certificate** (grounded) | Artist embedding via AdaLN + cross-attention + exemplar memory retrieval; style loss during training | `hypothesis` | Style certificate: ≤10% patches exceed 3σ from artist manifold centroid (falsification condition 1) |
| **Gap 3: No interpretable attribution** (hypothesis) | Exemplar memory cross-attention weights extracted and rendered into per-patch → source exemplar maps | `hypothesis` | Expert rating of attribution plausibility ≥ 3.5/5; >50% of generated patches trace to same-period exemplars |
| **Gap 4: No standardised benchmark** (grounded) | Not an architectural concern; validation dataset construction is outside this scope | — | — |
| **Gap 5: Metric-expert correlation** (TODO: unverified) | Not an architectural concern; evaluation protocol is outside this scope | — | Spearman ρ between DISTS and expert ratings (falsification condition 3) |
| **Baseline: LaMa** | FFT convolution baseline runs on same artificially damaged dataset | `grounded` | LPIPS/DISTS comparison, reported per damage type |
| **Baseline: SD Inpainting** | Ablate artist embedding and exemplar memory → equivalent to SD Inpainting | `grounded` | Config field defines which modules are active |
| **Baseline: StyleGAN2 inversion** | Not part of architecture; separate comparison run | — | FID comparison |
| **Expert panel requirement** | Not an architectural concern | — | Fleiss' κ ≥ 0.6 (falsification condition 2) |
| **Blocking unknown: boundary artefacts** | Boundary gating module with learnable blend weights | `hypothesis` | Visual inspection + LPIPS near boundary; compare with/without gate |
| **Blocking unknown: single vs multi-period artists** | Artist embedding dimension (512) is large enough to capture sub-period variation; text conditioning can be added as fallback | `TODO: unverified` | Per-period style certificate: compare embedding distance for Picasso Blue vs Cubist periods |
| **Blocking unknown: GPU memory at >1024px** | Latent space (4 channels, 8× smaller) + FAISS ANN (not brute-force) + DDIM (50 steps) keeps memory tractable; patch-based inference as fallback | `grounded` | Memory profiler at 1024px, 2048px; trigger patch-based fallback if >40GB VRAM |

---

## 7. Domain-Specific Considerations

### GenAI Considerations

**Latent vs. pixel space:** We use latent diffusion (SD VAE, 8× compression) rather than pixel-space diffusion because:
- Artworks are high-resolution (often ≥1024px), and pixel-space diffusion at that resolution is prohibitively expensive
- The pretrained SD VAE provides a strong prior with minimal fine-tuning needed
- Latent space is 4-channel, making attention operations tractable

**Conditioning interface:** Three independent conditioning pathways:
1. **Text** (standard SD cross-attention, e.g. "restored oil painting, 17th century style") — optional, provides semantic guidance
2. **Artist embedding** (separate cross-attention head + AdaLN) — primary style signal
3. **Exemplar memory** (cross-attention to bank) — per-patch feature-level style reference

**Schedule design:** Linear β schedule (standard SD). We keep the same schedule as base SD to enable weight initialization from pretrained checkpoints.

**Sampling efficiency:** 50-step DDIM at inference (vs. 1000-step DDPM). We use DDIM over DPM-Solver because DDIM's deterministic nature makes the attribution maps consistent across runs (stochastic samplers produce different attribution maps each time).

**CFG strategy:** Classifier-free guidance with the artist embedding as the conditioning signal. Unconditional prediction uses a null artist embedding (learned zero vector). CFG scale of 5.0 is used — lower than SD's 7.5 because the exemplar memory already provides strong conditioning, and excessive CFG can create over-sharpened, unnatural paint textures.

### CV Considerations

**Spatial handling:** The model is fully convolutional (UNet with no positional embeddings for spatial structure — the VAE preserves spatial layout). Different input resolutions are handled by the UNet's downsampling/upsampling structure naturally.

**Dense vs. global:** Local operations at high resolutions (conv layers), global operations at low resolutions (attention layers at 32×32, 16×16, 8×8 latent). This is standard for SD and balances computational cost with receptive field.

**Multi-scale damage:** Fine cracks are best captured at high resolution (early UNet layers); large missing regions require global context (deep UNet layers). The mask FiLM operates at all scales.

### Trustworthiness / XAI Considerations

**Attribution mechanism:** The exemplar memory cross-attention provides a direct, per-patch attribution to specific source patches from the artist's corpus. This is more interpretable than attention rollout because:
- Each generated patch maps to a concrete, real exemplar that a human can inspect
- The exemplar is from the same artist, making the stylistic reference verifiable
- Art historians can assess whether the referenced source is stylistically appropriate

**Style certificate:** The style certificate (embedding distance from artist manifold) provides a quantitative bound on style deviation. This is implemented as:
1. Pre-compute artist centroid from feature embeddings of all undamaged works
2. At inference, compute per-patch features in the restored region
3. Measure cosine distance from each patch to artist centroid
4. Flag patches exceeding 3σ of the within-corpus variance

**Limitation:** The style certificate only measures deviation from the centroid, not the appropriateness of the specific choice. A baroque cherub in a Renaissance painting might fall within style bounds if the artist's corpus includes both periods.

---

## 8. Data Flow

### Training Data Flow

```
┌──────────────┐    ┌────────────────┐
│ Undamaged    │    │ Synthetic      │
│ Artwork      │───▶│ Damage Gen     │──▶ Damaged Image + Mask
│ (B, 3, H, W) │    │ (5 types,      │    (B, 3, H, W) + (B, 1, H, W)
└──────────────┘    │ 3 severities)  │
                    └────────────────┘
                           │
                    ┌──────┴──────┐
                    │             │
                    ▼             ▼
           ┌────────────┐  ┌────────────┐
           │ VAE Enc.   │  │ Mask Enc.  │
           └─────┬──────┘  └─────┬──────┘
                 │               │
                 ▼               ▼
           ┌──────────────────────────┐
           │  z_t = noise(z_orig)     │
           │  z_t = mask_blend(z_t)   │
           └─────────────┬────────────┘
                         │
           ┌─────────────┴────────────┐
           │  Denoising UNet          │
           │  predict noise ε_θ       │
           └─────────────┬────────────┘
                         │
           ┌─────────────┴────────────┐
           │  Loss: MSE(ε_θ, ε)       │
           │       + λ_style · L_style│
           │       + λ_attn · H_attn  │
           └──────────────────────────┘
```

### Inference Data Flow

```
Damaged Image + Mask + Artist ID
          │
          ▼
┌─────────────────────┐
│ 1. VAE Encode       │
│ 2. Mask Encode      │
│ 3. Compute Distance │
│    Transform        │
│ 4. Load Exemplar    │
│    Bank (FAISS)     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────────────────────┐
│ DDIM Sampling (50 steps)           │
│                                     │
│ for t = 50..1:                     │
│   z_t → UNet → noise_pred          │
│   z_{t-1} = ddim_step(z_t, pred)   │
│   z_{t-1} = reapply_known(z_{t-1}) │
│   save exemplar attn_weights        │
└──────────────────┬──────────────────┘
                   │
                   ▼
┌──────────────────────────────┐
│ VAE Decode → Restored Image  │
│ Render Attribution Maps      │
└──────────────────────────────┘
```

---

## 9. Implementation Risks

### Risk 1: FAISS ANN recall degradation with artistic features

**Problem:** FAISS IVF-PQ is optimized for natural image features (e.g., CLIP). Artistic features (brushstroke textures, non-photorealistic edges) may not cluster well with cosine distance, leading to low recall in the top-16 retrieval.
**Mitigation:** Evaluate with recall@k metric during bank construction. Fallback: product quantization with larger codebooks (PQ64 → PQ128) or switch to HNSW (flat, no compression) if GPU memory allows.
**Falsification hook:** recall@16 < 80% on artist feature validation set → trigger mitigation.

### Risk 2: Exemplar memory cross-attention collapses to a single exemplar

**Problem:** The attention over retrieved exemplars may collapse to always attending to the same neighbor (e.g., always the nearest-neighbor in L2 space), making the attribution meaningless and the style signal from diverse exemplars useless.
**Mitigation:** The `exemplar_attn_loss_weight` (entropy regulariser) encourages diverse attention. Add an auxiliary diversity loss if entropy drops below a threshold.
**Falsification hook:** Average effective number of attended exemplars < 2 across a validation batch → increase entropy weight or add diversity loss.

### Risk 3: Boundary gate learns identity (always blending → blurry damage edges)

**Problem:** If the boundary gate learns to always predict blend_weight ≈ 1 (identity), it effectively disables the seam mitigation, reverting to no gating. If it learns blend_weight ≈ 0 everywhere, the restoration will be blurry at boundaries.
**Mitigation:** Initialize the gate convolution bias to predict blend_weight ≈ 0.3 at the boundary (slightly smoothing but mostly preserving). Gate predictions are logged during training to monitor for collapse.
**Falsification hook:** Mean gate weight at mask boundary < 0.1 or > 0.9 → gate is collapsed; reset or remove.

### Risk 4: Gradient conflict between noise-prediction and style-consistency losses

**Problem:** The noise-prediction MSE loss and the style-consistency cosine loss may pull gradients in conflicting directions, particularly early in training when noise prediction is noisy.
**Mitigation:** Style loss is applied only every K steps (K=5) and weighted at λ=0.1. Use PCGrad (project conflicting gradients) if needed.
**Falsification hook:** Style loss > 2× noise loss after 10K steps → reduce style_loss_weight or switch to PCGrad.

### Risk 5: Sequential scanning — exemplar memory retrieval is a non-ML bottleneck

**Problem:** FAISS search for each UNet feature location at each denoising step creates a significant CPU/GPU synchronisation bottleneck. At 32×32 latent resolution × 50 DDIM steps × 4 UNet attention layers = 204,800 queries per image.
**Mitigation:** Pre-compute queries for all spatial locations at once (batched FAISS search). Use GPU FAISS (faiss-gpu) to avoid CPU-GPU transfer. Dedicate a separate CUDA stream for search operations.
**Falsification hook:** Memory retrieval time > 50% of total step time → implement batched GPU FAISS or reduce attention layers with exemplar memory.

---

## 10. Suggested Ablations

| # | Ablation | Config field | Baseline value | Ablated value | Hypothesis tested | Expected metric movement | Failure interpretation | Owning stage |
|---|---|---|---|---|---|---|---|---|
| 1 | Disable exemplar memory cross-attention | `exemplar_dim` | 256 | 0 (skip memory) | Exemplar memory improves DISTS by providing patch-level style reference | DISTS ↑ 0.02–0.04; style certificate violation rate ↑ >10% | Memory is the primary style mechanism; if no degradation → reliance on artist embedding alone is sufficient | `ml-architect` |
| 2 | Disable artist embedding conditioning | `style_injection` | "cross_attn+adaln" | "none" | Artist embedding provides essential global style signal | Style certificate violation ↑; expert rating ↓ ≥0.5 | If no degradation → exemplar memory alone suffices for style; reduce architectural complexity | `ml-architect` |
| 3 | Remove boundary gating | `boundary_width` | 16 | 0 (skip gate) | Boundary gating reduces visible seams at mask edges | LPIPS in boundary region ↑ >0.02; expert seam rating ↓ | If no degradation → simpler post-hoc blending (Poisson) is sufficient | `ml-architect` |
| 4 | AdaLN-only vs cross-attn-only style injection | `style_injection` | "cross_attn+adaln" | "adaln" / "cross_attn" | Dual injection outperforms each in isolation | Combined > either single on style certificate | If one dominates → remove the other; simplify | `ml-architect` |
| 5 | Vary exemplar neighbors (16→4 vs 16→64) | `n_exemplar_neighbors` | 16 | 4 / 64 | More neighbors improves style diversity; at high k, retrieval noise dominates | DISTS ↓ from 4→16, then ↑ from 16→64 (U-curve) | Optimal k found; failure if no U-curve → suggest different retrieval metric | `ml-research` |
| 6 | Vary style loss weight | `style_loss_weight` | 0.1 | 0.0 / 0.5 | Style loss improves certificate without harming noise prediction | Style certificate ↓ at 0.0; noise loss ↑ at 0.5 | Trade-off exists; if no effect at 0.0 → style loss is redundant | `ml-coder` |
| 7 | Vary exemplar attention entropy weight | `exemplar_attn_loss_weight` | 0.01 | 0.0 / 0.1 | Entropy regulariser prevents attention collapse | Attn collapse (effective #exemplars < 2) at 0.0; noisy attribution at 0.1 | If no collapse at 0.0 → regulariser unnecessary | `ml-coder` |
| 8 | Replace exemplar memory with CLIP text conditioning | `exemplar_dim` | 256 | 0; `text_prompt` set to "style of [Artist]" | Exemplar memory outperforms text-only style reference | DISTS ↑ 0.03; attribution not available | If text-only is comparable → far simpler architecture exists | `ml-architect` |

---

## 11. Baseline and Evaluation Requirements (Carried Forward)

### Baselines (must be evaluated on the same benchmark)

| Baseline | Key property | Config to reproduce |
|---|---|---|
| **LaMa** (FFT inpainting) | No style conditioning; resolution-robust | Pretrained LaMa FFT model |
| **SD Inpainting** (base) | No artist embedding or exemplar memory | `style_injection="none"`, `exemplar_dim=0` |
| **SD Inpainting + CLIP text** | Text prompt "restore in the style of [Artist]" | `style_injection="cross_attn"`, `exemplar_dim=0`, text prompt injected |
| **StyleGAN2 inversion + inpainting** | Per-image optimisation in W+ space | External pipeline (e4e + inpainting) |

### Automated Evaluation Suite

| Metric | Target | Purpose |
|---|---|---|
| **LPIPS** (per damage type) | ≤ 0.08 | Perceptual similarity |
| **DISTS** (per damage type) | ≤ 0.06 | Structure + texture similarity |
| **FID** (per artist) | — | Distribution-level quality |
| **Style certificate violation rate** | < 10% patches > 3σ | Formal style consistency bound |
| **Style embedding distance** | ≤ 2σ of undamaged self-dist | Continuous style fidelity measure |
| **Effective # attended exemplars** | ≥ 3 | Attention diversity |
| **Per-type LPIPS std dev** | ≤ 0.05 | Damage-type uniformity (falsification condition 4) |

### Expert Panel Evaluation

| Dimension | Scale | Target |
|---|---|---|
| Style faithfulness | Likert 1–5 | Mean ≥ 4.0, Fleiss' κ ≥ 0.6 |
| Structural plausibility | Likert 1–5 | Mean ≥ 4.0 |
| Seam visibility | Likert 1–5 | Mean ≥ 3.5 (lower seam visibility = better) |
| Attribution plausibility | Likert 1–5 | Mean ≥ 3.5 |
| Overacceptance rate | % cases | < 10% (restoration accepted as authentic original) |

---

## 12. Phase Implementation Mapping

```
Research Roadmap Phase → Architectural Component
─────────────────────────────────────────────────────────
Phase 1: Benchmark Construction    →  Not architecture (data pipeline)
Phase 2: Style Embedding Pre-train →  Artist embedding table + contrastive
                                        encoder (separate training run)
Phase 3: Unified Restoration Arch  →  This document (all components)
   3a. Base latent diffusion       →  SD backbone (frozen)
   3b. Mask-adaptive conditioning  →  mask_encoder.py + film_layers.py
   3c. Artist embedding injection  →  style_block.py (AdaLN + cross-attn)
   3d. Exemplar memory             →  exemplar_memory.py + faiss_index.py
   3e. Boundary gating             →  boundary_gate.py
Phase 4: Evaluation & Attribution  →  attribution.py + evaluation suite
```

---

## 13. Summary of Novelty Claims and Status

| Claim | Status | Architecture component | Risk of falsification |
|---|---|---|---|
| Single architecture handles all damage types | `grounded` | Mask-adaptive FiLM (no per-type routing) | Low — LaMa also handles arbitrary masks |
| Style certificate via embedding distance | `hypothesis` | Style encoder + centroid computation | Medium — depends on embedding quality |
| Per-patch attribution via exemplar memory | `hypothesis` | Memory cross-attention + FAISS retrieval | Medium — depends on attention diversity and recall |
| Boundary gating reduces seams | `hypothesis` | Learnable gate at mask boundaries | Medium — needs to avoid identity/blur collapse |
| Metric-expert correlation sufficient for reduced panel | `TODO: unverified` | N/A (evaluation protocol) | High — requires empirical measurement |

---

*This architecture blueprint is ready for `ml-coder` implementation. Key output files needed: `model.py`, `config.py`, `mask_encoder.py`, `style_block.py`, `exemplar_memory.py`, `boundary_gate.py`, `attribution.py`, `diffusion_schedule.py`, `trainer.py`, `inference.py`.*

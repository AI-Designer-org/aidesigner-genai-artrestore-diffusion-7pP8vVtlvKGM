# API Reference

## config.py

### `class ArtRestoreConfig`
Configuration dataclass for all model hyperparameters.

**Fields:**

| Field | Type | Default | Rationale |
|---|---|---|---|
| `in_channels` | int | 3 | RGB input |
| `latent_channels` | int | 4 | SD VAE latent space |
| `vae_scale_factor` | int | 8 | H,W → H/8, W/8 |
| `base_channels` | int | 320 | UNet base channel count |
| `channel_mult` | Tuple[int, ...] | (1, 2, 4, 4) | Multiplier per UNet level → [320, 640, 1280, 1280] |
| `n_res_blocks` | int | 2 | ResBlocks per level |
| `attn_resolutions` | Tuple[int, ...] | (8, 16, 32) | Latent spatial sizes where attention is applied |
| `n_heads` | int | 8 | Multi-head attention heads |
| `d_head` | int | 64 | Dimension per head |
| `mask_encoder_dim` | int | 64 | Mask CNN hidden dim |
| `mask_encoder_layers` | int | 4 | Mask CNN depth |
| `film_embed_dim` | int | 256 | FiLM feature dimension |
| `artist_embed_dim` | int | 512 | Artist style embedding dimension |
| `n_artists` | int | 20 | Number of artists for embedding table |
| `style_injection` | str | "cross_attn+adaln" | "cross_attn+adaln", "adaln", "cross_attn", or "none" |
| `exemplar_dim` | int | 256 | Exemplar memory feature dimension |
| `memory_feat_source` | str | "unet_mid" | Which UNet level feeds features to bank |
| `memory_bank_capacity` | int | 500000 | Max patches per artist |
| `n_exemplar_neighbors` | int | 16 | Top-k retrieved per query |
| `n_exemplar_attended` | int | 4 | Top-k after attention re-ranking |
| `memory_update_rate` | float | 0.995 | Momentum update for bank |
| `boundary_width` | int | 16 | Pixels from mask edge for gate zone |
| `gate_hidden_dim` | int | 128 | Boundary gate hidden dim |
| `timesteps` | int | 1000 | Total diffusion steps |
| `beta_start` | float | 1.5e-4 | Linear schedule start |
| `beta_end` | float | 1.95e-2 | Linear schedule end |
| `sampling_steps` | int | 50 | DDIM inference steps |
| `cfg_scale` | float | 5.0 | Classifier-free guidance scale |
| `dropout` | float | 0.1 | Dropout rate |
| `use_bias` | bool | False | Whether to use bias in conv layers |
| `dtype` | str | "bfloat16" | Training precision |
| `lr` | float | 1e-4 | Peak learning rate |
| `ema_decay` | float | 0.9999 | EMA momentum |
| `style_loss_weight` | float | 0.1 | Auxiliary style loss weight |
| `exemplar_attn_loss_weight` | float | 0.01 | Attention entropy regulariser |
| `attn_extraction_layers` | Tuple[int, ...] | (6, 9, 12) | UNet block indices for attention extraction |
| `attribution_mode` | str | "nearest_exemplar" | "nearest_exemplar" or "attention_rollout" |
| `test_mode` | bool | False | If True, overrides to tiny config for fast testing |

---

## layers.py

### `count_params(model: nn.Module)`
Print total and trainable parameter counts.

### `class GroupNorm32(channels: int)`
GroupNorm with 32 groups (standard for SD). Falls back to `min(32, channels)` groups.

### `class TimestepEmbedding(dim: int, max_period: int = 10_000)`
Sinusoidal timestep embedding → 2-layer MLP projection.

**Forward:** `t: (B,) → (B, dim)`

### `class ResBlock(in_channels, out_channels, temb_channels, dropout=0.1)`
Standard SD residual block:
`GroupNorm → SiLU → Conv3×3 → +temb → GroupNorm → SiLU → Conv3×3 → +skip`

**Forward:** `x: (B, C_in, H, W), temb: (B, temb_channels) → (B, C_out, H, W)`

### `class SpatialAttention(channels, n_heads, d_head)`
Multi-head self-attention over spatial dimensions. QKV projection → softmax → residual.

**Forward:** `x: (B, C, H, W) → (B, C, H, W)` — residual already added.

### `class Downsample(channels)`
Strided 3×3 convolution for 2× spatial reduction.

**Forward:** `x: (B, C, H, W) → (B, C, H/2, W/2)`

### `class Upsample(channels)`
Nearest-neighbour interpolation → 3×3 convolution for 2× spatial increase.

**Forward:** `x: (B, C, H, W) → (B, C, 2H, 2W)`

---

## mask_encoder.py

### `class MaskEncoder(config: ArtRestoreConfig)`
Multi-scale mask encoder. Processes a damage mask through 4 strided conv layers, each producing FiLM scale/shift parameters.

**Forward:** `mask: (B, 1, H, W) → List[Tuple[(B, film_dim, H/2^(i+1), W/2^(i+1)), ...]]` — 4 tuples of (scale, shift).

### `class MaskFiLM()`
Apply FiLM modulation: `γ * h + β`. Interpolates FiLM params to match feature resolution, averages across film_dim, then broadcast-modulates all C channels.

**Forward:** `h: (B, C, Hf, Wf), film_scale/shift: (B, film_dim, H_f, W_f) → (B, C, Hf, Wf)`

---

## style_block.py

### `class ArtistEmbedding(config: ArtRestoreConfig)`
Artist ID → style embedding mapping.

- `embedding`: `nn.Embedding(n_artists, artist_embed_dim)` — learned table
- `null_embedding`: `nn.Parameter` — zero vector for CFG unconditional pass
- `style_kv_proj`: MLP for projecting style embedding to K,V for cross-attention
- `adaln_proj`: MLP for predicting AdaLN scale/shift

**Forward:** `artist_ids: (B,) → (B, artist_embed_dim)`. If `use_null=True`, returns null embedding expanded to batch.

### `class ArtistStyleBlock(config: ArtRestoreConfig)`
Dual-pathway artist style injection:

1. **AdaLN**: Predicts per-sample scale/shift from artist_embed + t_embed → applies instance normalisation modulation
2. **Cross-attention**: UNet features (Q) attend to artist embedding (K, V) with lazy channel projection for varying C

**Forward:** `h: (B, C, H, W), artist_embed: (B, D_artist), t_embed: (B, D_time) → (B, C, H, W)` — style-modulated features.

---

## exemplar_memory.py

### `class ExemplarMemoryAttention(config: ArtRestoreConfig)`
Cross-attention between UNet feature patches and retrieved style exemplars.

Lazy query and output projections for varying channel counts C.

**Forward:**
- `h: (B, C, Hf, Wf)` — UNet feature map
- `bank_keys: (B, Nq, k, D)` — pre-retrieved top-k keys
- `bank_vals: (B, Nq, k, D)` — pre-retrieved top-k values
- `return_attn: bool`

Returns:
- `h_updated: (B, C, Hf, Wf)` — residual added
- `attn_weights: (B, Nq, k)` or None — probability distribution over exemplars

### `class ExemplarMemoryBank(exemplar_dim, bank_capacity=500_000)`
Non-nn.Module utility managing patch-level feature storage per artist.

**Methods:**
- `add_artist_patches(artist_id, keys, meta)` — add patches for an artist (subsamples if over capacity)
- `get_bank(artist_id)` — get bank keys and metadata
- `ann_search(queries, artist_id, k=16)` — brute-force cosine similarity ANN; returns `(keys, vals, indices)` each `(B, Nq, k, D)`
- `total_patches()` — total across all artists
- `artist_patches(artist_id)` — patches for specific artist

---

## boundary_gate.py

### `class BoundaryGate(config: ArtRestoreConfig)`
Learned per-pixel blending at mask boundaries. Predicts blend weight from local features + distance map; interpolates between original and Gaussian-blurred feature.

**Forward:** `h: (B, C, H, W), mask: (B, 1, H, W), distance_map: (B, 1, H, W) → (B, C, H, W)`

Blend weight initialisation: bias of last conv = -0.85 → sigmoid ≈ 0.3 (slight smoothing near boundary).

### `distance_transform(mask: torch.Tensor)`
Compute approximate distance from each pixel to nearest mask edge via iterative dilation.

**Forward:** `mask: (B, 1, H, W) → (B, 1, H, W)` — non-negative distances, zero outside mask.

---

## diffusion_schedule.py

### `class NoiseScheduler(config: ArtRestoreConfig)`
Linear beta schedule with DDIM sampling.

**Methods:**
- `q_sample(x0, t, noise)` — forward diffusion: `x_t = sqrt(ᾱ_t) * x0 + sqrt(1-ᾱ_t) * ε`; returns `(B, C, H, W)`
- `ddim_step(z_t, noise_pred, t, t_prev, eta=0.0)` — single DDIM step: `z_t → z_{t-1}`; returns `(B, C, H, W)`. Deterministic when eta=0.
- `get_ddim_schedule(num_steps)` — strided subsequence; returns `(ts, ts_prev)` each `(num_steps,)`
- `predict_x0(z_t, noise_pred, t)` — predicted clean latent; returns `(B, C, H, W)`

---

## model.py

### `class ArtRestoreBlock(...)`
One complete denoising block with all conditioning pathways:
1. GroupNorm → SiLU → Conv3×3 + temb
2. Mask-Adaptive FiLM
3. Artist Style Injection (if `has_attn`)
4. Exemplar Memory Cross-Attention (if `has_exemplar`)
5. Boundary Seam Gating
6. + Residual
7. GroupNorm → SiLU → Conv1×1(×4) → SiLU → Conv1×1(÷4) + dropout
8. + Residual

Shared conditioning modules are injected via `set_components()`.

**Forward:** See `model.py` docstring for full parameter shapes.

### `class ArtRestoreUNet(config: ArtRestoreConfig)`
Full denoising UNet. Encoder → Mid → Decoder with skip connections.

Resolution-dependent conditioning: artist style and exemplar memory are activated only when the current spatial size is in `attn_resolutions`.

**Forward:**
- `z_t: (B, 4, Hl, Wl)` — noised latent
- `t: (B,)` — timestep indices
- `mask: (B, 1, H, W)` — full-resolution damage mask
- `artist_ids: (B,)` — artist indices
- `bank_keys_list/vals_list: Optional[List[Tensor]]` — per-resolution bank items
- `distance_map: Optional[Tensor]` — pre-computed distance transform
- `return_attn: bool`, `use_checkpoint: bool`

Returns: `noise_pred: (B, 4, Hl, Wl), attn_weights_list: List[Optional[Tensor]]`

### `class MockVAE(config: ArtRestoreConfig)`
Placeholder VAE for testing. Simple conv encoder + transpose-conv decoder.

**Methods:**
- `encode(x: (B, 3, H, W)) → (B, 4, H/8, W/8)`
- `decode(z: (B, 4, H/8, W/8)) → (B, 3, H, W)`
- `forward(x) → (z, x_recon)`

### `class ArtRestoreModel(config, vae=None)`
Top-level model wrapping VAE + UNet + style encoder.

**Methods:**
- `encode(x)` — pixel → latent
- `decode(z)` — latent → pixel
- `forward_train(damaged_img, original_img, mask, artist_ids, noise_scheduler, bank_keys_list=None, bank_vals_list=None, use_checkpoint=False)` — full training pass with noise MSE + style loss + attention entropy loss; returns dict of scalar losses
- `forward(z_t, t, mask, artist_ids, ...)` — denoising step (for inference loop)

---

## attribution.py

### `class AttributionRenderer(config: ArtRestoreConfig)`
Render attribution maps from exemplar memory cross-attention weights.

Two modes: `"nearest_exemplar"` (per-patch argmax) and `"attention_rollout"` (aggregate across layers).

**Methods:**
- `render(attn_weights_list, bank_meta_list=None, mask=None, img_size=None)` — returns dict with `per_patch_exemplar`, `exemplar_confidence`, `heatmap`, `n_attended`
- `style_certificate(restored_features, artist_centroid, artist_covariance=None)` — computes cosine distances and violation rate; returns dict with `distances`, `violation_rate`, `mean_distance`

---

## inference.py

### `class ArtRestorePipeline(model, noise_scheduler, config, device='cpu')`
End-to-end restoration pipeline.

**Methods:**
- `restore(damaged_img, mask, artist_id, exemplar_bank=None, return_attn=True, use_cfg=True)` — full restoration. Returns `(restored_img: (B, 3, H, W), attribution: dict)`.

Internal:
- `_cfg_forward(z_t, t, mask, artist_id, ...)` — classifier-free guidance with conditional + unconditional passes
- `_prepare_exemplar_retrieval(artist_id, exemplar_bank, Hl, Wl)` — pre-compute ANN retrieval for all UNet layers

---

## trainer.py

### `class EMAModel(model, decay=0.9999)`
Exponential Moving Average of model parameters. Shadow copy with momentum update.

**Methods:** `update()`, `apply_shadow()`, `restore()`

### `class ArtRestoreTrainer(model, config, noise_scheduler, exemplar_bank=None, device='cpu')`
Training harness.

**Methods:**
- `train_step(damaged_img, original_img, mask, artist_ids, use_checkpoint=False)` — single step with AdamW, gradient clipping (max_norm=1.0), EMA update; returns dict of scalar losses
- `train_epoch(dataloader, use_checkpoint=False)` — iterate over dataloader, accumulate and average losses
- `save_checkpoint(path)` — save model + optimizer + scheduler + EMA state
- `load_checkpoint(path)` — restore from checkpoint
- `unet_output_spatial_size(img)` — compute (Hl, Wl) for a given image size

# Training & Reproduction

> **Status:** Pre-experimental infrastructure. No training runs have been completed. The recipes below are based on established SD fine-tuning practices and the architect's recommendations.

## Environment

Required:
- Python 3.10+
- PyTorch ≥ 2.1.0
- CUDA ≥ 11.8 (tested on NVIDIA A100 or H100; 16 GB+ VRAM for default config)
- `diffusers` (for pretrained SD VAE)

Optional (performance):
- `flash-attn` — for efficient attention
- `faiss-gpu` — for GPU-accelerated exemplar bank retrieval

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**Requirements file** (create `requirements.txt`):

```
torch>=2.1.0
torchvision>=0.16.0
numpy>=1.24
diffusers>=0.24
pytest>=8.0
```

## Default hyperparameters

| Field | Default | Rationale |
|---|---|---|
| `in_channels` | 3 | RGB input |
| `latent_channels` | 4 | SD VAE latent space |
| `vae_scale_factor` | 8 | Standard SD VAE compression |
| `base_channels` | 320 | SD 2.1-scale UNet width |
| `channel_mult` | (1, 2, 4, 4) | 4-level UNet with [320, 640, 1280, 1280] channels |
| `n_res_blocks` | 2 | Two ResBlocks per level per encoder/decoder |
| `attn_resolutions` | (8, 16, 32) | Attention at latent spatial sizes 8, 16, 32 |
| `n_heads` | 8 | Attention heads |
| `d_head` | 64 | Dimension per head |
| `mask_encoder_dim` | 64 | Hidden dim of mask encoder CNN |
| `mask_encoder_layers` | 4 | 4 scale levels in mask encoder |
| `film_embed_dim` | 256 | FiLM feature dimension |
| `artist_embed_dim` | 512 | Style embedding dimension |
| `n_artists` | 20 | Fixed for contrastive pre-training |
| `style_injection` | "cross_attn+adaln" | Dual pathway style injection |
| `exemplar_dim` | 256 | Dimension of exemplar memory features |
| `memory_bank_capacity` | 500,000 | Max patches per artist |
| `n_exemplar_neighbors` | 16 | Top-k ANN retrieval |
| `n_exemplar_attended` | 4 | Top-k after attention re-ranking |
| `memory_update_rate` | 0.995 | Momentum update for bank |
| `boundary_width` | 16 | Pixels from mask edge for gate zone |
| `timesteps` | 1000 | Total diffusion steps |
| `beta_start` | 1.5e-4 | Linear schedule start |
| `beta_end` | 1.95e-2 | Linear schedule end |
| `sampling_steps` | 50 | DDIM inference steps |
| `cfg_scale` | 5.0 | Classifier-free guidance scale |
| `dropout` | 0.1 | Dropout rate |
| `lr` | 1e-4 | Peak learning rate |
| `ema_decay` | 0.9999 | EMA momentum |
| `style_loss_weight` | 0.1 | Auxiliary style consistency loss weight |
| `exemplar_attn_loss_weight` | 0.01 | Entropy regulariser on exemplar attention |

## Recommended training recipe

| Setting | Value | Notes |
|---|---|---|
| Optimizer | AdamW | β₁=0.9, β₂=0.999, weight_decay=0.01 |
| Peak LR | 1e-4 | Linear warmup over 5,000 steps, cosine decay to 1e-6 |
| Batch size | 8 (per GPU) | Gradient accumulation to reach effective batch |
| Precision | bf16 mixed | fp32 master weights; `torch.amp.autocast` |
| Gradient clipping | 1.0 | Global norm |
| EMA decay | 0.9999 | Shadow copy for inference |
| Style loss interval | Every 5 steps | Avoid gradient conflict early in training |
| Grad checkpointing | Enabled | Reduces memory at ~15% training slowdown |

### Training phases

**Phase A — Style embedding pre-training (separate run):**
1. Train a contrastive artist classifier (SimCLR/MoCo v3 style) on full artist corpus
2. Extract 512-d embedding per artist cluster centroid
3. Target: k-NN artist retrieval accuracy ≥ 90% on held-out works

**Phase B — UNet fine-tuning with all losses:**
1. Initialize from SD 2.1 checkpoint
2. Train with noise-prediction MSE + style loss (λ=0.1) + exemplar attention entropy (λ=0.01)
3. Freeze VAE; fine-tune all UNet parameters + conditioning modules

### Data pipeline requirements

The training loop expects a dataloader yielding dicts:

```python
{
    "damaged":  (B, 3, H, W) — artificially damaged image, normalized [-1, 1]
    "original": (B, 3, H, W) — ground truth undamaged image
    "mask":     (B, 1, H, W) — 1 = damaged (to restore), 0 = intact
    "artist_id": (B,) — integer index into artist embedding table
}
```

Synthetic damage generation (implemented in `test_benchmarks.py`):
- **Crack**: random thin line paths with ±2 pixel jitter
- **Scratch**: horizontal/vertical 6-pixel-wide lines at random positions
- **Large missing**: rectangular holes covering 30–50% of image
- **Fade**: continuous gradient mask
- **Text overlay**: multiple small rectangular blocks

### Monitoring

Log at every step:
- `loss` (total), `loss_noise`, `loss_style`, `loss_attn`
- Gradient norm
- Learning rate
- EMA shadow norm
- Gate blend weight at mask boundary (detect collapse)

## Expected behavior

> **No reference run yet** — fill after first training run.

Based on random-init forward passes (test mode):
- Initial noise MSE: ~1.126 (since noise ∼ N(0,1), the model's initial prediction is approximately zero)
- Initial style loss: ~0.0004 (cosine distance from random features to random centroid)
- Initial attention loss: ~0.000 (entropy regulariser at random init)

Training should decrease noise MSE toward 0 and style loss toward 0 while maintaining attention entropy above 2.0 effective exemplars.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss NaN in first steps | bf16 float-sensitive op or extreme activation | Verify fp32 cast in attention softmax; check mask_encoder output bounds |
| Style loss dominates (> 0.5) | `style_loss_weight` too high early in training | Reduce to 0.01 or apply style loss every K steps (K=5) |
| Attention collapse (effective exemplars < 2) | Entropy regulariser weight too low | Increase `exemplar_attn_loss_weight` or add auxiliary diversity loss |
| Boundary gate collapse (blend_weight ≈ 1 everywhere) | Gate learned identity | Gate conv3 bias initialised to -0.85 (sigmoid ≈ 0.3); if still collapses, reset |
| Boundary gate collapse (blend_weight ≈ 0 everywhere) | Gate learned all-blur | Increase gate input diversity or reduce Gaussian blur kernel size |
| FAISS retrieval > 50% of step time | ANN search not GPU-accelerated | Use `faiss-gpu`; batch all queries per image; dedicate CUDA stream |
| GPU OOM at 1024px | Latent too large for attention | Enable gradient checkpointing; reduce batch size; use patch-based inference |
| Per-damage-type LPIPS variance > 0.05 | Mask encoder not adaptive enough | Increase `film_embed_dim` or add more mask encoder layers |
| Gradient conflict between losses | Noise prediction and style loss pulling opposite directions | Apply PCGrad (project conflicting gradients); reduce style loss weight |

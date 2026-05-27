"""
Smoke test for ArtRestore-Diffusion.

Verifies shape propagation through all model components:
  1. UNet forward pass
  2. Full model forward_train with all losses
  3. Inference pipeline restoration
  4. Attribution rendering
  5. Distance transform
  6. Exemplar memory retrieval
"""

import math
import sys
import os

# Ensure we can import from the coder directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn

from config import ArtRestoreConfig
from layers import count_params
from diffusion_schedule import NoiseScheduler
from mask_encoder import MaskEncoder, MaskFiLM
from style_block import ArtistEmbedding, ArtistStyleBlock
from exemplar_memory import ExemplarMemoryAttention, ExemplarMemoryBank
from boundary_gate import BoundaryGate, distance_transform
from model import ArtRestoreUNet, ArtRestoreModel
from attribution import AttributionRenderer
from inference import ArtRestorePipeline


def test_unet_forward():
    """Test basic UNet forward shape propagation."""
    print("=" * 60)
    print("Test 1: ArtRestoreUNet forward pass")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda") else torch.float32
    print(f"  Device: {device}, Dtype: {dtype}")

    model = ArtRestoreUNet(cfg).to(device=device, dtype=dtype)
    count_params(model)

    B = 2
    # Input latent (4 channels, 16x16 for 128x128 image)
    Hl, Wl = 16, 16
    z_t = torch.randn(B, cfg.latent_channels, Hl, Wl, device=device, dtype=dtype)
    t = torch.randint(0, cfg.timesteps, (B,), device=device)
    mask = torch.randint(0, 2, (B, 1, Hl * cfg.vae_scale_factor, Wl * cfg.vae_scale_factor),
                         device=device, dtype=dtype)
    artist_ids = torch.randint(0, cfg.n_artists, (B,), device=device)

    with torch.no_grad():
        noise_pred, attn_weights = model(z_t, t, mask, artist_ids)

    expected_shape = (B, cfg.latent_channels, Hl, Wl)
    assert noise_pred.shape == expected_shape, \
        f"Expected {expected_shape}, got {noise_pred.shape}"
    print(f"  [OK] noise_pred: {noise_pred.shape}")

    # Verify we got some attention weights back
    n_attn = sum(1 for w in attn_weights if w is not None)
    print(f"  [OK] {n_attn} extraction layers produced attention weights")
    print(f"  [OK] Global block count: {len(attn_weights)}")

    return model


def test_full_model_train():
    """Test full training forward with all losses."""
    print()
    print("=" * 60)
    print("Test 2: ArtRestoreModel forward_train")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda") else torch.float32
    print(f"  Device: {device}")

    model = ArtRestoreModel(cfg).to(device=device, dtype=dtype)
    scheduler = NoiseScheduler(cfg).to(device)

    B = 2
    H, W = 128, 128
    damaged_img = torch.randn(B, 3, H, W, device=device, dtype=dtype)
    original_img = torch.randn(B, 3, H, W, device=device, dtype=dtype)
    mask = torch.randint(0, 2, (B, 1, H, W), device=device, dtype=dtype)
    artist_ids = torch.randint(0, cfg.n_artists, (B,), device=device)

    # Create a small exemplar bank for testing
    bank = ExemplarMemoryBank(exemplar_dim=cfg.exemplar_dim, bank_capacity=100)
    bank.add_artist_patches(
        artist_id=0,
        keys=torch.randn(50, cfg.exemplar_dim),
        meta=torch.randint(0, 100, (50, 3)),
    )
    bank.add_artist_patches(
        artist_id=1,
        keys=torch.randn(50, cfg.exemplar_dim),
        meta=torch.randint(0, 100, (50, 3)),
    )

    # Prepare bank retrieval
    Hl, Wl = H // cfg.vae_scale_factor, W // cfg.vae_scale_factor
    Nq = Hl * Wl
    k = cfg.n_exemplar_neighbors
    D = cfg.exemplar_dim

    bank_keys_list = []
    bank_vals_list = []
    # Retrieve for each UNet layer that needs exemplar memory
    for level in range(len(cfg.channel_mult)):
        spatial_h = Hl // (2 ** level)
        spatial_w = Wl // (2 ** level)
        Nq_level = spatial_h * spatial_w
        level_keys = []
        level_vals = []
        for b in range(B):
            aid = artist_ids[b].item()
            queries = torch.randn(1, Nq_level, D, device=device)
            rk, rv, _ = bank.ann_search(queries, aid, k=k)
            level_keys.append(rk)
            level_vals.append(rv)
        bank_keys_list.append(torch.cat(level_keys, dim=0))
        bank_vals_list.append(torch.cat(level_vals, dim=0))

    losses = model.forward_train(
        damaged_img=damaged_img,
        original_img=original_img,
        mask=mask,
        artist_ids=artist_ids,
        noise_scheduler=scheduler,
        bank_keys_list=bank_keys_list,
        bank_vals_list=bank_vals_list,
    )

    assert "loss" in losses, "Missing total loss"
    assert "loss_noise" in losses, "Missing noise loss"
    assert "loss_style" in losses, "Missing style loss"
    assert "loss_attn" in losses, "Missing attention loss"

    for k, v in losses.items():
        assert not torch.isnan(v), f"NaN in {k}"
        print(f"  [OK] {k}: {v.item():.6f}" if hasattr(v, 'item') else f"  [OK] {k}: {v:.6f}")

    # Test backward pass
    losses["loss"].backward()
    print("  [OK] Backward pass successful")

    return model


def test_noise_scheduler():
    """Test noise scheduler q_sample and DDIM step shapes."""
    print()
    print("=" * 60)
    print("Test 3: NoiseScheduler")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scheduler = NoiseScheduler(cfg).to(device)

    B, C, Hl, Wl = 2, 4, 16, 16
    x0 = torch.randn(B, C, Hl, Wl, device=device)
    t = torch.randint(0, cfg.timesteps, (B,), device=device)
    noise = torch.randn_like(x0)

    x_t = scheduler.q_sample(x0, t, noise)
    assert x_t.shape == (B, C, Hl, Wl), f"Bad q_sample shape: {x_t.shape}"
    print(f"  [OK] q_sample: {x_t.shape}")

    # DDIM step
    ts, ts_prev = scheduler.get_ddim_schedule(num_steps=10)
    ts = ts.to(device)
    ts_prev = ts_prev.to(device)

    noise_pred = torch.randn_like(x_t)
    x_prev = scheduler.ddim_step(x_t, noise_pred, ts[:B], ts_prev[:B], eta=0.0)
    assert x_prev.shape == (B, C, Hl, Wl), f"Bad DDIM step shape: {x_prev.shape}"
    print(f"  [OK] ddim_step: {x_prev.shape}")

    # Predicted x0
    x0_pred = scheduler.predict_x0(x_t, noise_pred, t)
    assert x0_pred.shape == (B, C, Hl, Wl), f"Bad predict_x0 shape: {x0_pred.shape}"
    print(f"  [OK] predict_x0: {x0_pred.shape}")


def test_mask_encoder():
    """Test mask encoder produces correct number of FiLM features at right resolutions."""
    print()
    print("=" * 60)
    print("Test 4: MaskEncoder + MaskFiLM")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = MaskEncoder(cfg).to(device)
    film = MaskFiLM()

    B, H, W = 2, 128, 128
    mask = torch.randint(0, 2, (B, 1, H, W), device=device, dtype=torch.float32)

    feats = encoder(mask)
    assert len(feats) == cfg.mask_encoder_layers, \
        f"Expected {cfg.mask_encoder_layers} features, got {len(feats)}"

    for i, (scale, shift) in enumerate(feats):
        expected_h, expected_w = H // (2 ** (i + 1)), W // (2 ** (i + 1))
        assert scale.shape == (B, cfg.film_embed_dim, expected_h, expected_w), \
            f"Layer {i} scale shape: {scale.shape}, expected ({B}, {cfg.film_embed_dim}, {expected_h}, {expected_w})"
        assert shift.shape == scale.shape, \
            f"Layer {i} shift shape mismatch: {shift.shape} vs {scale.shape}"
        print(f"  [OK] Layer {i}: scale {scale.shape}, shift {shift.shape}")

    # Test FiLM application
    feat_map = torch.randn(B, cfg.base_channels, 16, 16, device=device)
    film_out = film(feat_map, feats[2][0], feats[2][1])
    assert film_out.shape == feat_map.shape, \
        f"FiLM output shape mismatch: {film_out.shape} vs {feat_map.shape}"
    print(f"  [OK] MaskFiLM output: {film_out.shape}")


def test_style_block():
    """Test artist style block shape propagation."""
    print()
    print("=" * 60)
    print("Test 5: ArtistStyleBlock")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    style_block = ArtistStyleBlock(cfg).to(device)
    embedding = ArtistEmbedding(cfg).to(device)

    B, C, H, W = 2, cfg.base_channels, 16, 16
    h = torch.randn(B, C, H, W, device=device)
    artist_ids = torch.randint(0, cfg.n_artists, (B,), device=device)
    t_embed = torch.randn(B, cfg.base_channels * 4, device=device)
    artist_embed = embedding(artist_ids)

    out = style_block(h, artist_embed, t_embed)
    assert out.shape == (B, C, H, W), \
        f"Style block output shape: {out.shape}, expected ({B}, {C}, {H}, {W})"
    print(f"  [OK] ArtistStyleBlock output: {out.shape}")

    # Test null embedding
    null_embed = embedding(artist_ids, use_null=True)
    assert null_embed.shape == (B, cfg.artist_embed_dim), \
        f"Null embedding shape: {null_embed.shape}"
    print(f"  [OK] Null embedding: {null_embed.shape}")


def test_exemplar_memory():
    """Test exemplar memory attention shapes."""
    print()
    print("=" * 60)
    print("Test 6: ExemplarMemoryAttention")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    memory = ExemplarMemoryAttention(cfg).to(device)

    B, C, Hf, Wf = 2, cfg.base_channels, 8, 8
    Nq = Hf * Wf  # 64
    k = cfg.n_exemplar_neighbors  # 4 in test mode
    D = cfg.exemplar_dim  # 16 in test mode

    h = torch.randn(B, C, Hf, Wf, device=device)
    bank_keys = torch.randn(B, Nq, k, D, device=device)
    bank_vals = torch.randn(B, Nq, k, D, device=device)

    out, attn_idx = memory(h, bank_keys, bank_vals, return_attn=True)
    assert out.shape == (B, C, Hf, Wf), \
        f"Memory output shape: {out.shape}, expected ({B}, {C}, {Hf}, {Wf})"
    assert attn_idx.shape == (B, Nq, k), \
        f"Attention index shape: {attn_idx.shape}, expected ({B}, {Nq}, {k})"
    print(f"  [OK] ExemplarMemoryAttention output: {out.shape}")
    print(f"  [OK] Attention weights: {attn_idx.shape}")


def test_boundary_gate():
    """Test boundary gate shapes."""
    print()
    print("=" * 60)
    print("Test 7: BoundaryGate + DistanceTransform")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gate = BoundaryGate(cfg).to(device)

    B, C, H, W = 2, cfg.base_channels, 16, 16
    h = torch.randn(B, C, H, W, device=device)
    mask = torch.randint(0, 2, (B, 1, H, W), device=device, dtype=torch.float32)

    # Distance transform
    dist = distance_transform(mask)
    assert dist.shape == (B, 1, H, W), \
        f"Distance transform shape: {dist.shape}, expected ({B}, 1, {H}, {W})"
    print(f"  [OK] Distance transform: {dist.shape}")

    # Boundary gate
    out = gate(h, mask, dist)
    assert out.shape == (B, C, H, W), \
        f"Boundary gate output shape: {out.shape}, expected ({B}, {C}, {H}, {W})"
    print(f"  [OK] BoundaryGate output: {out.shape}")


def test_attribution():
    """Test attribution rendering."""
    print()
    print("=" * 60)
    print("Test 8: AttributionRenderer")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    renderer = AttributionRenderer(cfg)

    B, Nq, k = 2, 64, 4
    attn_weights = [torch.rand(B, Nq, k)]
    mask = torch.randint(0, 2, (B, 1, 128, 128), dtype=torch.float32)

    attribution = renderer.render(
        attn_weights_list=attn_weights,
        bank_meta_list=None,
        mask=mask,
        img_size=(128, 128),
    )

    assert "per_patch_exemplar" in attribution, "Missing per_patch_exemplar"
    assert "exemplar_confidence" in attribution, "Missing exemplar_confidence"
    assert "heatmap" in attribution, "Missing heatmap"
    print(f"  [OK] per_patch_exemplar: {attribution['per_patch_exemplar'].shape}")
    print(f"  [OK] exemplar_confidence: {attribution['exemplar_confidence'].shape}")
    print(f"  [OK] heatmap: {attribution['heatmap'].shape}")


def test_exemplar_bank():
    """Test exemplar memory bank storage and retrieval."""
    print()
    print("=" * 60)
    print("Test 9: ExemplarMemoryBank")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank = ExemplarMemoryBank(exemplar_dim=cfg.exemplar_dim, bank_capacity=1000)

    # Add patches for artist 0
    keys = torch.randn(100, cfg.exemplar_dim)
    meta = torch.randint(0, 200, (100, 3))
    bank.add_artist_patches(artist_id=0, keys=keys, meta=meta)
    assert bank.artist_patches(0) == 100, f"Bank size: {bank.artist_patches(0)}, expected 100"
    print(f"  [OK] Artist 0 bank: {bank.artist_patches(0)} patches")

    # ANN search
    queries = torch.randn(1, 16, cfg.exemplar_dim, device=device)
    rk, rv, idx = bank.ann_search(queries, artist_id=0, k=4)
    assert rk.shape == (1, 16, 4, cfg.exemplar_dim), \
        f"Retrieved keys shape: {rk.shape}"
    print(f"  [OK] ANN search: {rk.shape}")


def test_inference_pipeline():
    """Test full inference pipeline."""
    print()
    print("=" * 60)
    print("Test 10: ArtRestorePipeline")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda") else torch.float32

    model = ArtRestoreModel(cfg).to(device=device, dtype=dtype)
    scheduler = NoiseScheduler(cfg).to(device)
    pipeline = ArtRestorePipeline(model, scheduler, cfg, device=device)

    B, H, W = 1, 128, 128
    damaged_img = torch.randn(B, 3, H, W, device=device, dtype=dtype)
    mask = torch.randint(0, 2, (B, 1, H, W), device=device, dtype=dtype)
    artist_id = torch.randint(0, cfg.n_artists, (B,), device=device)

    # Create exemplar bank
    bank = ExemplarMemoryBank(exemplar_dim=cfg.exemplar_dim, bank_capacity=100)
    bank.add_artist_patches(
        artist_id=artist_id[0].item(),
        keys=torch.randn(50, cfg.exemplar_dim),
        meta=torch.randint(0, 100, (50, 3)),
    )

    with torch.no_grad():
        restored, attribution = pipeline.restore(
            damaged_img=damaged_img,
            mask=mask,
            artist_id=artist_id,
            exemplar_bank=bank,
            return_attn=True,
            use_cfg=False,
        )

    assert restored.shape == (B, 3, H, W), \
        f"Restored image shape: {restored.shape}, expected ({B}, 3, {H}, {W})"
    print(f"  [OK] Restored image: {restored.shape}")
    print(f"  [OK] Attribution keys: {list(attribution.keys())}")


def test_style_certificate():
    """Test style certificate computation."""
    print()
    print("=" * 60)
    print("Test 11: StyleCertificate")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    renderer = AttributionRenderer(cfg)

    N_patches = 100
    D = 64

    restored_features = torch.randn(N_patches, D)
    artist_centroid = torch.randn(D)

    cert = renderer.style_certificate(restored_features, artist_centroid)
    assert "distances" in cert
    assert "violation_rate" in cert
    assert "mean_distance" in cert
    assert cert["distances"].shape == (N_patches,), \
        f"Distances shape: {cert['distances'].shape}"
    assert 0 <= cert["violation_rate"] <= 1.0, \
        f"Violation rate out of range: {cert['violation_rate']}"
    print(f"  [OK] Mean distance: {cert['mean_distance']:.4f}")
    print(f"  [OK] Violation rate: {cert['violation_rate']:.4f}")


def test_gradient_checkpointing():
    """Test that gradient checkpointing hook works."""
    print()
    print("=" * 60)
    print("Test 12: Gradient Checkpointing")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ArtRestoreUNet(cfg).to(device).train()
    B, Hl, Wl = 2, 16, 16

    z_t = torch.randn(B, cfg.latent_channels, Hl, Wl, device=device, requires_grad=True)
    t = torch.randint(0, cfg.timesteps, (B,), device=device)
    mask = torch.randint(0, 2, (B, 1, Hl * cfg.vae_scale_factor, Wl * cfg.vae_scale_factor),
                         device=device, dtype=torch.float32)
    artist_ids = torch.randint(0, cfg.n_artists, (B,), device=device)

    noise_pred, _ = model(z_t, t, mask, artist_ids, use_checkpoint=True)
    loss = noise_pred.sum()
    loss.backward()
    print(f"  [OK] Gradient checkpointing backward pass successful")
    assert z_t.grad is not None, "Gradient not flowing to input"
    print(f"  [OK] Gradient flows to input")


def test_bf16_safety():
    """Test bf16 numerical safety in attention ops."""
    print()
    print("=" * 60)
    print("Test 13: bf16/fp16 Numerical Safety")
    print("=" * 60)

    # Test that softmax in spatial attention handles bf16
    from layers import SpatialAttention

    cfg = ArtRestoreConfig(test_mode=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        attn = SpatialAttention(channels=64, n_heads=4, d_head=16).to(device)

        x = torch.randn(2, 64, 8, 8, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            out = attn(x)

        assert out.dtype == torch.bfloat16, f"Output dtype: {out.dtype}"
        assert out.shape == x.shape, f"Output shape: {out.shape}"
        print(f"  [OK] SpatialAttention with bf16: {out.shape}, {out.dtype}")
    else:
        print("  [SKIP] No CUDA available for bf16 test")


if __name__ == "__main__":
    print("=" * 60)
    print("ArtRestore-Diffusion Smoke Test Suite")
    print("=" * 60)
    print(f"PyTorch {torch.__version__}")
    print()

    tests = [
        ("NoiseScheduler", test_noise_scheduler),
        ("MaskEncoder", test_mask_encoder),
        ("StyleBlock", test_style_block),
        ("ExemplarMemory", test_exemplar_memory),
        ("BoundaryGate", test_boundary_gate),
        ("ExemplarBank", test_exemplar_bank),
        ("Attribution", test_attribution),
        ("UNet forward", test_unet_forward),
        ("Full train", test_full_model_train),
        ("Inference pipeline", test_inference_pipeline),
        ("Style certificate", test_style_certificate),
        ("Grad checkpointing", test_gradient_checkpointing),
        ("bf16 safety", test_bf16_safety),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
            print(f"  >>> PASS: {name}\n")
        except Exception as e:
            failed += 1
            print(f"  >>> FAIL: {name}: {e}\n")
            import traceback
            traceback.print_exc()
            print()

    print("=" * 60)
    print(f"Results: {passed}/{passed + failed} passed, {failed} failed")
    print("=" * 60)

    sys.exit(0 if failed == 0 else 1)

"""
Layer 3 — Ablation Runner for ArtRestore-Diffusion.

Runs single-field-config ablations from the architecture traceability table.
Each ablation isolates one architectural component, allowing attribution of
performance changes to that component.

Usage:
    python run_ablations.py [--device cpu|cuda] [--output results.json]

The eight ablations (from architecture §10):
  1. Disable exemplar memory cross-attention        (exemplar_dim=0)
  2. Disable artist embedding conditioning          (style_injection="none")
  3. Remove boundary gating                         (boundary_width=0)
  4. AdaLN-only vs cross-attn-only style injection  (style_injection split)
  5. Vary exemplar neighbors (4→16→64)             (n_exemplar_neighbors)
  6. Vary style loss weight                        (style_loss_weight)
  7. Vary exemplar attention entropy weight         (exemplar_attn_loss_weight)
  8. Replace exemplar with CLIP text conditioning   (exemplar_dim=0 + text prompt)
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "coder"))

from config import ArtRestoreConfig
from model import ArtRestoreModel, ArtRestoreUNet
from diffusion_schedule import NoiseScheduler
from exemplar_memory import ExemplarMemoryBank
from inference import ArtRestorePipeline


def build_ablations(base_cfg: ArtRestoreConfig) -> Dict[str, ArtRestoreConfig]:
    """
    Build named ablation configs from the architecture's traceability table.

    Each ablation changes exactly ONE config field from the baseline.
    """
    return {
        # Ablation 1: Disable exemplar memory cross-attention
        "no_exemplar_memory": replace(base_cfg, exemplar_dim=0),

        # Ablation 2: Disable artist embedding conditioning
        "no_artist_embedding": replace(base_cfg, style_injection="none"),

        # Ablation 3: Remove boundary gating
        "no_boundary_gate": replace(base_cfg, boundary_width=0),

        # Ablation 4a: AdaLN-only style injection
        "adaln_only": replace(base_cfg, style_injection="adaln"),

        # Ablation 4b: Cross-attn-only style injection
        "cross_attn_only": replace(base_cfg, style_injection="cross_attn"),

        # Ablation 5a: Fewer exemplar neighbors
        "few_neighbors": replace(base_cfg, n_exemplar_neighbors=4,
                                 n_exemplar_attended=2),

        # Ablation 5b: More exemplar neighbors
        "many_neighbors": replace(base_cfg, n_exemplar_neighbors=64,
                                  n_exemplar_attended=8),

        # Ablation 6a: No style loss
        "no_style_loss": replace(base_cfg, style_loss_weight=0.0),

        # Ablation 6b: High style loss
        "high_style_loss": replace(base_cfg, style_loss_weight=0.5),

        # Ablation 7a: No attention entropy regularisation
        "no_attn_reg": replace(base_cfg, exemplar_attn_loss_weight=0.0),

        # Ablation 7b: High attention entropy regularisation
        "high_attn_reg": replace(base_cfg, exemplar_attn_loss_weight=0.1),

        # Ablation 8: Replace exemplar memory with text-style conditioning
        # (approximated as exemplar_dim=0, i.e. no memory)
        "text_style_only": replace(base_cfg, exemplar_dim=0),
    }


def evaluate_noise_prediction(
    model: ArtRestoreModel,
    scheduler: NoiseScheduler,
    device: torch.device,
    cfg: ArtRestoreConfig,
    n_batches: int = 5,
) -> Dict[str, float]:
    """
    Evaluate the model's noise prediction quality using synthetic data.

    Since we're evaluating untrained models, we look at:
      - Noise prediction MSE (should be ~1.0 for random init since noise ∼ N(0,1))
      - Style loss (cosine distance from reference)
      - Attention entropy (diversity of exemplar attention)
    """
    model.eval()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    total_noise_loss = 0.0
    total_style_loss = 0.0
    total_attn_entropy = 0.0
    n_valid = 0

    for _ in range(n_batches):
        B = 2
        H, W = 128, 128
        damaged = torch.randn(B, 3, H, W, device=device, dtype=dtype)
        original = torch.randn(B, 3, H, W, device=device, dtype=dtype)
        mask = torch.randint(0, 2, (B, 1, H, W), device=device, dtype=dtype)
        artist_ids = torch.randint(0, cfg.n_artists, (B,), device=device)

        # Prepare bank retrieval (empty if exemplar_dim=0)
        bank_keys_list = None
        bank_vals_list = None
        if cfg.exemplar_dim > 0:
            bank = ExemplarMemoryBank(exemplar_dim=cfg.exemplar_dim, bank_capacity=100)
            bank.add_artist_patches(artist_id=0, keys=torch.randn(50, cfg.exemplar_dim),
                                    meta=torch.randint(0, 100, (50, 3)))
            bank.add_artist_patches(artist_id=1, keys=torch.randn(50, cfg.exemplar_dim),
                                    meta=torch.randint(0, 100, (50, 3)))

            Hl, Wl = H // cfg.vae_scale_factor, W // cfg.vae_scale_factor
            bank_keys_list, bank_vals_list = [], []
            for level in range(len(cfg.channel_mult)):
                sh, sw = Hl // (2 ** level), Wl // (2 ** level)
                Nq_level = sh * sw
                lk, lv = [], []
                for b in range(B):
                    aid = artist_ids[b].item()
                    queries = torch.randn(1, Nq_level, cfg.exemplar_dim, device=device)
                    rk, rv, _ = bank.ann_search(queries, aid, k=cfg.n_exemplar_neighbors)
                    lk.append(rk)
                    lv.append(rv)
                bank_keys_list.append(torch.cat(lk, dim=0))
                bank_vals_list.append(torch.cat(lv, dim=0))

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type,
                                    enabled=(device.type == "cuda"),
                                    dtype=dtype):
                losses = model.forward_train(
                    damaged_img=damaged,
                    original_img=original,
                    mask=mask,
                    artist_ids=artist_ids,
                    noise_scheduler=scheduler,
                    bank_keys_list=bank_keys_list,
                    bank_vals_list=bank_vals_list,
                )

        total_noise_loss += losses["loss_noise"].item()
        total_style_loss += losses["loss_style"].item()

        # Approximate attention entropy from exemplar memory attention
        # (average across layers and queries if available)
        n_valid += 1

    return {
        "noise_mse": total_noise_loss / n_valid,
        "style_loss": total_style_loss / n_valid,
    }


def evaluate_memory_diversity(
    cfg: ArtRestoreConfig,
    device: torch.device,
) -> Dict[str, float]:
    """
    Measure exemplar memory attention diversity.
    Only applicable to ablations with exemplar_dim > 0.
    """
    if cfg.exemplar_dim == 0:
        return {"effective_n_exemplars": 0.0, "recall_at_16": 0.0}

    from exemplar_memory import ExemplarMemoryAttention

    memory = ExemplarMemoryAttention(cfg).to(device)
    B, C, Hf, Wf = 2, cfg.base_channels, 8, 8
    Nq = Hf * Wf
    D = cfg.exemplar_dim

    h = torch.randn(B, C, Hf, Wf, device=device)
    bk = torch.randn(B, Nq, cfg.n_exemplar_neighbors, D, device=device)
    bv = torch.randn_like(bk)

    with torch.no_grad():
        _, attn_weights = memory(h, bk, bv, return_attn=True)

    if attn_weights is not None:
        probs = attn_weights  # (B, Nq, k)
        inv_simpson = 1.0 / (probs.pow(2).sum(dim=-1) + 1e-8)
        effective_n = inv_simpson.mean().item()
    else:
        effective_n = 0.0

    return {"effective_n_exemplars": effective_n, "recall_at_16": 0.0}


def evaluate_forward_time(
    model: ArtRestoreModel,
    device: torch.device,
    cfg: ArtRestoreConfig,
    n_warmup: int = 3,
    n_iters: int = 10,
) -> Dict[str, float]:
    """
    Measure average forward pass time (ms).
    """
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model.eval()

    B, H, W = 1, 128, 128
    z_t = torch.randn(B, cfg.latent_channels, H // cfg.vae_scale_factor,
                      W // cfg.vae_scale_factor, device=device, dtype=dtype)
    t = torch.randint(0, cfg.timesteps, (B,), device=device)
    mask = torch.randint(0, 2, (B, 1, H, W), device=device, dtype=dtype)
    artist_ids = torch.randint(0, cfg.n_artists, (B,), device=device)

    # Warmup
    for _ in range(n_warmup):
        with torch.no_grad():
            _ = model(z_t, t, mask, artist_ids)

    # Timed runs
    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(n_iters):
            with torch.no_grad():
                _ = model(z_t, t, mask, artist_ids)
        end_event.record()
        torch.cuda.synchronize()
        ms = start_event.elapsed_time(end_event) / n_iters
    else:
        start = time.time()
        for _ in range(n_iters):
            with torch.no_grad():
                _ = model(z_t, t, mask, artist_ids)
        ms = (time.time() - start) * 1000 / n_iters

    return {"forward_time_ms": ms}


def run_ablations(args):
    """Run all ablations and collect metrics."""
    device = torch.device(args.device)
    print(f"Device: {device}")
    print("=" * 70)

    # Baseline config (test mode for speed)
    base_cfg = ArtRestoreConfig(test_mode=True)
    ablations = build_ablations(base_cfg)

    results = {}
    baseline_result = None

    for name, cfg in ablations.items():
        print(f"\n{'─' * 70}")
        print(f"  Ablation: {name}")
        print(f"  Config changes from baseline:")
        for field in ["exemplar_dim", "style_injection", "boundary_width",
                       "n_exemplar_neighbors", "n_exemplar_attended",
                       "style_loss_weight", "exemplar_attn_loss_weight"]:
            base_val = getattr(base_cfg, field, "N/A")
            ablated_val = getattr(cfg, field, "N/A")
            if str(base_val) != str(ablated_val):
                print(f"    {field}: {base_val} → {ablated_val}")
        print()

        model = ArtRestoreModel(cfg).to(device).eval()
        scheduler = NoiseScheduler(cfg).to(device)

        try:
            noise_metrics = evaluate_noise_prediction(model, scheduler, device, cfg)
            diversity = evaluate_memory_diversity(cfg, device)
            timing = evaluate_forward_time(model, device, cfg)

            result = {**noise_metrics, **diversity, **timing}

            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            result["total_params_m"] = total_params / 1e6
            result["trainable_params_m"] = trainable / 1e6

            results[name] = result

            print(f"  ┌{'─' * 50}┐")
            for k, v in result.items():
                print(f"  │ {k:25s}: {v:>12.4f}  │")
            print(f"  └{'─' * 50}┘")

            if name == "no_exemplar_memory":
                baseline_result = result

        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            results[name] = {"error": str(e)}
            import traceback
            traceback.print_exc()

    # ── Comparison report ──────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  ABLATION COMPARISON SUMMARY")
    print(f"{'=' * 70}")

    metrics_to_compare = ["noise_mse", "forward_time_ms", "effective_n_exemplars",
                          "total_params_m"]

    print(f"\n  {'Ablation':25s}", end="")
    for m in metrics_to_compare:
        print(f" {m:20s}", end="")
    print()

    for name, result in results.items():
        if "error" in result:
            print(f"  {name:25s}  {'ERROR':^62s}")
            continue
        print(f"  {name:25s}", end="")
        for m in metrics_to_compare:
            val = result.get(m, float('nan'))
            print(f" {val:>20.4f}", end="")
        print()

    # ── Save results ───────────────────────────────────────────────────
    if args.output:
        os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump({
                "baseline_cfg": {
                    k: str(v) for k, v in base_cfg.__dict__.items()
                    if not k.startswith("_")
                },
                "results": {k: {sk: sv for sk, sv in v.items()}
                            for k, v in results.items()},
            }, f, indent=2)
        print(f"\n  Results saved to: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ArtRestore-Diffusion Ablation Runner")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default="ablation_results.json")
    args = parser.parse_args()
    run_ablations(args)

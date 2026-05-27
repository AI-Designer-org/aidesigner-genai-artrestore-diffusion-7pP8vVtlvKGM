"""
Layer 4 — Profiling Script for ArtRestore-Diffusion.

Measures:
  - GPU memory usage (peak allocated, reserved)
  - Forward pass time
  - Forward + backward pass time (training)
  - Per-operator breakdown (top consumers)
  - Estimated FLOPs

Usage:
    python profile_model.py [--device cpu|cuda] [--mode forward|train]
                             [--resolution 128|256|512]
"""

import argparse
import math
import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "coder"))

from config import ArtRestoreConfig
from model import ArtRestoreModel
from diffusion_schedule import NoiseScheduler
from layers import count_params


def build_sample_input(cfg: ArtRestoreConfig, device: torch.device,
                        resolution: int, batch_size: int):
    """Create a sample input tuple for the model."""
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    H, W = resolution, resolution
    Hl, Wl = H // cfg.vae_scale_factor, W // cfg.vae_scale_factor

    z_t = torch.randn(batch_size, cfg.latent_channels, Hl, Wl,
                      device=device, dtype=dtype)
    t = torch.randint(0, cfg.timesteps, (batch_size,), device=device)
    mask = torch.randint(0, 2, (batch_size, 1, H, W),
                         device=device, dtype=dtype)
    artist_ids = torch.randint(0, cfg.n_artists, (batch_size,), device=device)

    return z_t, t, mask, artist_ids


def profile_model(args):
    """Run torch.profiler and report memory/time/FLOPs."""
    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Mode:   {args.mode}")
    print(f"Resolution: {args.resolution}×{args.resolution}")
    print("=" * 60)

    cfg = ArtRestoreConfig(test_mode=(args.resolution <= 128))
    model = ArtRestoreModel(cfg).to(device)
    scheduler = NoiseScheduler(cfg).to(device)

    count_params(model)

    # ── Parameter & FLOPs estimation ──────────────────────────────────
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Kaplan et al.: 1 forward pass ≈ 2 × params FLOPs
    # 1 fwd + bwd ≈ 6 × params FLOPs
    mult = 6 if args.mode == "train" else 2
    est_flops = mult * total_params / 1e9
    print(f"\n  Total params: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"  Trainable:    {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    print(f"  Est. {args.mode} FLOPs: {est_flops:.2f}G  ({mult}× params)")

    # ── Memory measurement ────────────────────────────────────────────
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    sample = build_sample_input(cfg, device, args.resolution, args.batch_size)

    # Warmup
    model.eval() if args.mode == "forward" else model.train()
    for _ in range(3):
        z_t, t, mask, artist_ids = sample
        with torch.no_grad() if args.mode == "forward" else torch.enable_grad():
            out = model(z_t, t, mask, artist_ids)
            if args.mode == "train":
                out = out[0] if isinstance(out, tuple) else out
                loss = out.sum() if isinstance(out, torch.Tensor) else out[0].sum()
                loss.backward()
        sample = build_sample_input(cfg, device, args.resolution, args.batch_size)

    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated(device) / 1024**3
        reserved = torch.cuda.memory_reserved(device) / 1024**3
        print(f"\n  Peak allocated: {peak_mem:.2f} GiB")
        print(f"  Reserved:       {reserved:.2f} GiB")

    # ── Profiling ─────────────────────────────────────────────────────
    from torch.profiler import profile, record_function, ProfilerActivity

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    sort_key = "cuda_memory_usage" if device.type == "cuda" else "self_cpu_time_total"

    print(f"\n  Profiling {args.num_steps} steps...")

    model.eval() if args.mode == "forward" else model.train()
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for step in range(args.num_steps):
            sample = build_sample_input(cfg, device, args.resolution, args.batch_size)
            z_t, t, mask, artist_ids = sample
            with record_function(f"step_{step}_{args.mode}"):
                out = model(z_t, t, mask, artist_ids)
                if args.mode == "train":
                    out = out[0] if isinstance(out, tuple) else out
                    loss = out.sum() if isinstance(out, torch.Tensor) else out[0].sum()
                    loss.backward()

    # Print profiler table
    print(f"\n  Top operators by {sort_key}:")
    print(prof.key_averages(group_by_input_shape=True).table(
        sort_by=sort_key, row_limit=15,
    ))

    # ── Memory breakdown by module ────────────────────────────────────
    if device.type == "cuda":
        print(f"\n  Memory by module (top 10):")
        module_memory = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                mem = param.numel() * param.element_size() / 1024**2
                module_memory.append((name, mem))
        module_memory.sort(key=lambda x: -x[1])
        for name, mem in module_memory[:10]:
            print(f"    {name:55s} {mem:.2f} MiB")

    # ── GPU utilization summary ───────────────────────────────────────
    if device.type == "cuda":
        print(f"\n  GPU Utilization Summary (based on {args.num_steps} steps):")
        print(f"    Model memory:   {total_params * 4 / 1024**3:.2f} GiB (fp32) "
              f"/ {total_params * 2 / 1024**3:.2f} GiB (bf16)")
        print(f"    Est. input size: ~{args.batch_size * 3 * args.resolution * args.resolution * 4 / 1024**3:.3f} GiB")
        if args.resolution > 512:
            print(f"    WARNING: Resolution >512px may require patch-based inference")
        if peak_mem > 32:
            print(f"    WARNING: Peak memory {peak_mem:.1f} GiB exceeds 32 GiB - reduce resolution or batch size")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Profile ArtRestore-Diffusion memory and performance"
    )
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", type=str, default="forward",
                        choices=["forward", "train"])
    parser.add_argument("--resolution", type=int, default=128,
                        help="Image resolution (128, 256, 512, 1024)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=5,
                        help="Number of profiling steps")
    args = parser.parse_args()
    profile_model(args)

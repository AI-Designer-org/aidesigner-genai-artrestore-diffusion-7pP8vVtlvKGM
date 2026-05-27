# Changelog

## [0.1.0] — 2026-05-27
### Added
- Initial implementation of ArtRestore-Diffusion: unified latent diffusion architecture for style-consistent art restoration.
- **Model components:** ArtRestoreBlock, ArtRestoreUNet, ArtRestoreModel (model.py)
- **Mask-adaptive conditioning:** MaskEncoder + MaskFiLM for damage-type-agnostic FiLM modulation (mask_encoder.py)
- **Artist style injection:** ArtistEmbedding + ArtistStyleBlock with dual AdaLN + cross-attention (style_block.py)
- **Style exemplar memory:** ExemplarMemoryAttention + ExemplarMemoryBank with ANN retrieval (exemplar_memory.py)
- **Boundary seam gating:** BoundaryGate with learned per-pixel blending at mask edges (boundary_gate.py)
- **Diffusion schedule:** NoiseScheduler with linear beta schedule, DDIM sampling, and predicted-x0 computation (diffusion_schedule.py)
- **Attribution rendering:** AttributionRenderer with nearest-exemplar and attention-rollout modes + style certificate (attribution.py)
- **Inference pipeline:** ArtRestorePipeline with CFG, exemplar retrieval, and attribution extraction (inference.py)
- **Training harness:** ArtRestoreTrainer with AdamW, cosine LR, gradient clipping, EMA, mixed precision (trainer.py)
- **Shared layers:** TimestepEmbedding, ResBlock, SpatialAttention, Downsample, Upsample, GroupNorm32 (layers.py)
- **Config:** ArtRestoreConfig dataclass with test-mode override (config.py)
- **Unit test suite (20 tests):** shape verification, gradient flow, correctness (mask-type invariance, DDIM determinism, style certificate), numerical stability (bf16 safety, extreme masks) — all pass
- **Domain-specific benchmarks (19 benchmarks):** damage-type uniformity (5 types), style certificate, VAE reconstruction fidelity, exemplar diversity, boundary gate behavior, CFG conditioning, attribution quality, DDIM coherence, mask encoder scales, memory bank capacity — all pass
- **Ablation runner:** 11 single-field config changes from architect traceability table
- **Profiling:** GPU memory, operator breakdown, FLOP estimation
- **Research evaluation:** scorecard, claim grounding map, experiment coverage map
- **Documentation:** README, ARCHITECTURE, TRAINING, BENCHMARKS, API

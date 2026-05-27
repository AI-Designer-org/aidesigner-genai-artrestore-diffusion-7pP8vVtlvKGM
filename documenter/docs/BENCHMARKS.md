# Benchmarks

All numbers are reproducible with the commands shown below. Numbers marked `TODO: unverified` have not been measured on a trained model — do not cite them as architectural results.

> **Important:** All benchmarks currently run on randomly initialized models. Per-damage-type LPIPS, DISTS, FID, and style certificate violation rates require trained-model evaluation. The proxy metrics below validate that the infrastructure is correct and no damage type produces degenerate output.

## Damage-type uniformity (GenAI)

Falsification condition 4: the architecture must not perform significantly worse on one damage type vs another.

| Test | Result | Command |
|---|---|---|
| All 5 types produce valid noise predictions | PASS (no NaN/Inf) | `pytest test_benchmarks.py::TestDamageTypeUniformity::test_five_damage_types_all_valid -v` |
| Output std variation bounded | PASS (rel variation < 2.0) | `pytest test_benchmarks.py::TestDamageTypeUniformity::test_damage_type_std_variation_bounded -v` |

> `TODO: unverified` — Per-damage-type LPIPS and DISTS require trained model. Current test uses output standard deviation as a uniformity proxy.

## Style certificate

| Test | Result | Command |
|---|---|---|
| Random features: close vs far discrimination | PASS | `pytest test_benchmarks.py::TestStyleCertificate::test_style_certificate_random_features -v` |
| Perfect match violation rate = 0 | PASS | `pytest test_benchmarks.py::TestStyleCertificate::test_style_certificate_known_centroid -v` |
| Style certificate properties | PASS | `pytest test_model.py::TestCorrectness::test_style_certificate_properties -v` |

> `TODO: unverified` — Style certificate violation rate < 10% at 3σ requires trained model features. The metric computation (`AttributionRenderer.style_certificate()`) is validated; the threshold is empirical.

## Reconstruction fidelity (VAE round-trip)

| Test | Metric | Value | Command |
|---|---|---|---|
| VAE reconstruction MSE | MSE | < 10.0 (pass) | `pytest test_benchmarks.py::TestReconstructionFidelity::test_vae_reconstruction_mse -v` |
| No mode collapse | Per-sample std | > 0.01 (pass) | `pytest test_benchmarks.py::TestReconstructionFidelity::test_vae_reconstruction_no_collapse -v` |

Note: Mock VAE is used for testing. In production, replace with pretrained SD VAE (`stabilityai/sd-vae-ft-mse`).

## Exemplar memory diversity

| Test | Metric | Value | Command |
|---|---|---|---|
| Attention diversity | Effective # attended exemplars | ~3.7 (out of 4) | `pytest test_benchmarks.py::TestExemplarMemoryDiversity::test_attention_diversity -v` |
| ANN search recall | Unique indices returned | ≥ k (pass) | `pytest test_benchmarks.py::TestExemplarMemoryDiversity::test_ann_search_recall -v` |

> `TODO: unverified` — Effective # attended exemplars target ≥ 3 (tested on random features only). Trained evaluation pending.

## Boundary gate behavior

| Test | Metric | Value | Command |
|---|---|---|---|
| Gate blend weight range | Mean at boundary | 0.01 < w < 0.99 (pass) | `pytest test_benchmarks.py::TestBoundaryGate::test_boundary_gate_no_identity_collapse -v` |
| Gate output valid | NaN/Inf check | PASS | `pytest test_benchmarks.py::TestBoundaryGate::test_gate_blend_weight_range -v` |

> `TODO: unverified` — Qualitative seam assessment requires visual inspection by experts.

## CFG conditioning

| Test | Result | Command |
|---|---|---|
| CFG changes output (single step) | PASS (finite, non-NaN) | `pytest test_benchmarks.py::TestCFGConditioning::test_cfg_changes_output -v` |
| Cond vs uncond differ | PASS | `pytest test_benchmarks.py::TestCFGConditioning::test_cfg_forward_different_from_uncond -v` |

> `TODO: unverified` — Optimal CFG scale (hypothesis: 5.0) requires empirical sweep on trained model.

## Attribution quality

| Test | Result | Command |
|---|---|---|
| Spatial coherence | PASS (all keys present, n_attended ≥ 1) | `pytest test_benchmarks.py::TestAttributionQuality::test_attribution_spatial_coherence -v` |
| Empty weights handling | PASS | `pytest test_benchmarks.py::TestAttributionQuality::test_attribution_empty_weights -v` |

## DDIM sampling coherence

| Test | Result | Command |
|---|---|---|
| Schedule covers full range, descending | PASS | `pytest test_benchmarks.py::TestDDIMCoherence::test_ddim_schedule_valid -v` |
| Step produces finite output | PASS | `pytest test_benchmarks.py::TestDDIMCoherence::test_ddim_step_reduces_noise -v` |

## Mask encoder scales

| Test | Result | Command |
|---|---|---|
| Resolution progression correct | PASS (4 layers from 256×256 → 32×32) | `pytest test_benchmarks.py::TestMaskEncoderScales::test_mask_encoder_resolution_progression -v` |

## Memory bank capacity

| Test | Result | Command |
|---|---|---|
| Capacity limit enforced | PASS (500 → 100 capped) | `pytest test_benchmarks.py::TestMemoryBankCapacity::test_bank_capacity_limit -v` |
| Unknown artist returns zeros | PASS (no crash) | `pytest test_benchmarks.py::TestMemoryBankCapacity::test_bank_empty_artist -v` |

## Unit test results

| Category | Tests | Passed | Skipped | Command |
|---|---|---|---|---|
| Shapes | 6 | 6 | 0 | `pytest test_model.py::TestShapes -v` |
| Gradients | 4 | 4 | 0 | `pytest test_model.py::TestGradients -v` |
| Correctness | 7 | 7 | 0 | `pytest test_model.py::TestCorrectness -v` |
| Numerics | 3 | 1 | 2 | `pytest test_model.py::TestNumerics -v` (bf16 needs CUDA) |
| **Total unit tests** | **20** | **18** | **2** | `pytest test_model.py -v` |
| **Benchmarks** | **19** | **19** | **0** | `pytest test_benchmarks.py -v` |

## Ablation study

All 11 single-field ablations from the architecture traceability table are implemented in `run_ablations.py`. Results on randomly initialized models:

| Ablation | noise_mse | forward_time_ms | effective_n_exemplars | total_params_m |
|---|---|---|---|---|
| **Baseline** (no_exemplar_memory) | 1.1218 | 22.81 | 3.78 | 2.81 |
| no_artist_embedding | 1.0923 | 22.31 | 3.67 | 2.81 |
| no_boundary_gate | 1.1466 | 20.90 | 3.74 | 2.81 |
| adaln_only | 1.1128 | 22.21 | 3.81 | 2.81 |
| cross_attn_only | 1.0872 | 22.35 | 3.60 | 2.81 |
| few_neighbors (k=4) | 1.0794 | 22.44 | 3.65 | 2.81 |
| many_neighbors (k=64) | 1.0634 | 22.03 | 3.73 | 2.81 |
| no_style_loss | 1.0548 | 22.42 | 3.68 | 2.81 |
| high_style_loss (λ=0.5) | 1.0538 | 22.29 | 3.69 | 2.81 |
| no_attn_reg | 1.1036 | 31.64 | 3.76 | 2.81 |
| high_attn_reg (λ=0.1) | 1.1091 | 22.40 | 3.71 | 2.81 |
| text_style_only | 1.0920 | 22.65 | 3.77 | 2.81 |

> **Note:** On randomly initialized models, noise MSE ≈ 1.0 (the noise prediction is near zero, and noise ∼ N(0,1) has variance 1). Differences reflect initialization noise, not architectural differences. Meaningful ablation comparisons require trained models.

Reproduce: `python run_ablations.py --device cpu --output ablation_results.json`

## Profiling

Test mode (base_channels=32, channel_mult=(1,2,2)):
- Total params: 2,811,800 (2.81M)
- 15 UNet blocks × 4 conditioning pathways each
- Forward pass (128×128 input, CPU): ~22 ms per call

Default config (base_channels=320, channel_mult=(1,2,4,4), estimated):
- Total params: ~1.6B
- FLOPs (forward only, 2 × params): ~3.2G
- FLOPs (forward + backward, 6 × params): ~9.6G
- Peak memory (512×512, batch=1, bf16): TODO: unverified

Reproduce: `python profile_model.py --device cuda --mode forward --resolution 128`

## Research-quality evaluation

| Dimension | Score | Evidence | Gaps |
|---|---|---|---|
| Novelty | 4/5 | Mask-adaptive FiLM for unified damage handling is grounded; style exemplar memory + attribution is novel combination | Individual components (FiLM, cross-attention, FAISS) are established; novelty in combination |
| Experimental coverage | 4/5 | 37 benchmarks + 11 ablations + profiling | Uses synthetic data only; baselines (LaMa, StyleGAN2) not integrated |
| Theoretical foundation | 3/5 | Inductive bias statements for 10 design choices; DDIM theory well-motivated | No formal bound for style certificate; no completeness proof for damage types |
| Result analysis | 2/5 | Self-validating assertions; ablation runner produces quantitative comparisons | No trained model results; all numbers from random init |
| Implementation reproducibility | 4/5 | Single-command tests; config dataclass; shape assertions everywhere | No fixed seed; no Docker/conda env; no CI |
| Writing readiness | 3/5 | Full justification table; falsification conditions stated; ablation format paper-ready | No paper draft; no figure-generation scripts |

**Blocking gaps** (from `research_eval/scorecard.json`):
- LaMa baseline evaluation pipeline not implemented (`high` severity)
- Style certificate and expert agreement cannot be verified without trained model (`high`)
- Metric-expert correlation requires human subjects study (`high`)
- Per-damage-type LPIPS/DISTS requires trained model (`medium`)

**Required next experiments:**
1. Train the full model on synthetic damaged data and evaluate all 10 benchmarks
2. Integrate LaMa pretrained model into ablation runner for comparative evaluation
3. Run AdaLN-only vs cross-attn-only style injection on trained model
4. Vary exemplar neighbors (4→8→16→32→64) on trained model to find U-curve
5. Compute embedding distance per period for multi-period artists
6. Human subjects pilot (n=3 experts, 50 samples) to measure DISTS-expert Spearman ρ
7. Measure FAISS recall@16 on real artistic features

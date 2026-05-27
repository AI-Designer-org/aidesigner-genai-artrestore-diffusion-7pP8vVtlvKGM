# Experiment Coverage Map

Maps upstream research contract requirements and architect-proposed ablations to
implemented validation artifacts. Items marked `TODO: unverified` are not yet
covered by the validation suite.

---

## 1. Baseline Requirements (from research contract)

| Baseline | Status | Coverage | Evidence File |
|---|---|---|---|
| LaMa (FFT inpainting) | `TODO: unverified` | Not integrated — requires pretrained LaMa evaluation script | — |
| SD Inpainting (no conditioning) | `approximated` | Ablation config: `exemplar_dim=0` + `style_injection="none"` | `run_ablations.py` (ablation `no_exemplar_memory`) |
| SD Inpainting + CLIP text | `approximated` | Ablation config: `exemplar_dim=0` (text-style proxy) | `run_ablations.py` (ablation `text_style_only`) |
| StyleGAN2 inversion + inpainting | `TODO: unverified` | Requires external pipeline integration | — |

**Gap:** LaMa and StyleGAN2 baselines are identified but not integrated. Without them,
the architecture cannot claim superiority.

---

## 2. Evaluation Requirements (from research contract)

| Requirement | Target | Status | Coverage |
|---|---|---|---|
| LPIPS per damage type | ≤ 0.08 | `TODO: unverified` | Requires trained model + real artwork |
| DISTS per damage type | ≤ 0.06 | `TODO: unverified` | Requires trained model + real artwork |
| FID per artist | — | `TODO: unverified` | Requires trained model |
| Style certificate violation rate | < 10% patches > 3σ | `partial` | Metric defined in `AttributionRenderer.style_certificate()`; trained evaluation pending |
| Style embedding distance | ≤ 2σ of undamaged self-dist | `partial` | Metric defined; trained evaluation pending |
| Effective # attended exemplars | ≥ 3 | `partial` | `TestExemplarMemoryDiversity` tests on random features |
| Per-type LPIPS std dev | ≤ 0.05 | `TODO: unverified` | Requires trained model |
| Expert panel rating (style) | ≥ 4.0/5, Fleiss' κ ≥ 0.6 | `TODO: unverified` | Human study required |
| Expert panel rating (seams) | ≥ 3.5/5 | `TODO: unverified` | Human study required |
| Spearman ρ (DISTS × expert) | ≥ 0.7 | `TODO: unverified` | Human study required |
| Per-damage-type breakdown | All 5 types | `partial` | `TestDamageTypeUniformity` uses proxy metrics only |

**Gap:** 7 of 11 automated metrics are pending trained model evaluation. 4 of 4 expert
metrics require human studies. The proxy benchmarks validate the infrastructure but
not the targets.

---

## 3. Single-Field Ablations (from architect's traceability table)

| # | Ablation | Config Change | Status | Coverage |
|---|---|---|---|---|
| 1 | Disable exemplar memory | `exemplar_dim=0` | ✅ | `run_ablations.py::no_exemplar_memory` |
| 2 | Disable artist embedding | `style_injection="none"` | ✅ | `run_ablations.py::no_artist_embedding` |
| 3 | Remove boundary gating | `boundary_width=0` | ✅ | `run_ablations.py::no_boundary_gate` |
| 4a | AdaLN-only style injection | `style_injection="adaln"` | ✅ | `run_ablations.py::adaln_only` |
| 4b | Cross-attn-only style inj. | `style_injection="cross_attn"` | ✅ | `run_ablations.py::cross_attn_only` |
| 5a | Few exemplar neighbors | `n_exemplar_neighbors=4` | ✅ | `run_ablations.py::few_neighbors` |
| 5b | Many exemplar neighbors | `n_exemplar_neighbors=64` | ✅ | `run_ablations.py::many_neighbors` |
| 6a | No style loss | `style_loss_weight=0.0` | ✅ | `run_ablations.py::no_style_loss` |
| 6b | High style loss | `style_loss_weight=0.5` | ✅ | `run_ablations.py::high_style_loss` |
| 7a | No entropy regularisation | `exemplar_attn_loss_weight=0.0` | ✅ | `run_ablations.py::no_attn_reg` |
| 7b | High entropy regularisation | `exemplar_attn_loss_weight=0.1` | ✅ | `run_ablations.py::high_attn_reg` |
| 8 | Text-only style vs exemplar | `exemplar_dim=0` | ✅ | `run_ablations.py::text_style_only` |

**All 8 architect-proposed ablations are implemented.** Note: measurements on randomly
initialized models reflect initialization noise, not architectural differences.

---

## 4. Synthetic Benchmarks Implemented

| Benchmark | Type | File |
|---|---|---|
| UNet forward shape propagation | Unit test | `test_model.py::TestShapes::test_unet_output_shape` |
| Variable latent size | Unit test | `test_model.py::TestShapes::test_unet_variable_latent_size` |
| VAE encode-decode | Unit test | `test_model.py::TestShapes::test_vae_encode_decode` |
| Full training forward (all losses) | Unit test | `test_model.py::TestShapes::test_full_model_forward_train` |
| Inference pipeline | Unit test | `test_model.py::TestShapes::test_inference_pipeline_shape` |
| Exemplar memory varying channels | Unit test | `test_model.py::TestShapes::test_exemplar_memory_varying_channels` |
| Gradient flow (all params) | Unit test | `test_model.py::TestGradients::test_all_params_receive_gradients` |
| No NaN gradients | Unit test | `test_model.py::TestGradients::test_no_nan_gradients` |
| Exemplar memory gradient | Unit test | `test_model.py::TestGradients::test_gradient_flow_through_exemplar_memory` |
| Block gradient flow | Unit test | `test_model.py::TestGradients::test_art_restore_block_gradient_flow` |
| Mask-type invariance (5 types) | Correctness | `test_model.py::TestCorrectness::test_mask_type_invariance` |
| Forward process variance | Correctness | `test_model.py::TestCorrectness::test_scheduler_forward_process` |
| DDIM determinism | Correctness | `test_model.py::TestCorrectness::test_scheduler_ddim_deterministic` |
| Distance transform basic | Correctness | `test_model.py::TestCorrectness::test_distance_transform_basic` |
| Style certificate properties | Correctness | `test_model.py::TestCorrectness::test_style_certificate_properties` |
| Style certificate perfect match | Correctness | `test_model.py::TestCorrectness::test_style_certificate_perfect_match` |
| bf16 numerical safety | Numerics | `test_model.py::TestNumerics::test_bf16_unet_forward` |
| Spatial attention bf16 | Numerics | `test_model.py::TestNumerics::test_spatial_attention_bf16` |
| Extreme mask values | Numerics | `test_model.py::TestNumerics::test_extreme_mask_values` |
| Large batch | Numerics | `test_model.py::TestNumerics::test_large_batch` |
| Damage-type uniformity (5 types) | Domain benchmark | `test_benchmarks.py::TestDamageTypeUniformity` |
| Style certificate discrimination | Domain benchmark | `test_benchmarks.py::TestStyleCertificate` |
| VAE reconstruction MSE | Domain benchmark | `test_benchmarks.py::TestReconstructionFidelity` |
| Mode collapse check | Domain benchmark | `test_benchmarks.py::TestReconstructionFidelity::test_vae_reconstruction_no_collapse` |
| Attention diversity | Domain benchmark | `test_benchmarks.py::TestExemplarMemoryDiversity::test_attention_diversity` |
| ANN search recall | Domain benchmark | `test_benchmarks.py::TestExemplarMemoryDiversity::test_ann_search_recall` |
| Gate blend weight range | Domain benchmark | `test_benchmarks.py::TestBoundaryGate` |
| CFG conditioning | Domain benchmark | `test_benchmarks.py::TestCFGConditioning` |
| Attribution spatial coherence | Domain benchmark | `test_benchmarks.py::TestAttributionQuality` |
| Empty attribution | Domain benchmark | `test_benchmarks.py::TestAttributionQuality::test_attribution_empty_weights` |
| DDIM schedule validity | Domain benchmark | `test_benchmarks.py::TestDDIMCoherence` |
| DDIM step reduces noise | Domain benchmark | `test_benchmarks.py::TestDDIMCoherence::test_ddim_step_reduces_noise` |
| Mask encoder resolution | Domain benchmark | `test_benchmarks.py::TestMaskEncoderScales` |
| Memory bank capacity scaling | Domain benchmark | `test_benchmarks.py::TestMemoryBankCapacity` |
| Ablation comparison (11 configs) | Ablation | `run_ablations.py` |
| GPU memory profiling | Profiling | `profile_model.py` |
| FLOP estimation | Profiling | `profile_model.py` |

**Total: 37 benchmarks/tests implemented.**

---

## 5. Metrics Reported

| Metric | Where Implemented | Status |
|---|---|---|
| Noise prediction MSE | `run_ablations.py` (ablation runner) | ✅ Implemented |
| Style loss (cosine distance) | `run_ablations.py` (ablation runner) | ✅ Implemented |
| Effective # attended exemplars | `run_ablations.py`, `test_benchmarks.py` | ✅ Implemented |
| Forward pass time (ms) | `run_ablations.py`, `profile_model.py` | ✅ Implemented |
| Total / trainable params | `run_ablations.py`, `profile_model.py` | ✅ Implemented |
| Peak GPU memory (GiB) | `profile_model.py` | ✅ Implemented |
| Operator-level breakdown | `profile_model.py` | ✅ Implemented |
| Per-damage-type output std | `test_benchmarks.py::TestDamageTypeUniformity` | ✅ Implemented |
| Reconstruction MSE | `test_benchmarks.py::TestReconstructionFidelity` | ✅ Implemented |
| Style certificate violation rate | `test_benchmarks.py::TestStyleCertificate` | ✅ Implemented |
| Style certificate mean distance | `test_benchmarks.py::TestStyleCertificate` | ✅ Implemented |
| **LPIPS per damage type** | — | ❌ Requires trained model |
| **DISTS per damage type** | — | ❌ Requires trained model |
| **FID per artist** | — | ❌ Requires trained model |
| **Expert ratings** | — | ❌ Requires human study |

---

## 6. Can the Benchmark Suite Distinguish the Architecture from a Trivial Baseline?

**Current state (random init):** Partially. The benchmarks can detect:
- Whether the model produces NaN/Inf outputs (critical failure)
- Whether all parameters receive gradients (implementation correctness)
- Whether attention diversity is above chance
- Whether boundary gate has collapsed to identity or all-blur
- Whether exemplar memory produces different outputs from no-memory

**After training:** The full suite will be able to distinguish:
- This architecture vs LaMa (via LPIPS/DISTS per damage type)
- This architecture vs SD Inpainting (via style certificate)
- This architecture vs text-only style conditioning (via attribution quality)
- Ablation variants (via comparative metrics)

**Falsification conditions** that can already be tested:
- Condition 4 (damage-type uniformity): ✅ Via `TestDamageTypeUniformity`
- Condition 1 (style certificate): ⚠️ On random features, not on trained predictions
- Conditions 2-3 (expert agreement, metric correlation): ❌ Need human study

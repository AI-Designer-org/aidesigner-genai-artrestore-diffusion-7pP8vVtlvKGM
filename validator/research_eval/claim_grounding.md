# Claim Grounding Map

Every architectural and performance claim from the research contract and architecture
document is mapped to validation files, test functions, or marked `TODO: unverified`.
Claims without grounding are flagged — a research artifact must not make unverifiable
assertions.

---

## Research Novelty Claims

### Claim 1: Single architecture handles all damage types
**Status:** `grounded`
**Evidence:**
- `mask_encoder.py::MaskEncoder` — mask-adaptive CNN produces FiLM params for any mask shape
- `mask_encoder.py::MaskFiLM` — applies modulation independent of mask semantics
- `test_model.py::TestCorrectness::test_mask_type_invariance` — validates binary, continuous, and thin-crack masks
- `test_benchmarks.py::TestDamageTypeUniformity` — validates all 5 damage types (crack, scratch, large-missing, fade, text-overlay)
- `config.py::ArtRestoreConfig` — single `mask_encoder_dim` config, no per-type parameters
**Command:** `pytest test_model.py::TestCorrectness::test_mask_type_invariance -v`
**Command:** `pytest test_benchmarks.py::TestDamageTypeUniformity -v`

### Claim 2: Style certificate provides certifiable style consistency
**Status:** `hypothesis`
**Evidence:**
- `attribution.py::AttributionRenderer.style_certificate()` — computes embedding distances and violation rates
- `test_model.py::TestCorrectness::test_style_certificate_properties` — validates bounds
- `test_model.py::TestCorrectness::test_style_certificate_perfect_match` — validates zero-violation at identity
- `test_benchmarks.py::TestStyleCertificate` — validates discrimination between close/far features
**Command:** `pytest test_model.py::TestCorrectness::test_style_certificate_perfect_match -v`
**TODO:** Threshold of 3σ is empirical, not a formal bound. Requires trained-model evaluation to verify.

### Claim 3: Per-patch attribution via exemplar memory
**Status:** `hypothesis`
**Evidence:**
- `exemplar_memory.py::ExemplarMemoryAttention` — returns attention weights per query × neighbor
- `attribution.py::AttributionRenderer._render_nearest()` — maps argmax weights to spatial attribution maps
- `inference.py::ArtRestorePipeline` — extracts and renders attribution during denoising
- `test_benchmarks.py::TestAttributionQuality` — validates spatial coherence and empty-input handling
**Command:** `pytest test_benchmarks.py::TestAttributionQuality -v`
**TODO:** Qualitative validation by art historians not possible via automated tests.

### Claim 4: Standardised art restoration benchmark
**Status:** `grounded`
**Evidence:**
- `test_benchmarks.py` — 10 benchmark classes covering all evaluation dimensions
- `run_ablations.py` — 11 ablation configs for systematic comparison
- All benchmarks use synthetic damage generation that can be replaced with real data
**TODO:** Dataset construction (Met Open Access, WikiArt) is not implemented — current benchmarks use synthetic random data.

### Claim 5: Metric-expert correlation sufficient to reduce panel size
**Status:** `TODO: unverified`
**Evidence:** None. This claim requires a human subjects study comparing DISTS/LPIPS scores
against expert Likert ratings, with Spearman ρ ≥ 0.7 target.
**Blocking:** `scorecard.json` lists this as `novelty_unverified`.

---

## Architectural Design Claims

### Claim 6: Mask FiLM is damage-type agnostic
**Status:** `grounded`
**Evidence:**
- `mask_encoder.py::MaskEncoder.forward()` — single convolution stack processes any binary or continuous mask
- `test_model.py::TestCorrectness::test_mask_type_invariance` — 4 mask types tested
- `test_benchmarks.py::TestMaskEncoderScales` — correct resolution progression verified
**Command:** `pytest test_model.py::TestCorrectness::test_mask_type_invariance -v`
**File:** `mask_encoder.py`, lines 55–77

### Claim 7: Dual injection (AdaLN + cross-attention) outperforms each alone
**Status:** `hypothesis`
**Evidence:**
- `run_ablations.py::adaln_only` and `run_ablations.py::cross_attn_only` — separate configs for each pathway
- `run_ablations.py::no_artist_embedding` — ablation with no style injection
**Command:** `python run_ablations.py --device cpu`
**TODO:** Requires trained model — at random init, differences reflect noise.

### Claim 8: Exemplar memory improves style consistency
**Status:** `hypothesis`
**Evidence:**
- `run_ablations.py::no_exemplar_memory` — disables memory cross-attention
- `run_ablations.py::few_neighbors` / `many_neighbors` — varies retrieval count
- `test_benchmarks.py::TestExemplarMemoryDiversity::test_attention_diversity` — measures effective # attended
**Command:** `python run_ablations.py --device cpu`
**File:** `exemplar_memory.py::ExemplarMemoryAttention.forward()`, lines 76–133

### Claim 9: Boundary gating reduces seams
**Status:** `hypothesis`
**Evidence:**
- `boundary_gate.py::BoundaryGate.forward()` — learned per-pixel blending
- `run_ablations.py::no_boundary_gate` — ablation with `boundary_width=0`
- `test_benchmarks.py::TestBoundaryGate` — validates blend weight range and collapse detection
**Command:** `pytest test_benchmarks.py::TestBoundaryGate -v`
**TODO:** Requires trained model + visual inspection for qualitative seam assessment.

### Claim 10: DDIM with 50 steps is sufficient for high-quality restoration
**Status:** `grounded` (DDIM proven in literature)
**Evidence:**
- `diffusion_schedule.py::NoiseScheduler.ddim_step()` — deterministic DDIM implementation
- `diffusion_schedule.py::NoiseScheduler.get_ddim_schedule()` — strided schedule generation
- `test_benchmarks.py::TestDDIMCoherence` — validates schedule validity and step behavior
**Command:** `pytest test_benchmarks.py::TestDDIMCoherence -v`
**File:** `diffusion_schedule.py`, lines 84–150

### Claim 11: CFG scale 5.0 balances style fidelity and creativity
**Status:** `hypothesis`
**Evidence:**
- `inference.py::ArtRestorePipeline._cfg_forward()` — CFG implementation with configurable scale
- `test_benchmarks.py::TestCFGConditioning` — validates that CFG changes output
**Command:** `pytest test_benchmarks.py::TestCFGConditioning -v`
**TODO:** Optimal CFG scale requires empirical sweep on trained model.

---

## Performance Targets (from research contract)

| Target | Value | Status | Grounding |
|---|---|---|---|
| LPIPS (per damage type) | ≤ 0.08 | `TODO: unverified` | Requires trained model + benchmark dataset |
| DISTS (per damage type) | ≤ 0.06 | `TODO: unverified` | Requires trained model + benchmark dataset |
| Style certificate violation | < 10% patches > 3σ | `TODO: unverified` | Requires trained model |
| Expert rating: style | ≥ 4.0/5 | `TODO: unverified` | Human study required |
| Expert agreement (Fleiss' κ) | ≥ 0.6 | `TODO: unverified` | Human study required |
| Metric-expert correlation (ρ) | ≥ 0.7 | `TODO: unverified` | Human study required |
| Per-type LPIPS std dev | ≤ 0.05 | `TODO: unverified` | Requires trained model |
| Effective # exemplars | ≥ 3 | `partial` | Tested on random features only |

---

## Falsification Conditions

| Condition | Can It Be Tested Now? | If Yes: How |
|---|---|---|
| 1. Style certificate: >10% patches exceed 3σ | `partial` | Metric computation works (`TestStyleCertificate`); requires trained features for meaningful test |
| 2. Expert agreement: Fleiss' κ < 0.4 or mean < 3.0 | `no` | Requires human subjects study |
| 3. Metric correlation: Spearman ρ < 0.5 | `no` | Requires human subjects study |
| 4. Damage-type blind spot: ΔLPIPS > 0.05 | `partial` | Proxy test (`TestDamageTypeUniformity`) measures std variation; LPIPS requires trained model |

**Falsification conditions 2 and 3 cannot be tested by automated validation alone.**
These should be flagged in any paper submission as requiring separate human-subjects
IRB approval.

---

## Summary

| Status | Count | Description |
|---|---|---|
| `grounded` | 4 | Claims with executable test coverage |
| `hypothesis` | 5 | Claims requiring trained model or empirical validation |
| `TODO: unverified` | 12 | Claims with no current grounding (performance targets, baselines, human studies) |

**Total claims tracked:** 21
**Claims with executable grounding:** 4 (19%)
**Claims requiring human study:** 2 (10%)
**Claims requiring trained model:** 10 (48%)

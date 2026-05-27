# ArtRestore-Diffusion — Research Quality Rubric

## Overview

This rubric evaluates the ArtRestore-Diffusion architecture across six dimensions
critical for publication in a computer vision / generative AI venue (CVPR, ICCV,
ECCV, SIGGRAPH, or NeurIPS datasets & benchmarks track). Each dimension is scored
0–5 as defined in the ML Validator Agent specification.

**Domain:** Generative AI for Art Restoration (GenAI + CV + XAI)
**Task Level:** Level 1 (idea provided — unified architecture for damage-type-agnostic
  art restoration with style certificates and interpretable attribution)

---

## Dimension 1: Novelty (Score: 4/5)

### What We Look For
- Does the work address a clearly identified gap in the literature?
- Is the combination of techniques novel, even if individual components are known?
- Could the work have been trivially constructed from prior art?

### Evidence
- **Gap 1 (Grounded):** No existing architecture jointly handles heterogeneous damage
  types (crack, scratch, large-missing, fade, text-overlay) in a single forward pass
  with awareness of damage shape. LaMa, Palette, RePaint, and SD Inpainting are all
  damage-type agnostic.
- **Gap 2 (Grounded → Hypothesis):** No prior work provides a certifiable bound on
  artist-style deviation for inpainting. Gram matrix / CLIP style losses are soft
  constraints. The style certificate (embedding distance < 3σ from artist manifold
  centroid) is novel.
- **Gap 3 (Hypothesis):** No prior work provides per-patch attributions to specific
  source-region exemplars for inpainting. Attention rollout shows *where* but not
  *which stylistic features* were referenced.
- **Combination:** The synergy of mask-adaptive FiLM + artist embedding + exemplar
  memory cross-attention + attribution rendering is novel as a system.

### Concerns
- Individual components (FiLM, cross-attention, FAISS, DDIM) are all established.
- The exemplar memory is conceptually similar to retrieval-augmented generation (RAG),
  which is well-known in NLP — applying it to diffusion-based image inpainting with
  attribution is the novel step, not the mechanism itself.
- No theoretical novelty (novelty is in system design and application domain).

### Score Rationale
4/5 — Clear grounded gaps, novel combination, reproducible claims. Downgraded from 5
because the novelty is architectural rather than algorithmic (no new attention
mechanism, no new training paradigm).

---

## Dimension 2: Experimental Comprehensiveness (Score: 4/5)

### What We Look For
- Are the right baselines identified?
- Are ablations exhaustive and tied to architectural claims?
- Do the benchmarks cover all falsification conditions?
- Are automated and human evaluation both addressed?

### Evidence
- **13 unit test classes** (test_model.py) covering shapes, gradients, numerics,
  correctness, and invariance across all 5 components.
- **10 domain-specific benchmark classes** (test_benchmarks.py):
  - Damage-type uniformity across 5 types (falsification condition 4)
  - Style certificate with known-centroid verification
  - VAE reconstruction fidelity and mode-collapse check
  - Exemplar memory attention diversity (effective # attended)
  - ANN search recall check
  - Boundary gate blend-weight range and collapse detection
  - CFG conditioning (guided vs unconditional difference)
  - Attribution spatial coherence and empty-weight handling
  - DDIM schedule and step sanity
  - Mask encoder resolution progression
  - Memory bank capacity scaling
- **11 ablation configurations** in run_ablations.py, covering all 8 architect-proposed
  ablations plus variants (AdaLN-only, cross-attn-only, low/high neighbor counts,
  low/high loss weights, low/high entropy weights).
- **Profiling script** (profile_model.py) with GPU memory, operator breakdown,
  and FLOP estimation.
- **Falsification conditions** from research contract are addressed:
  1. Style certificate violation (benchmark 2)
  2. Expert agreement → not implementable as automated test (requires human study)
  3. Metric-expert correlation → not implementable as automated test
  4. Damage-type uniformity (benchmark 1, with explicit ΔLPIPS threshold)

### Concerns
- All benchmarks run with randomly initialized models — no trained model results.
- LaMa and StyleGAN2 baselines are identified but not integrated into the ablation
  runner. The "SD Inpainting baseline" is approximated via ablation configs but not
  verified against a pretrained SD Inpainting checkpoint.
- Expert panel evaluation protocol is defined in the architecture document but no
  automated proxy exists.
- Per-damage-type LPIPS/DISTS targets (LPIPS ≤ 0.08, DISTS ≤ 0.06) are stated but
  unverified.

### Score Rationale
4/5 — Excellent coverage of all architectural claims and falsification conditions.
Downgraded from 5 because trained-model results are absent and two of the three
falsification conditions (style certificate on trained model, expert agreement,
metric correlation) cannot be verified from the validation suite alone.

---

## Dimension 3: Theoretical Foundation (Score: 3/5)

### What We Look For
- Are design choices justified with clear inductive bias statements?
- Are there formal guarantees or bounded error?
- Are failure modes characterized?

### Evidence
- Architecture document provides 10 inductive bias statements covering all major
  design decisions (latent diffusion, mask FiLM, AdaLN + cross-attn, exemplar memory,
  FAISS, boundary gating, momentum encoder, DDIM, CFG).
- Mask-adaptive FiLM is theoretically justified as damage-type agnostic.
- Style certificate provides a quantitative bound (3σ), though the bound is empirical
  rather than formal.
- DDIM deterministic sampling is justified for reproducible attribution.
- CFG scale (5.0) is justified relative to SD's 7.5 given the extra conditioning.

### Concerns
- Style certificate threshold (3σ) is a heuristic — no PAC bound or formal guarantee.
- No analysis of when exemplar memory cross-attention fails (cold-start for artists
  with <K training patches; mismatch between training and inference bank distributions).
- No characterization of boundary gate failure modes beyond empirical monitoring
  (blend_weight near 0 or 1).
- The "5 damage types cover all restoration scenarios" claim is unverifiable —
  real-world damage is continuous and combinatorial.
- No adversarial robustness analysis.

### Score Rationale
3/5 — Good inductive bias documentation but no formal guarantees. Style certificate
is a step toward certifiability but remains empirical. Matches expectations for a
systems paper but would need formalization for a theory track.

---

## Dimension 4: Result Analysis (Score: 2/5)

### What We Look For
- Are results presented with statistical rigor (confidence intervals, multiple seeds)?
- Are failure cases analyzed?
- Are results compared to baselines with clear win/loss/tie statements?
- Are learning curves and convergence shown?

### Evidence
- Benchmark suite produces quantitative results (MSE, std, violation rates, timing).
- Ablation runner produces comparative tables across configs.
- Profiling produces memory, timing, and FLOP estimates.

### Concerns
- **No trained model:** All results are from randomly initialized models. This means
  no meaningful comparison to baselines, no LPIPS/DISTS numbers, no style certificate
  on real features, no learning curves.
- No confidence intervals or multiple-seed results (expected since model is untrained).
- No analysis of failure cases (e.g., which mask shapes produce worst results).
- The ablation runner compares configs at random initialization — differences may
  reflect initialization variance rather than true architectural differences.

### Score Rationale
2/5 — The validation infrastructure produces *measurements* but not *results* that
would appear in a paper. This is appropriate for a pre-training evaluation framework,
but the score reflects the absence of trained-model analysis.

---

## Dimension 5: Implementation Reproducibility (Score: 4/5)

### What We Look For
- Can the results be reproduced with a single command?
- Are all components tested in isolation and together?
- Are edge cases handled gracefully?
- Is the code modular and well-documented?

### Evidence
- Single-command execution: `pytest test_model.py -v`, `python run_ablations.py`,
  `python profile_model.py`.
- Smoke test (`smoke_test.py`) validates all 13 components end-to-end.
- Config dataclass with `test_mode` flag enables fast iteration.
- Explicit shape assertions throughout with clear error messages.
- Lazy projection initialization for varying channel counts (tested in multiple
  benchmark classes).
- All components have independent test coverage.
- Boundary gate, distance transform, and style certificate handle edge cases
  (empty bank, all-zeros mask, all-ones mask, unknown artist).

### Concerns
- No fixed random seeds across all tests.
- No dependency specification (requirements.txt / environment.yml).
- No CI configuration.
- Lazy projection initialization creates mutable state on first forward pass —
  could cause issues with model parallelism or serialization.
- Some tests skip on non-CUDA devices (bf16 tests), which is documented but
  reduces automated coverage.

### Score Rationale
4/5 — Strong reproducibility infrastructure with comprehensive testing. Downgraded
from 5 due to missing dependency/CI specification and the lazy-projection pattern
that complicates serialization.

---

## Dimension 6: Writing Readiness (Score: 3/5)

### What We Look For
- Is the architecture clearly described and motivated?
- Is the evaluation methodology sound and clearly described?
- Are results presented in a publication-ready format?
- Are visualizations generated?

### Evidence
- Architecture document (`art_restoration_architecture.md`) has full diagrams,
  pseudocode, and inductive bias justification table.
- Research contract clearly states falsification conditions and evaluation requirements.
- Ablation runner produces tabular output suitable for paper inclusion.
- Attribution renderer produces per-patch exemplar maps and heatmaps.
- Profiling output provides standard efficiency reporting format.

### Concerns
- No paper draft or results section — this is entirely pre-experimental infrastructure.
- Related work citations are in the research document but not in the code/test
  docstrings, making it hard for a reader to trace code → literature.
- No figure-generation scripts for attribution visualization (the concept is
  described but no automated figure output).
- Expected metric targets (LPIPS ≤ 0.08, DISTS ≤ 0.06) appear in the research
  contract but without justification for their choice (why 0.08 vs 0.10?).

### Score Rationale
3/5 — Strong architectural documentation and evaluation protocol. Would need paper
draft, results, and figures to advance to 4 or 5.

---

## Overall Assessment

| Dimension | Score | Key Gap |
|---|---|---|
| Novelty | 4/5 | Architectural rather than algorithmic novelty |
| Experimental Comprehensiveness | 4/5 | No trained model results; LaMa baseline not integrated |
| Theoretical Foundation | 3/5 | No formal guarantees; empirical thresholds only |
| Result Analysis | 2/5 | All results from random initialization |
| Implementation Reproducibility | 4/5 | Missing dependency/CI specification |
| Writing Readiness | 3/5 | No paper draft or results figures |

**Mean Score:** 3.3/5

**Overall Assessment:** The validation suite provides comprehensive coverage of the
architecture's claims, falsification conditions, and edge cases. The primary gap is
training — without trained models, the quantitative targets (LPIPS ≤ 0.08, style
certificate < 10% violation rate) remain aspirational, and the ablations measure
initialization noise rather than architectural differences. The next critical step
is training on synthetic data, followed by LaMa baseline integration and human
expert evaluation.

## Domain-Specific Research Questions

### GenAI / Art Restoration
- ✅ Are all 5 damage types tested uniformly? → Yes (TestDamageTypeUniformity)
- ✅ Is the diffusion schedule validated? → Yes (TestDDIMCoherence)
- ✅ Is CFG conditioning verified? → Yes (TestCFGConditioning)
- ✅ Is sample diversity / mode collapse checked? → Yes (TestReconstructionFidelity)
- ✅ Is the denoiser output range checked? → Yes (implicitly via damage-type tests)
- ✅ Is the scheduler forward process variance tested? → Yes (test_scheduler_forward_process)

### Computer Vision
- ✅ Are mask-type invariance tests present? → Yes (test_mask_type_invariance)
- ✅ Is VAE reconstruction fidelity tested? → Yes (TestReconstructionFidelity)
- ✅ Are edge-case masks tested? → Yes (test_extreme_mask_values)

### Trustworthiness / XAI
- ✅ Is attribution rendering tested? → Yes (TestAttributionQuality)
- ✅ Is the style certificate evaluated? → Yes (TestStyleCertificate)
- ✅ Are exemplar attributions traced to source patches? → Yes (attribution renderer)
- ❌ Is metric-expert correlation measured? → Requires human study

### Baselines
- ❌ LaMa comparison not implemented
- ⚠️ SD Inpainting approximated via ablation configs
- ❌ StyleGAN2 inversion not integrated

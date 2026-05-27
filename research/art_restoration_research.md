# Generative AI for Art Restoration — Research Lifecycle Contract

**Generated:** 2026-05-27
**Domains:** Generative AI (GenAI), Computer Vision (CV), Trustworthiness / XAI

---

## 1. Domain Identification

| Domain | Relevance |
|---|---|
| **GenAI** | StyleGAN2, diffusion inpainting, CycleGAN, style-conditioned generation |
| **CV** | Image inpainting, style transfer, attention visualization, semantic segmentation of damage |
| **Trustworthiness / XAI** | Style loss functions, contrastive learning for artistic consistency, attention map attribution |

---

## 2. Landscape Summary

### Image Inpainting Architectures

- **Partial / Gated Convolutions (DeepFillv2, GC-Mask)** — mask-aware convolution; effective for small-to-medium holes; struggles with large missing regions (>30% of image) and semantic coherence. O(T²) in principle but efficient in practice due to local receptive field. Weak long-range context.

- **Attention-Based Inpainting (LaMa, TFill, CTN)** — LaMa uses fast Fourier convolutions for large receptive fields; TFill uses patch-match attention. LaMa generalises well to large masks. Attention maps are interpretable. O(T log T) for FFT-based; O(T²) for patch-match attention. Transformer-based variants (Masked ViT) provide global context but incur quadratic cost at high resolution.

- **Diffusion-Based Inpainting (RePaint, Palette, Blended Diffusion, SD Inpainting)** — iterative denoising from noise conditioned on known context. RePaint uses a pretrained DDPM and only modifies the sampling trajectory; SD Inpainting fine-tunes a latent diffusion model on masked inputs. State-of-the-art quality for large holes. Style preservation via text conditioning (SD) or classifier-free guidance. Slow (50–1000 steps). Palette unifies several image-to-image tasks (colourisation, inpainting, uncropping) under one diffusion framework.

- **Style-Conditioned Generation (StyleGAN2/3 via e4e/PTI, Diffusion + LoRA/DreamBooth)** — StyleGAN2's style space (W+) enables strong style disentanglement; inversion + optimisation can reconstruct artistic style. Diffusion + LoRA fine-tunes a low-rank adapter on artist-specific works. Neither is explicitly designed for inpainting with arbitrary mask shapes; both require per-artist or per-painting adaptation.

### Style Preservation

- **Neural Style Transfer (AdaIN, StyleSwap, SANet, ArtFlow)** — separates content and style via normalisation or optimal transport. Real-time after training. Limited to transferring style from a reference image; does not *reconstruct* missing content.

- **Style Loss (Gram matrix, CLIP-based, LPIPS)** — Gram matrices capture texture correlations; CLIP-based losses capture semantic style; LPIPS measures perceptual distance. Standard defences against style drift but at best a soft constraint — no formal guarantees.

- **Contrastive Learning for Style (SimSiam, MoCo applied to art)** — learning artist-discriminative embeddings. Used for retrieval/authorship attribution, not yet standard in restoration. Potential for consistency enforcement via embedding proximity.

### Explainability / Validation

- **Attention Rollout / Grad-CAM** — applied to ViT inpainting models to show which source regions the model attends to when filling a hole. Qualitative only.

- **CycleGAN Cycle-Consistency** — forward-backward translation consistency. Can validate that a restored image can be re-damaged back to the original input. Provides an asymmetric reconstruction loss.

- **Automated Metrics** — PSNR, SSIM, LPIPS, FID, KID, DISTS, style-loss distance. No single metric correlates well with expert art-restoration judgment. DISTS (Deep Image Structure and Texture Similarity) is the closest for style+structure.

### Complexity / Properties

| Family | Time | Space | Parallel | Scalability | Hardware Fit | Style Preservation |
|---|---|---|---|---|---|---|
| Gated Conv (DeepFillv2) | O(T) | O(T) | High | Weak | GPU-friendly | Weak (local only) |
| FFT Inpainting (LaMa) | O(T log T) | O(T) | High | Moderate | FFT fast | Moderate (receptive field) |
| Patch-match Attention (TFill) | O(T²) | O(T²) | Low | Poor | Memory-bound | Moderate |
| Diffusion (SD, Palette) | O(step*T) | O(T) | Low (iterative) | Good | GPU + VAE | Strong (text/embed conditioning) |
| StyleGAN2 Inversion | O(T) | O(T) | High | Weak (per-image) | GPU-friendly | Strong (W+ space) |
| CycleGAN validation | O(T) | O(T) | High | N/A | GPU-friendly | N/A |

---

## 3. Novelty Gaps

### Gap 1: Unified architecture across heterogeneous damage types
- **Problem:** Existing inpainting handles one damage type (scratches, large missing regions, fading, text overlay, cracks, abrasions). A single architecture that detects damage type and applies appropriate restoration strategy does not exist.
- **Partial work:** LaMa generalises across mask sizes; Palette unifies image-to-image tasks but not damage-adaptive. No system jointly segments damage type and conditions the restoration pathway.
- **Status:** **Grounded gap** — no published architecture unifies damage classification + specialised restoration in one forward pass.

### Gap 2: Certifiable artist-specific style consistency
- **Problem:** Current style losses (Gram, CLIP, LPIPS) are soft constraints — they reduce style drift but provide no bound on style deviation. For art restoration, curators need confidence that the reconstruction is consistent with the artist's corpus.
- **Partial work:** StyleGAN2 inversion + PTI achieves high-fidelity reconstruction but is per-image. DreamBooth / LoRA adapts diffusion to an artist but can overfit or hallucinate. Neither provides a *certificate* of style consistency.
- **Status:** **Grounded gap** — no published method enforces artist-specific style consistency with formal guarantees (e.g., maximum embedding distance from artist manifold).

### Gap 3: Interpretable attribution for inpainting decisions
- **Problem:** "Why did the model paint a baroque cherub here?" — attention maps show *where* the model looks but not *what stylistic features* it copied. Restoration historians need attribution to source regions + style motifs.
- **Partial work:** Attention rollout on TFill/LaMa-ViT shows spatial attention. Concept-based explanations (TCAV, ACE) applied to art style classification but not to inpainting.
- **Status:** **Hypothesis** — concept-based attributions for inpainting have not been explored. A method that links each generated patch to (a) a source-region exemplar and (b) a learned style concept vector is novel.

### Gap 4: Standardised restoration benchmark
- **Problem:** No widely accepted benchmark exists for art restoration. The Met, WikiArt, and Venice Time Machine datasets are not preprocessed for restoration evaluation.
- **Partial work:** Image inpainting benchmarks (CelebA-HQ, Places2, ImageNet) are photorealistic, not artistic. Art-specific benchmarks (ArtBench, BAM!) are for classification/generation, not restoration.
- **Status:** **Grounded gap** — constructing a benchmark with artist-labelled damage types, multiple damage severities, and expert-rated ground truth is a contribution.

### Gap 5: Automated metrics correlating with expert judgment
- **Problem:** "A smaller expert panel is sufficient" requires that automated metrics correlate well with expert ratings. Current evidence shows PSNR/SSIM/FID have weak-to-moderate correlation with human judgment for artistic images (which are not natural images).
- **Partial work:** DISTS and LPIPS show better correlation for texture/style. No study systematically measures metric-expert correlation for art restoration specifically.
- **Status:** **TODO: unverified** — the correlation of automated metrics with expert art-restoration judgments has not been empirically measured.

---

## 4. Recommended Direction

### Hypothesis

**A single architecture combining (a) damage-aware mask-adaptive latent diffusion with (b) artist-specific style embedding interpolation and (c) region-level attribution via cross-attention to a style exemplar memory can reconstruct heterogeneous damage types while preserving artist-specific style at a level indistinguishable from expert-curated restoration.**

### Justification

- **Mask-adaptive latent diffusion** (extending Palette / SD Inpainting) handles any mask shape and size — no specialised heads needed.
- **Artist-specific style embedding** (learned via contrastive pre-training on an artist's corpus + projected into the diffusion cross-attention keys) enforces style consistency by biasing the sampling trajectory toward the artist manifold.
- **Style exemplar memory** (a bank of patch-level style features from undamaged artist works) enables region-level attribution: each generated patch can be linked to the nearest neighbour in the memory, providing interpretability.
- This framework addresses Gaps 1, 2, and 3 simultaneously: one architecture for all damage (Gap 1), style consistency via embedding conditioning (Gap 2), and attribution via exemplar lookup (Gap 3).

### Expected Observable Behaviour

1. On artificially damaged artworks (masks of crack, scratch, large-missing, fade, text-overlay types), the model achieves LPIPS ≤ 0.08 (lower than LaMA's typical 0.12–0.15 on Places2) and DISTS ≤ 0.06.
2. Artist style embedding proximity (cosine distance between restored patch features and artist corpus feature centroid) stays within 2σ of undamaged self-distance — the "style certificate."
3. Expert ratings (Likert 1–5 for style faithfulness) average ≥ 4.0 with inter-rater agreement (Fleiss' κ ≥ 0.6) and correlate with DISTS (Spearman ρ ≥ 0.7).

### Falsification Condition

The hypothesis is falsified if ANY of the following hold:

1. **Style certificate violated:** The embedding distance from the artist manifold exceeds 3σ of undamaged variance for >10% of generated patches.
2. **Expert agreement fails:** Expert ratings show Fleiss' κ < 0.4, or mean rating < 3.0 for any damage type.
3. **Metric correlation fails:** Spearman ρ between DISTS and expert ratings is < 0.5, making the "smaller expert panel + automated metrics" strategy unsound.
4. **Damage-type blind spot:** The architecture performs significantly worse (ΔLPIPS > 0.05) on one damage type versus another, indicating it is not truly unified.

---

## 5. Research Lifecycle Contract

```yaml
task_level: level_1
domain: GenAI, CV, Trustworthiness/XAI
research_question: >
  Can a single architecture unify heterogeneous damage-type inpainting, enforce
  artist-specific style consistency via conditional diffusion, and provide
  interpretable region-level attribution, all while maintaining metric-expert
  correlation sufficient to reduce expert panel size?
novelty_claims:
  - claim: >
      No published architecture jointly classifies damage type and conditions
      the restoration pathway in a single forward pass, while also providing
      artist-specific style certificates and attention-based region attribution.
    status: grounded
    evidence:
      - "LaMa (Suvorov et al., 2022) — large-mask inpainting via FFT, no damage-type awareness"
      - "Palette (Saharia et al., 2022) — unified I2I diffusion, no artist-style conditioning"
      - "RePaint (Lugmayr et al., 2022) — diffusion inpainting, no attribution mechanism"
      - "StyleGAN2 inversion (Richardson et al., 2021; Roich et al., 2022) — per-image, not inpainting"
      - "DreamBooth (Ruiz et al., 2023) — subject/ style personalisation, not inpainting-focused"

  - claim: >
      No existing work provides a certifiable bound on artist-style deviation
      (style certificate) for inpainting completions.
    status: grounded
    evidence:
      - "Gram matrix / CLIP style losses are soft constraints, not certificates"
      - "No formal bound on embedding distance from artist manifold appears in inpainting literature"

  - claim: >
      Concept-based region-level attribution for inpainting (linking each
      generated patch to a source-region exemplar + style concept) has not
      been demonstrated.
    status: hypothesis
    evidence:
      - "Attention rollout shows spatial attention but not style-concept attribution"
      - "TCAV (Kim et al., 2018) applied to classifiers, not generative inpainting"

  - claim: >
      Automated metrics (DISTS, LPIPS) correlate sufficiently with expert
      judgment on artistic restoration quality to reduce panel size.
    status: "TODO: unverified"
    evidence:
      - "DISTS shows strong texture+structure correlation for natural images"
      - "No published study measures metric-expert correlation for art restoration specifically"

known_related_work:
  - work: "LaMa — Resolution-robust Large Mask Inpainting with Fourier Convolutions (Suvorov et al., 2022)"
    covers: "Strong baseline for arbitrary large-mask inpainting on photorealistic images"
    leaves_open: "No style-conditioning; no damage-type adaptive routing; no artist attribution"

  - work: "Palette — Image-to-Image Diffusion Models (Saharia et al., 2022)"
    covers: "Unified I2I tasks (inpainting, colourisation, uncropping) under one diffusion framework"
    leaves_open: "No artist-specific conditioning; no interpretable attribution; trained per-task"

  - work: "DreamBooth / LoRA fine-tuning for diffusion personalisation"
    covers: "Subject-consistent generation; artist style adaptation via low-rank updates"
    leaves_open: "Not designed for inpainting with arbitrary masks; can overfit; no attribution"

  - work: "RePaint — Inpainting using Denoising Diffusion Probabilistic Models (Lugmayr et al., 2022)"
    covers: "Training-free inpainting via modified sampling trajectory"
    leaves_open: "Slow (1000 steps); no style conditioning; no attribution"

  - work: "Deep Image Structure and Texture Similarity (DISTS, Ding et al., 2020)"
    covers: "Perceptual metric capturing structure + texture; better for artistic images than PSNR/SSIM"
    leaves_open: "Not validated specifically on art restoration versus expert panel judgments"

  - work: "Visual Concept Attribution (TCAV, Kim et al., 2018; ACE, Ghorbani et al., 2019)"
    covers: "Concept-based explanations for image classifiers"
    leaves_open: "Not applied to generative inpainting models; requires concept datasets for art"

baseline_requirements:
  - "Must compare against LaMa (large-mask FFT inpainting) on same artificially damaged dataset"
  - "Must compare against SD Inpainting (base latent diffusion inpainting) without style conditioning"
  - "Must compare against per-image StyleGAN2 inversion + inpainting"
  - "Ablation: style embedding conditioning vs. no conditioning vs. CLIP text conditioning ('restore in the style of Artist')"
  - "Ablation: style exemplar memory offline retrieval vs. per-patch cross-attention"

evaluation_requirements:
  - "Automated: LPIPS, DISTS, FID, style-embedding distance (cosine to artist feature centroid)"
  - "Style certificate: fraction of patches exceeding 3σ from artist manifold (target < 10%)"
  - "Expert panel: minimum 3 art restoration experts rating style faithfulness, plausibility, and attribution quality on Likert 1–5"
  - "Inter-rater reliability: Fleiss' κ ≥ 0.6 threshold"
  - "Metric correlation: Spearman ρ between DISTS and expert ratings, reported with 95% CI"
  - "Damage-type breakdown: results reported separately per damage type (crack, scratch, large-missing, fade, text-overlay)"
  - "Dataset: construct from Met Open Access (≥500 damaged+undamaged pairs per type, artist-stratified) + WikiArt for artist embedding pre-training"

blocking_unknowns:
  - "Whether a single style embedding is sufficient for artists with diverse sub-periods (e.g., Picasso's Blue vs. Cubist vs. Surrealist periods) — if not, each sub-period needs its own embedding, increasing data requirements"
  - "Whether DISTS correlates sufficiently with expert judgment on art restoration (currently unmeasured) — if ρ < 0.5, the strategy of reducing expert panel size is invalid"
  - "Whether exemplar-style cross-attention introduces artefacts at damage boundaries (visible seams) — architectural mitigation (e.g., gating) may be needed"
  - "Whether art restoration experts accept any form of generative restoration for exhibition vs. only for study/research — this affects evaluation criteria and real-world applicability"
  - "GPU memory for joint damage-segmentation + diffusion at high resolution (>1024px) — may require patch-based inference"

claim_status:
  grounded:
    - "No unified damage-type architecture exists (LaMa, Palette, RePaint all damage-type agnostic)"
    - "No style certificate exists (all style losses are soft constraints)"
    - "No standardised art restoration benchmark exists"
  hypotheses:
    - "Concept-based region attribution for inpainting is novel and feasible"
  TODO_unverified:
    - "DISTS–expert correlation sufficient to reduce panel size (requires empirical measurement)"
    - "Single artist embedding sufficient across diverse sub-periods (requires empirical validation)"
    - "Exemplar cross-attention does not introduce boundary artefacts (requires architectural testing)"
```

---

## 6. Implementation Roadmap (High-Level)

### Phase 1 — Benchmark Construction (≈4 weeks)
1. Curate Met Open Access + WikiArt: filter artworks with clear provenance, high resolution (≥1024px)
2. Artist-stratified split: 20 artists with ≥100 works each for embedding pre-training
3. Synthetic damage generation: 5 types (crack, scratch, large-missing, fade, text-overlay) at 3 severity levels
4. Expert baseline: collect expert ratings on 50 random restorations from LaMa (low bar) and SD Inpainting (mid bar)

### Phase 2 — Style Embedding Pre-training (≈3 weeks)
1. Train contrastive artist classifier (SimCLR / MoCo v3 style) on full-artist corpus
2. Extract 512-d embeddings per artist cluster centroid
3. Validate: k-NN artist retrieval accuracy ≥ 90% on held-out works
4. Design style exemplar memory bank (patch-level features from undamaged works per artist)

### Phase 3 — Unified Restoration Architecture (≈8 weeks)
1. Base: Latent Diffusion (SD 2.1 or SDXL backbone)
2. Add mask-adaptive conditioning (mask as 4th channel + mask embedding)
3. Inject artist style embedding into cross-attention (alongside text embedding, or as a separate cross-attention head)
4. Add style exemplar memory cross-attention: each latent patch queries the memory bank, attends to top-k style exemplars
5. Learn gating for damage-boundary seam mitigation

### Phase 4 — Evaluation & Attribution (≈4 weeks)
1. Full evaluation suite on the benchmark (automated metrics)
2. Expert panel evaluation (smaller panel: 3 experts, ~200 samples)
3. Style certificate computation
4. Attribution visualisation: overlay generated patch → nearest exemplar in memory
5. Ablation studies

**Total estimated timeline:** 19 weeks (≈5 months) for first results.

---

## 7. Related Papers Reference

| Paper | Venue | Key Idea |
|---|---|---|
| LaMa (Suvorov et al.) | ICCV 2022 | FFT convolutions for large-mask inpainting |
| Palette (Saharia et al.) | ICCV 2023 | Unified I2I diffusion models |
| RePaint (Lugmayr et al.) | CVPR 2022 | Training-free diffusion inpainting |
| StyleGAN2 (Karras et al.) | CVPR 2020 | Style-based GAN with disentangled W+ space |
| e4e (Richardson et al.) | CVPR 2021 | Encoder for StyleGAN inversion |
| DreamBooth (Ruiz et al.) | CVPR 2023 | Subject/ style personalisation for diffusion |
| LoRA (Hu et al.) | ICLR 2022 | Low-rank adaptation for fine-tuning |
| DISTS (Ding et al.) | ICLR 2021 | Structure-texture similarity metric |
| AdaIN (Huang & Belongie) | CVPR 2017 | Adaptive instance normalisation for style transfer |
| TCAV (Kim et al.) | ICML 2018 | Concept-based model attribution |
| MoCo v3 (Chen et al.) | ICCV 2021 | Contrastive learning with momentum encoder |
| CycleGAN (Zhu et al.) | ICCV 2017 | Cycle-consistent adversarial translation |
| CTN (Yan et al.) | CVPR 2022 | Contextual transformer for inpainting |

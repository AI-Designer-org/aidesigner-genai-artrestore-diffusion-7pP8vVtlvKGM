# ArtRestore-Diffusion Architecture — Output Index

## Files

| File | Description |
|---|---|
| `art_restoration_architecture.md` | **Full architecture blueprint** — ModelConfig, pseudocode, diagrams, justifications, traceability table, ablations, risks |
| `config.py` | Standalone Python `ArtRestoreConfig` dataclass for direct import |

## Key Design Decisions (Summary)

1. **Latent diffusion backbone** (SD) — handles all damage types via a single mask channel
2. **Mask-adaptive FiLM** — lightweight CNN encodes damage mask into multi-scale feature modulations
3. **Artist style embedding** — 512-d contrastive embedding injected via AdaLN + cross-attention
4. **Style exemplar memory** — FAISS-indexed bank of undamaged patch features; cross-attention during denoising
5. **Boundary gating** — learned per-pixel blend at mask edges to prevent seams
6. **Attribution maps** — extracted from exemplar cross-attention weights; each generated patch traces to a real source patch

## Upstream Research Contract Status

| Item | Status | Covered in architecture |
|---|---|---|
| Gap 1 — Unified damage types | `grounded` | mask_encoder + FiLM (single architecture) |
| Gap 2 — Style certificate | `hypothesis` | Artist embedding + exemplar memory + style loss |
| Gap 3 — Interpretable attribution | `hypothesis` | Exemplar memory cross-attention → attribution maps |
| Gap 4 — Benchmark | `grounded` | Data pipeline, not architecture |
| Gap 5 — Metric-expert correlation | `TODO: unverified` | Evaluation protocol, not architecture |

## Suggested Ablations (ordered by criticality)

1. Disable exemplar memory → does style degrade?
2. Disable artist embedding → does exemplar memory alone suffice?
3. Remove boundary gating → are seams visible without it?
4. AdaLN-only vs cross-attn-only style injection → which pathway dominates?
5. Vary n_exemplar_neighbors → U-curve expected for DISTS

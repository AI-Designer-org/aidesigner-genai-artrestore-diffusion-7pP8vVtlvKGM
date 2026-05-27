"""
Style Exemplar Memory with Cross-Attention for ArtRestore-Diffusion.

Retrieval-augmented denoising: UNet features query a pre-built bank of
undamaged artist patch features, then attend over the top-k retrieved
exemplars.

Components:
  - ExemplarMemoryBank    : Data structure for storing/retrieving exemplar features
  - ExemplarMemoryAttention: Cross-attention between UNet features and bank items
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from config import ArtRestoreConfig


class ExemplarMemoryAttention(nn.Module):
    """
    Cross-attention between UNet feature map patches and retrieved
    style exemplars from the artist corpus.

    For each spatial location in the UNet feature map:
      1. Project to query
      2. Use pre-retrieved top-k neighbors from bank (ANN search done externally)
      3. Attend over retrieved neighbors
      4. Project back to original channel dimension

    At training, the bank keys/values are passed in directly (pre-retrieved).
    At inference, they come from a FAISS-indexed bank.

    Uses lazy projection initialization to handle varying channel counts
    across UNet levels.
    """

    def __init__(self, config: ArtRestoreConfig):
        super().__init__()
        self.exemplar_dim = config.exemplar_dim
        self.n_neighbors = config.n_exemplar_neighbors
        self.n_attended = config.n_exemplar_attended

        # Key and value projections for retrieved exemplars (fixed dim D)
        self.key_proj = nn.Linear(self.exemplar_dim, self.exemplar_dim)
        self.value_proj = nn.Linear(self.exemplar_dim, self.exemplar_dim)

        # Lazy projections: created on first forward for each channel count C
        self._query_proj_cache: Dict[int, nn.Linear] = {}
        self._out_proj_cache: Dict[int, nn.Linear] = {}

        # Dropout for attention
        self.dropout = nn.Dropout(config.dropout if hasattr(config, 'dropout') else 0.1)

        self.scale = math.sqrt(self.exemplar_dim)

    def _get_query_proj(self, C: int, device: torch.device, dtype: torch.dtype) -> nn.Linear:
        """Lazy query projection: UNet features (C) → exemplar space (D)."""
        if C not in self._query_proj_cache:
            proj = nn.Linear(C, self.exemplar_dim).to(device=device, dtype=dtype)
            nn.init.normal_(proj.weight, std=0.02)
            nn.init.zeros_(proj.bias)
            self._query_proj_cache[C] = proj
        return self._query_proj_cache[C]

    def _get_out_proj(self, C: int, device: torch.device, dtype: torch.dtype) -> nn.Linear:
        """Lazy output projection: exemplar space (D) → UNet features (C)."""
        if C not in self._out_proj_cache:
            proj = nn.Linear(self.exemplar_dim, C).to(device=device, dtype=dtype)
            nn.init.normal_(proj.weight, std=0.02)
            nn.init.zeros_(proj.bias)
            self._out_proj_cache[C] = proj
        return self._out_proj_cache[C]

    def forward(
        self,
        h: torch.Tensor,
        bank_keys: torch.Tensor,
        bank_vals: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Cross-attention between UNet features and retrieved style exemplars.

        For each spatial location: project to query, retrieve top-k keys/values,
        attend over retrieved neighbors, project back.

        Uses fp32 precision in the softmax for numerical safety.

        Args:
            h:          (B, C, Hf, Wf) — UNet feature map.
            bank_keys:  (B, Nq, k, D)  — top-k retrieved keys per query.
            bank_vals:  (B, Nq, k, D)  — top-k retrieved values per query.
            return_attn: bool — if True, return attention weight distribution.

        Returns:
            h_updated: (B, C, Hf, Wf) — feature map with exemplar information,
                       residual already added (h + out).
            attn_weights: (B, Nq, k) or None — attention weight distribution over
                         retrieved exemplars.

        Shape invariants:
            - Nq = Hf * Wf (must match)
            - k = n_exemplar_neighbors (pre-set during retrieval)
            - D = exemplar_dim (from config)
            - C can vary across calls (lazy projections handle this)
            - dtype in {float32, bfloat16}; uses fp32 for attention softmax
        """
        B, C, Hf, Wf = h.shape
        Nq = Hf * Wf
        k = bank_keys.shape[2]

        # Flatten spatial dims
        h_flat = h.view(B, C, Nq).transpose(-1, -2)                 # (B, Nq, C)

        # ── Step 1: Project to queries (lazy for varying C) ────────
        query_proj = self._get_query_proj(C, h.device, h.dtype)
        queries = query_proj(h_flat)                                 # (B, Nq, D)

        # ── Step 2: Cross-attention over retrieved neighbors ────────
        q = queries.unsqueeze(2)                                     # (B, Nq, 1, D)
        k_proj = self.key_proj(bank_keys)                            # (B, Nq, k, D)
        v_proj = self.value_proj(bank_vals)                          # (B, Nq, k, D)

        # Attention logits: dot product similarity
        attn_logits = (q * k_proj).sum(dim=-1) / self.scale          # (B, Nq, k)

        # Float32 safety for softmax
        attn_weights = F.softmax(attn_logits.float(), dim=-1)        # (B, Nq, k)
        attn_weights = attn_weights.to(h.dtype)
        attn_weights = self.dropout(attn_weights)                    # (B, Nq, k)

        # Attend: weighted sum of top-n_attended exemplars (re-ranking)
        attn_subset = attn_weights[:, :, :self.n_attended]           # (B, Nq, n_attended)
        v_subset = v_proj[:, :, :self.n_attended, :]                 # (B, Nq, n_attended, D)

        attn_vals = (attn_subset.unsqueeze(-1) * v_subset).sum(dim=2)  # (B, Nq, D)

        # ── Step 3: Output projection + residual (lazy for varying C) ──
        out_proj = self._get_out_proj(C, h.device, h.dtype)
        out = out_proj(attn_vals)                                    # (B, Nq, C)
        out = out.transpose(-1, -2).reshape(B, C, Hf, Wf)            # (B, C, Hf, Wf)

        h_updated = h + out                                          # (B, C, Hf, Wf)

        if return_attn:
            return h_updated, attn_weights  # (B, Nq, k) — probability distribution over exemplars

        return h_updated, None


class ExemplarMemoryBank:
    """
    Data structure for the style exemplar memory bank.

    Manages:
      - Storage of patch-level features from undamaged artist works
      - FAASS-compatible interface for ANN retrieval
      - Momentum update of bank features

    This is a non-nn.Module utility that manages CPU/GPU storage.
    In production, this wraps a FAISS index (GPU or CPU).
    """

    def __init__(
        self,
        exemplar_dim: int,
        bank_capacity: int = 500_000,
    ):
        self.exemplar_dim = exemplar_dim
        self.capacity = bank_capacity

        # Bank storage: keys (features), values (metadata), counts
        # Keyed by artist_id
        self._banks = {}  # artist_id → {"keys": (N, D), "meta": (N, 3)}

    def add_artist_patches(
        self,
        artist_id: int,
        keys: torch.Tensor,
        meta: torch.Tensor,
    ):
        """
        Add patch-level features for an artist.

        keys: (N, exemplar_dim) — patch features
        meta: (N, 3) — [image_id, patch_x, patch_y] provenance
        """
        N = keys.shape[0]
        if N > self.capacity:
            # Subsample if exceeding capacity
            idx = torch.randperm(N)[:self.capacity]
            keys = keys[idx]
            meta = meta[idx]

        if artist_id not in self._banks:
            self._banks[artist_id] = {"keys": keys, "meta": meta}
        else:
            # Concatenate (with capacity limit)
            existing = self._banks[artist_id]
            all_keys = torch.cat([existing["keys"], keys], dim=0)
            all_meta = torch.cat([existing["meta"], meta], dim=0)

            if all_keys.shape[0] > self.capacity:
                idx = torch.randperm(all_keys.shape[0])[:self.capacity]
                all_keys = all_keys[idx]
                all_meta = all_meta[idx]

            self._banks[artist_id] = {"keys": all_keys, "meta": all_meta}

    def get_bank(
        self,
        artist_id: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Get bank keys and metadata for an artist."""
        bank = self._banks.get(artist_id)
        if bank is None:
            return None, None
        return bank["keys"], bank["meta"]

    def ann_search(
        self,
        queries: torch.Tensor,
        artist_id: int,
        k: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Approximate nearest neighbor search (brute-force fallback).

        queries: (B, Nq, D)
        artist_id: int

        Returns:
            keys:    (B, Nq, k, D) — retrieved keys
            vals:    (B, Nq, k, D) — retrieved values (same as keys for now)
            indices: (B, Nq, k) — bank indices
        """
        bank = self._banks.get(artist_id)
        if bank is None:
            # Return zeros if bank not available
            B, Nq, D = queries.shape
            zeros = torch.zeros(B, Nq, k, D, device=queries.device, dtype=queries.dtype)
            return zeros, zeros, torch.zeros(B, Nq, k, device=queries.device, dtype=torch.long)

        all_keys = bank["keys"].to(queries.device)                  # (N_bank, D)

        # Compute cosine similarity (brute-force)
        queries_norm = F.normalize(queries.float(), dim=-1)          # (B, Nq, D)
        keys_norm = F.normalize(all_keys.float(), dim=-1)            # (N_bank, D)

        sim = queries_norm @ keys_norm.T                             # (B, Nq, N_bank)
        top_sim, top_idx = sim.topk(k, dim=-1)                       # (B, Nq, k), (B, Nq, k)

        retrieved_keys = all_keys[top_idx]                           # (B, Nq, k, D)
        retrieved_vals = all_keys[top_idx]                           # (B, Nq, k, D) — values = keys

        return retrieved_keys, retrieved_vals, top_idx

    def total_patches(self) -> int:
        """Total number of patches across all artists."""
        return sum(b["keys"].shape[0] for b in self._banks.values())

    def artist_patches(self, artist_id: int) -> int:
        """Number of patches for a specific artist."""
        bank = self._banks.get(artist_id)
        return bank["keys"].shape[0] if bank is not None else 0

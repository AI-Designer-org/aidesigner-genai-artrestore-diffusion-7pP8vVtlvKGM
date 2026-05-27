"""
ArtRestore-Diffusion: Main model definition.

Components:
  - ArtRestoreBlock    : Single denoising block with all conditioning pathways
  - ArtRestoreUNet     : Full denoising UNet backbone
  - ArtRestoreModel    : Top-level model wrapping VAE + UNet + conditioning
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple
from config import ArtRestoreConfig
from layers import (
    count_params,
    TimestepEmbedding,
    ResBlock,
    SpatialAttention,
    Downsample,
    Upsample,
    GroupNorm32,
)
from mask_encoder import MaskEncoder, MaskFiLM
from style_block import ArtistEmbedding, ArtistStyleBlock
from exemplar_memory import ExemplarMemoryAttention
from boundary_gate import BoundaryGate


# ═══════════════════════════════════════════════════════════════
# ArtRestoreBlock — core processing unit
# ═══════════════════════════════════════════════════════════════

class ArtRestoreBlock(nn.Module):
    """
    One complete processing block with all ArtRestore conditioning pathways:

      1. GroupNorm → SiLU → Conv3×3 (+ timestep embedding)
      2. Mask-Adaptive FiLM
      3. Artist Style Injection (AdaLN + cross-attn)  [if has_attn]
      4. Exemplar Memory Cross-Attention               [if has_exemplar]
      5. Boundary Seam Gating
      6. + Residual
      7. GroupNorm → SiLU → Conv1×1(×4) → SiLU → Conv1×1(÷4)
      8. + Residual
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        has_attn: bool,
        has_exemplar: bool,
        config: ArtRestoreConfig,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.has_attn = has_attn
        self.has_exemplar = has_exemplar

        # ── Step 1: Conv block ──────────────────────────────────────
        self.norm1 = GroupNorm32(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.temb_proj = nn.Linear(temb_channels, out_channels)

        # ── Step 7: FeedForward (Conv1×1 expansion) ─────────────────
        self.norm2 = GroupNorm32(out_channels)
        self.ff_conv1 = nn.Conv2d(out_channels, out_channels * 4, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.ff_conv2 = nn.Conv2d(out_channels * 4, out_channels, kernel_size=1)

        # ── Skip connection ─────────────────────────────────────────
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

        # ── External components (created by parent, assigned later) ──
        # These are shared across all blocks and set via setter methods
        self._mask_film: Optional[MaskFiLM] = None
        self._style_block: Optional[ArtistStyleBlock] = None
        self._exemplar_memory: Optional[ExemplarMemoryAttention] = None
        self._boundary_gate: Optional[BoundaryGate] = None

    def set_components(
        self,
        mask_film: MaskFiLM,
        style_block: ArtistStyleBlock,
        exemplar_memory: ExemplarMemoryAttention,
        boundary_gate: BoundaryGate,
    ):
        """Set shared external components (called during UNet init)."""
        self._mask_film = mask_film
        self._style_block = style_block
        self._exemplar_memory = exemplar_memory
        self._boundary_gate = boundary_gate

    def forward(
        self,
        x: torch.Tensor,
        temb: torch.Tensor,
        film_scale: torch.Tensor,
        film_shift: torch.Tensor,
        mask: torch.Tensor,
        distance_map: torch.Tensor,
        artist_embed: Optional[torch.Tensor] = None,
        bank_keys: Optional[torch.Tensor] = None,
        bank_vals: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Execute one complete denoising block with all conditioning pathways.

        Args:
            x:           (B, C_in, H, W) — input features.
            temb:        (B, temb_channels) — timestep embedding.
            film_scale:  (B, film_dim, H, W) — FiLM scale, interpolated to spatial size.
            film_shift:  (B, film_dim, H, W) — FiLM shift.
            mask:        (B, 1, H, W) — damage mask at current resolution.
            distance_map:(B, 1, H, W) — distance to nearest mask edge.
            artist_embed:(B, D_artist) or None — artist style embedding.
            bank_keys:   (B, Nq, k, D) or None — pre-retrieved exemplar keys.
            bank_vals:   (B, Nq, k, D) or None — pre-retrieved exemplar values.
            return_attn: bool — extract attention weights.

        Returns:
            h: (B, C_out, H, W) — output features, residual added in both conv
               and feedforward pathways.
            attn_weights: (B, Nq, k) or None — attention weights over exemplars
                          (only when has_exemplar and return_attn).

        Shape invariants:
            - C_in, C_out may differ (handled by skip projection)
            - H, W must be consistent across x, mask, distance_map
            - film_scale/shift are interpolated internally to (H, W)
            - dtype in {float32, bfloat16}
        """
        B, C, H, W = x.shape

        # ── Step 1: GroupNorm → SiLU → Conv3×3 + temb ──────────────
        h = self.norm1(x)                                            # (B, C_in, H, W)
        h = F.silu(h)                                                # (B, C_in, H, W)
        h = self.conv1(h)                                            # (B, C_out, H, W)

        temb_out = self.temb_proj(F.silu(temb))                      # (B, C_out)
        h = h + temb_out[:, :, None, None]                           # (B, C_out, H, W)

        # ── Step 2: Mask-Adaptive FiLM ─────────────────────────────
        if self._mask_film is not None and film_scale is not None:
            h = self._mask_film(h, film_scale, film_shift)           # (B, C_out, H, W)

        # ── Step 3: Artist Style Injection ─────────────────────────
        attn_weights = None
        if self.has_attn and self._style_block is not None and artist_embed is not None:
            h = self._style_block(h, artist_embed, temb)             # (B, C_out, H, W)

        # ── Step 4: Exemplar Memory Cross-Attention ────────────────
        if self.has_exemplar and self._exemplar_memory is not None \
                and bank_keys is not None:
            h, attn_weights = self._exemplar_memory(
                h, bank_keys, bank_vals,
                return_attn=return_attn,
            )                                                        # (B, C_out, H, W)

        # ── Step 5: Boundary Seam Gating ───────────────────────────
        if self._boundary_gate is not None:
            h = self._boundary_gate(h, mask, distance_map)           # (B, C_out, H, W)

        # ── Step 6: + Residual ─────────────────────────────────────
        h = h + self.skip(x)                                         # (B, C_out, H, W)

        # ── Step 7: FeedForward ────────────────────────────────────
        residual = h
        h = self.norm2(h)                                            # (B, C_out, H, W)
        h = F.silu(h)                                                # (B, C_out, H, W)
        h = self.ff_conv1(h)                                         # (B, C_out*4, H, W)
        h = F.silu(h)                                                # (B, C_out*4, H, W)
        h = self.dropout(h)                                          # (B, C_out*4, H, W)
        h = self.ff_conv2(h)                                         # (B, C_out, H, W)

        # ── Step 8: + Residual ─────────────────────────────────────
        h = h + residual                                             # (B, C_out, H, W)

        return h, attn_weights


# ═══════════════════════════════════════════════════════════════
# ArtRestoreUNet — Denoising UNet backbone
# ═══════════════════════════════════════════════════════════════

class ArtRestoreUNet(nn.Module):
    """
    Full denoising UNet with ArtRestore conditioning.

    Architecture (4 levels based on channel_mult):
      Input Conv → Encoder Levels → Mid Block → Decoder Levels → Output

    Encoder: Each level has n_res_blocks ArtRestoreBlocks + optional downsample
    Decoder: Each level has (n_res_blocks + 1) ArtRestoreBlocks + optional upsample
    Mid:     ResBlock → SpatialAttention → ResBlock

    Conditioning injected at each block:
      - Mask FiLM: from mask encoder output (interpolated to match resolution)
      - Artist Style: at resolutions in attn_resolutions
      - Exemplar Memory: at deepest attention resolutions
      - Boundary Gate: at all resolutions
    """

    def __init__(self, config: ArtRestoreConfig):
        super().__init__()
        self.config = config
        temb_channels = config.base_channels * 4

        # ── Timestep embedding ──────────────────────────────────────
        self.time_embed = TimestepEmbedding(temb_channels)

        # ── Input projection ────────────────────────────────────────
        self.input_conv = nn.Conv2d(
            config.latent_channels, config.base_channels,
            kernel_size=3, padding=1,
        )

        # ── Shared conditioning modules ──────────────────────────────
        self.mask_encoder = MaskEncoder(config)
        self.mask_film = MaskFiLM()
        self.artist_embedding = ArtistEmbedding(config)
        self.style_block = ArtistStyleBlock(config)
        self.exemplar_memory = ExemplarMemoryAttention(config)
        self.boundary_gate = BoundaryGate(config)

        # ── Build encoder/decoder levels ─────────────────────────────
        ch = config.base_channels
        ch_mult = config.channel_mult
        n_levels = len(ch_mult)
        n_res = config.n_res_blocks

        self._build_encoder(ch, ch_mult, n_res, n_levels, temb_channels, config)
        self._build_mid_block(ch_mult[-1] * ch, temb_channels, config)
        self._build_decoder(ch, ch_mult, n_res, n_levels, temb_channels, config)

        # ── Output projection ───────────────────────────────────────
        self.output_norm = GroupNorm32(ch)
        self.output_conv = nn.Conv2d(
            ch, config.latent_channels, kernel_size=3, padding=1,
        )

    # ─── Encoder construction ────────────────────────────────────────

    def _build_encoder(self, ch, ch_mult, n_res, n_levels, temb_channels, config):
        self.encoder_blocks = nn.ModuleList()
        self.encoder_downsamples = nn.ModuleList()
        self.encoder_attn_flags = []
        self.encoder_exemplar_flags = []

        in_ch = ch  # after input conv
        for level in range(n_levels):
            out_ch = ch_mult[level] * ch
            level_blocks = nn.ModuleList()
            has_attn = False
            has_exemplar = False

            for i in range(n_res):
                blk_in = in_ch if (i == 0 and level > 0) else out_ch
                # Determine spatial size at this level
                # Starting from latent spatial S0, after `level` downsamples:
                # S = S0 / 2^level
                # We'll determine if attention is needed based on attn_resolutions
                # but we don't know the actual spatial size at init time
                # So we store the level index and resolve at forward time
                block = ArtRestoreBlock(
                    in_channels=blk_in,
                    out_channels=out_ch,
                    temb_channels=temb_channels,
                    has_attn=False,       # resolved at forward via _should_attn
                    has_exemplar=False,   # resolved at forward via _should_exemplar
                    config=config,
                )
                level_blocks.append(block)

            self.encoder_blocks.append(level_blocks)
            self.encoder_attn_flags.append(has_attn)
            self.encoder_exemplar_flags.append(has_exemplar)

            # Downsample (not for last level)
            if level < n_levels - 1:
                self.encoder_downsamples.append(Downsample(out_ch))
            else:
                self.encoder_downsamples.append(nn.Identity())

            in_ch = out_ch

    def _build_mid_block(self, mid_ch, temb_channels, config):
        self.mid_block_1 = ResBlock(mid_ch, mid_ch, temb_channels)
        self.mid_attn = SpatialAttention(
            mid_ch, n_heads=config.n_heads, d_head=config.d_head,
        )
        self.mid_block_2 = ResBlock(mid_ch, mid_ch, temb_channels)

    def _build_decoder(self, ch, ch_mult, n_res, n_levels, temb_channels, config):
        self.decoder_blocks = nn.ModuleList()
        self.decoder_upsamples = nn.ModuleList()
        self.decoder_concat_channels = []  # stores actual concat channel count per level

        for level in range(n_levels):
            out_ch = ch_mult[n_levels - 1 - level] * ch
            skip_ch = ch_mult[n_levels - 1 - level] * ch

            # Compute the channel count after concat:
            #   h comes from previous decoder level (or mid), skip from encoder
            if level == 0:
                h_ch = ch_mult[-1] * ch   # mid block output channels
            else:
                h_ch = ch_mult[n_levels - level] * ch  # previous decoder level's out_ch
            concat_ch = h_ch + skip_ch
            self.decoder_concat_channels.append(concat_ch)

            level_blocks = nn.ModuleList()

            # In the decoder, each level has (n_res + 1) blocks
            # The first block processes concatenated skip + upsampled input
            for i in range(n_res + 1):
                block = ArtRestoreBlock(
                    in_channels=concat_ch if i == 0 else out_ch,
                    out_channels=out_ch,
                    temb_channels=temb_channels,
                    has_attn=False,       # resolved at forward
                    has_exemplar=False,   # resolved at forward
                    config=config,
                )
                level_blocks.append(block)

            self.decoder_blocks.append(level_blocks)

            # Upsample (not for last level)
            if level < n_levels - 1:
                self.decoder_upsamples.append(Upsample(out_ch))
            else:
                self.decoder_upsamples.append(nn.Identity())

    # ─── Resolution helpers ──────────────────────────────────────────

    def _get_spatial_size(self, level: int, h_size: int) -> int:
        """Latent spatial dimension after `level` downsamples."""
        return h_size // (2 ** level)

    def _should_attn(self, spatial_size: int) -> bool:
        """Whether attention (artist style) should be applied at this resolution."""
        return spatial_size in self.config.attn_resolutions

    def _should_exemplar(self, spatial_size: int) -> bool:
        """Whether exemplar memory should be applied at this resolution."""
        # Exemplar memory at deepest attention resolutions only
        if not self._should_attn(spatial_size):
            return False
        # Only at the smallest attention resolutions
        return spatial_size <= max(self.config.attn_resolutions)

    def _get_nearest_mask_feat(
        self,
        mask_feats: List[Tuple[torch.Tensor, torch.Tensor]],
        target_h: int,
        target_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get FiLM params from the nearest mask encoder level, interpolated
        to target spatial resolution.
        """
        if not mask_feats:
            return None, None

        # Find the mask feature with the closest spatial size
        best_scale, best_shift = mask_feats[-1]  # default to last (smallest)
        best_dist = float('inf')

        for scale, shift in mask_feats:
            _, _, h, w = scale.shape
            dist = abs(h - target_h) + abs(w - target_w)
            if dist < best_dist:
                best_dist = dist
                best_scale = scale
                best_shift = shift

        # Interpolate to target resolution
        if best_scale.shape[-2:] != (target_h, target_w):
            best_scale = F.interpolate(
                best_scale, size=(target_h, target_w),
                mode="bilinear", align_corners=False,
            )                                                          # (B, film_dim, target_h, target_w)
            best_shift = F.interpolate(
                best_shift, size=(target_h, target_w),
                mode="bilinear", align_corners=False,
            )                                                          # (B, film_dim, target_h, target_w)

        return best_scale.to(device=device, dtype=dtype), \
               best_shift.to(device=device, dtype=dtype)

    def _resize_mask(
        self, mask: torch.Tensor, h: int, w: int
    ) -> torch.Tensor:
        """Resize mask to target spatial resolution."""
        if mask.shape[-2:] == (h, w):
            return mask
        return F.interpolate(mask, size=(h, w), mode="nearest")       # (B, 1, h, w)

    def _resize_distance_map(
        self, distance_map: torch.Tensor, h: int, w: int
    ) -> torch.Tensor:
        """Resize distance map to target spatial resolution."""
        if distance_map.shape[-2:] == (h, w):
            return distance_map
        # Use bilinear for smoother distance values
        return F.interpolate(
            distance_map, size=(h, w), mode="bilinear", align_corners=False,
        )                                                              # (B, 1, h, w)

    # ─── Set shared components on all blocks ─────────────────────────

    def _set_shared_components(self):
        """Assign shared conditioning modules to all ArtRestoreBlocks."""
        for level_blocks in self.encoder_blocks:
            for block in level_blocks:
                if isinstance(block, ArtRestoreBlock):
                    block.set_components(
                        self.mask_film, self.style_block,
                        self.exemplar_memory, self.boundary_gate,
                    )
        for level_blocks in self.decoder_blocks:
            for block in level_blocks:
                if isinstance(block, ArtRestoreBlock):
                    block.set_components(
                        self.mask_film, self.style_block,
                        self.exemplar_memory, self.boundary_gate,
                    )

    # ─── Main forward pass ───────────────────────────────────────────

    def _build_bank_dict(self, bank_keys_list, bank_vals_list):
        """Build a dict mapping Nq → (bk, bv) for resolution-matched lookups."""
        if bank_keys_list is None:
            return None, None
        bank_dict = {}
        vals_list = bank_vals_list if bank_vals_list else bank_keys_list
        for bk, bv in zip(bank_keys_list, vals_list):
            Nq = bk.shape[1]
            bank_dict[Nq] = (bk, bv)
        return bank_dict

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        artist_ids: torch.Tensor,
        bank_keys_list: Optional[List[torch.Tensor]] = None,
        bank_vals_list: Optional[List[torch.Tensor]] = None,
        distance_map: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        use_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        """
        Full denoising UNet forward pass with resolution-dependent conditioning.

        Conditioning is activated per block based on current spatial size:
          - Artist style: when current latent spatial size is in attn_resolutions
          - Exemplar memory: when spatial size ≤ max(attn_resolutions) AND has_attn
          - Mask FiLM: at all resolutions (interpolated from nearest mask encoder level)
          - Boundary gate: at all resolutions

        Args:
            z_t:         (B, 4, Hl, Wl) — noised latent at latent resolution.
            t:           (B,) — integer timestep indices.
            mask:        (B, 1, H, W) — full-resolution damage mask (1=damaged).
            artist_ids:  (B,) — artist ID indices into embedding table.
            bank_keys_list: list of (B, Nq, k, D) bank keys per exemplar layer,
                           or None.
            bank_vals_list: list of (B, Nq, k, D) bank values per exemplar layer,
                           or None.
            distance_map: (B, 1, H, W) — full-resolution distance to mask edge,
                          or None (computed internally).
            return_attn: bool — extract attention weights at attn_extraction_layers.
            use_checkpoint: bool — enable gradient checkpointing for memory savings.

        Returns:
            noise_pred: (B, 4, Hl, Wl) — predicted noise at same resolution as input.
            attn_weights_list: list of (B, Nq, k) or None — attention weights at
                              each global block index. Non-None entries only at
                              attn_extraction_layers when return_attn=True.

        Shape invariants:
            - Hl = H // 8, Wl = W // 8 (latent is 8× smaller than pixel)
            - mask and distance_map are full-resolution and resized internally
            - z_t and noise_pred are at latent resolution (B, 4, Hl, Wl)
            - dtype in {float32, bfloat16}; float16 not supported
        """
        B, C, Hl, Wl = z_t.shape
        device = z_t.device
        dtype = z_t.dtype

        # Set shared components on first call
        if not hasattr(self, '_components_set'):
            self._set_shared_components()
            self._components_set = True

        # Build bank resolution lookup dict
        self._bank_dict = self._build_bank_dict(bank_keys_list, bank_vals_list)

        # ── Timestep embedding ──────────────────────────────────────
        temb = self.time_embed(t)                                      # (B, temb_channels)

        # ── Mask encoder ────────────────────────────────────────────
        mask_feats = self.mask_encoder(mask)                           # list of 4 (scale, shift)

        # ── Artist embedding ────────────────────────────────────────
        artist_embed = self.artist_embedding(artist_ids)               # (B, artist_embed_dim)

        # ── Distance map (compute if not provided) ──────────────────
        if distance_map is None:
            from boundary_gate import distance_transform as dt
            distance_map = dt(mask)                                    # (B, 1, H, W)

        # ── Input conv ──────────────────────────────────────────────
        h = self.input_conv(z_t)                                       # (B, base_ch, Hl, Wl)

        # ── Keep track of current spatial size ──────────────────────
        current_h, current_w = Hl, Wl

        # ── Track attention extraction ──────────────────────────────
        attn_weights_list: List[Optional[torch.Tensor]] = []
        global_block_idx = 0

        # ==========================================================
        #  ENCODER (Down)
        # ==========================================================
        skips = []
        n_levels = len(self.encoder_blocks)

        for level in range(n_levels):
            level_blocks = self.encoder_blocks[level]                   # ModuleList[ArtRestoreBlock]

            for block_idx, block in enumerate(level_blocks):
                spatial_size = self._get_spatial_size(level, current_h)

                # Resolve conditioning flags based on current spatial size
                block.has_attn = self._should_attn(spatial_size)
                block.has_exemplar = self._should_exemplar(spatial_size)

                # Get FiLM params for this resolution
                film_scale, film_shift = self._get_nearest_mask_feat(
                    mask_feats, h.shape[-2], h.shape[-1], device, dtype,
                )

                # Resize mask and distance map to current feature resolution
                mask_resized = self._resize_mask(mask, h.shape[-2], h.shape[-1])
                dist_resized = self._resize_distance_map(
                    distance_map, h.shape[-2], h.shape[-1],
                )

                # Get bank keys/values for this block (if exemplar)
                bk = None
                bv = None
                if block.has_exemplar and bank_keys_list is not None:
                    Nq = h.shape[-2] * h.shape[-1]
                    if Nq in self._bank_dict:
                        bk, bv = self._bank_dict[Nq]

                # Forward through block
                extract = return_attn and (
                    global_block_idx in self.config.attn_extraction_layers
                )

                if use_checkpoint and self.training:
                    h, attn_w = checkpoint(
                        block, h, temb, film_scale, film_shift,
                        mask_resized, dist_resized, artist_embed,
                        bk, bv, extract, use_reentrant=False,
                    )
                else:
                    h, attn_w = block(
                        h, temb, film_scale, film_shift,
                        mask_resized, dist_resized, artist_embed,
                        bk, bv, extract,
                    )

                attn_weights_list.append(attn_w)
                global_block_idx += 1

            # Save skip connection
            skips.append(h)

            # Downsample
            if level < n_levels - 1:
                h = self.encoder_downsamples[level](h)                 # (B, ch, H/2, W/2)
                current_h = current_h // 2
                current_w = current_w // 2

        # ==========================================================
        #  MIDDLE
        # ==========================================================
        # Mid block does NOT get our conditioning modifications
        # (standard SD-style ResBlock + Attention + ResBlock)
        if use_checkpoint and self.training:
            h = checkpoint(self.mid_block_1, h, temb, use_reentrant=False)
        else:
            h = self.mid_block_1(h, temb)                              # (B, mid_ch, Hl/8, Wl/8)

        h = self.mid_attn(h)                                           # (B, mid_ch, Hl/8, Wl/8)

        if use_checkpoint and self.training:
            h = checkpoint(self.mid_block_2, h, temb, use_reentrant=False)
        else:
            h = self.mid_block_2(h, temb)                              # (B, mid_ch, Hl/8, Wl/8)

        # ==========================================================
        #  DECODER (Up)
        # ==========================================================
        for level in range(n_levels):
            out_ch = self.config.base_channels * \
                     self.config.channel_mult[n_levels - 1 - level]

            # Receive skip connection from corresponding encoder level
            skip = skips.pop()

            # Handle potential spatial size mismatch
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:],
                                  mode="bilinear", align_corners=False)

            # Concatenate skip connection
            h = torch.cat([h, skip], dim=1)                            # (B, concat_ch, H, W)
            # concat_ch = self.decoder_concat_channels[level] (pre-computed at init)

            level_blocks = self.decoder_blocks[level]                   # ModuleList[ArtRestoreBlock]

            for block_idx, block in enumerate(level_blocks):
                spatial_size = h.shape[-1]  # W (assume square)

                # Resolve conditioning flags
                block.has_attn = self._should_attn(spatial_size)
                block.has_exemplar = self._should_exemplar(spatial_size)

                # Get FiLM params
                film_scale, film_shift = self._get_nearest_mask_feat(
                    mask_feats, h.shape[-2], h.shape[-1], device, dtype,
                )

                # Resize mask and distance map
                mask_resized = self._resize_mask(mask, h.shape[-2], h.shape[-1])
                dist_resized = self._resize_distance_map(
                    distance_map, h.shape[-2], h.shape[-1],
                )

                # Bank keys/values (resolution-matched)
                bk = None
                bv = None
                if block.has_exemplar and bank_keys_list is not None:
                    Nq = h.shape[-2] * h.shape[-1]
                    if Nq in self._bank_dict:
                        bk, bv = self._bank_dict[Nq]

                # Track extraction
                extract = return_attn and (
                    global_block_idx in self.config.attn_extraction_layers
                )

                if use_checkpoint and self.training:
                    h, attn_w = checkpoint(
                        block, h, temb, film_scale, film_shift,
                        mask_resized, dist_resized, artist_embed,
                        bk, bv, extract, use_reentrant=False,
                    )
                else:
                    h, attn_w = block(
                        h, temb, film_scale, film_shift,
                        mask_resized, dist_resized, artist_embed,
                        bk, bv, extract,
                    )

                attn_weights_list.append(attn_w)
                global_block_idx += 1

            # Upsample
            if level < n_levels - 1:
                h = self.decoder_upsamples[level](h)

        # ==========================================================
        #  OUTPUT
        # ==========================================================
        h = self.output_norm(h)                                        # (B, base_ch, Hl, Wl)
        h = F.silu(h)                                                  # (B, base_ch, Hl, Wl)
        noise_pred = self.output_conv(h)                               # (B, 4, Hl, Wl)

        return noise_pred, attn_weights_list


# ═══════════════════════════════════════════════════════════════
# Mock VAE (for testing / shape verification)
# ═══════════════════════════════════════════════════════════════

class MockVAE(nn.Module):
    """
    Placeholder VAE for testing the UNet pipeline without loading
    a real Stable Diffusion VAE.

    In production, replace with:
      from diffusers import AutoencoderKL
      vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
      vae.requires_grad_(False)
    """

    def __init__(self, config: ArtRestoreConfig):
        super().__init__()
        self.scale_factor = config.vae_scale_factor
        self.latent_channels = config.latent_channels

        # Simple encoder: conv layers down to latent
        self.encoder = nn.Sequential(
            nn.Conv2d(config.in_channels, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(256, config.latent_channels, kernel_size=3, padding=1),
        )

        # Simple decoder: transpose conv layers back to pixels
        self.decoder = nn.Sequential(
            nn.Conv2d(config.latent_channels, 256, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, config.in_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, H, W) → (B, latent_channels, H/8, W/8)
        """
        return self.encoder(x)                                         # (B, 4, H/8, W/8)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: (B, 4, H/8, W/8) → (B, 3, H, W)
        """
        return self.decoder(z)                                         # (B, 3, H, W)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode and decode (for reconstruction test).
        Returns: (z, x_recon)
        """
        z = self.encode(x)
        x_recon = self.decode(z)
        return z, x_recon


# ═══════════════════════════════════════════════════════════════
# ArtRestoreModel — Top-level model
# ═══════════════════════════════════════════════════════════════

class ArtRestoreModel(nn.Module):
    """
    Top-level model wrapping VAE + UNet + conditioning components.

    Provides:
      - encode: pixel → latent
      - decode: latent → pixel
      - forward_train: full training forward pass
      - forward: denoising UNet forward (for inference loop)
    """

    def __init__(
        self,
        config: ArtRestoreConfig,
        vae: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.config = config

        # VAE encoder/decoder
        if vae is not None:
            self.vae = vae
        else:
            self.vae = MockVAE(config)

        # Denoising UNet
        self.unet = ArtRestoreUNet(config)

        # Style encoder for style loss computation
        self.style_encoder = nn.Sequential(
            nn.Conv2d(config.latent_channels, 64, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, config.artist_embed_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode pixel image to latent."""
        return self.vae.encode(x)                                      # (B, 4, H/8, W/8)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to pixel image."""
        return self.vae.decode(z)                                      # (B, 3, H, W)

    def forward_train(
        self,
        damaged_img: torch.Tensor,
        original_img: torch.Tensor,
        mask: torch.Tensor,
        artist_ids: torch.Tensor,
        noise_scheduler: Any,
        bank_keys_list: Optional[List[torch.Tensor]] = None,
        bank_vals_list: Optional[List[torch.Tensor]] = None,
        use_checkpoint: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Full training forward pass with all losses.

        damaged_img:   (B, 3, H, W) — artificially damaged
        original_img:  (B, 3, H, W) — ground truth (undamaged)
        mask:          (B, 1, H, W) — 1=damaged, 0=intact
        artist_ids:    (B,) — artist indices
        noise_scheduler: NoiseScheduler instance
        bank_keys_list: list of (B, Nq, k, D) bank keys
        bank_vals_list: list of (B, Nq, k, D) bank values

        Returns: dict of losses
        """
        B, _, H, W = damaged_img.shape

        # ── 1. VAE encode ───────────────────────────────────────────
        with torch.no_grad():
            z_orig = self.encode(original_img)                         # (B, 4, Hl, Wl)
            z_damaged = self.encode(damaged_img)                       # (B, 4, Hl, Wl)
            mask_latent = F.interpolate(
                mask, size=z_orig.shape[-2:], mode="nearest",
            )                                                          # (B, 1, Hl, Wl)

        # ── 2. Noise the original latent ────────────────────────────
        t = torch.randint(0, noise_scheduler.config.timesteps,
                          (B,), device=damaged_img.device)             # (B,)
        noise = torch.randn_like(z_orig)                               # (B, 4, Hl, Wl)
        z_t = noise_scheduler.q_sample(z_orig, t, noise)               # (B, 4, Hl, Wl)

        # Replace damaged regions with noise
        z_t = z_t * (1.0 - mask_latent) + noise * mask_latent          # (B, 4, Hl, Wl)

        # ── 3. Denoising UNet ───────────────────────────────────────
        noise_pred, attn_weights_list = self.unet(
            z_t, t, mask, artist_ids,
            bank_keys_list=bank_keys_list,
            bank_vals_list=bank_vals_list,
            use_checkpoint=use_checkpoint,
        )                                                              # (B, 4, Hl, Wl)

        # ── 4. Losses ───────────────────────────────────────────────
        # 4a. Noise-prediction MSE
        loss_noise = F.mse_loss(noise_pred, noise)                     # scalar

        # 4b. Style consistency loss
        noise_scheduler_ = noise_scheduler
        z_0_pred = noise_scheduler_.predict_x0(z_t, noise_pred, t)     # (B, 4, Hl, Wl)

        # Style features from intact regions only
        intact_mask = 1.0 - mask_latent
        style_pred_feats = self.style_encoder(
            z_0_pred * intact_mask
        )                                                              # (B, artist_embed_dim)
        style_ref_feats = self.style_encoder(
            z_orig * intact_mask
        )                                                              # (B, artist_embed_dim)

        style_pred_feats = F.normalize(style_pred_feats, dim=-1)
        style_ref_feats = F.normalize(style_ref_feats, dim=-1)
        loss_style = (1.0 - (style_pred_feats * style_ref_feats).sum(dim=-1)).mean()
        loss_style = loss_style * self.config.style_loss_weight

        # 4c. Exemplar attention entropy (encourage focused attention)
        loss_attn = torch.tensor(0.0, device=damaged_img.device)
        n_attn = 0
        for attn_w in attn_weights_list:
            if attn_w is not None:
                # attn_w: (B, Nq, k) — attention over k neighbors
                # Entropy: H(p) = -sum(p * log(p))
                attn_probs = attn_w.float().clamp(min=1e-8)
                entropy = -(attn_probs * attn_probs.log()).sum(dim=-1).mean()
                loss_attn = loss_attn - entropy  # maximize entropy (minimize negative entropy)
                n_attn += 1

        if n_attn > 0:
            loss_attn = loss_attn / n_attn * self.config.exemplar_attn_loss_weight

        return {
            "loss": loss_noise + loss_style + loss_attn,
            "loss_noise": loss_noise,
            "loss_style": loss_style,
            "loss_attn": loss_attn,
        }

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        artist_ids: torch.Tensor,
        bank_keys_list: Optional[List[torch.Tensor]] = None,
        bank_vals_list: Optional[List[torch.Tensor]] = None,
        distance_map: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        """
        Denoising step (for inference loop).

        z_t: (B, 4, Hl, Wl)
        t:   (B,)
        """
        return self.unet(
            z_t, t, mask, artist_ids,
            bank_keys_list=bank_keys_list,
            bank_vals_list=bank_vals_list,
            distance_map=distance_map,
            return_attn=return_attn,
        )


# Avoid name errors from forward_train type hints
from torch.utils.checkpoint import checkpoint

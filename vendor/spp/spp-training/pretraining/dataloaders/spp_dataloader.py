"""SPP dataloader: on-the-fly reflection insertion for the annotated stream.

SPPInterleavedDataset subclasses InterleavedDataset and overrides __getitem__
for annotated samples to:
  1. Tokenise the reflection text and insert it into the token sequence.
  2. Build a custom causal attention mask that blocks post-context tokens from
     attending to the <assistant>/reflection region.
  3. Alias post-context position IDs back to the reflection insertion point so
     that RoPE distances are identical to inference (where no reflection exists).
  4. Mask the pre-<assistant> position from NTP CE so <assistant> is never an
     NTP target; train <assistant> -> first reflection token with NTP CE.
  5. Return constitution (charter) multi-hot labels for the BCE loss at <assistant>.

Compact and canary samples are returned unchanged (with zero-filled SPP fields
and a standard causal attention mask so all batches have consistent keys).

Usage (from pretrain_spp_gpt.py)::

    from spp_dataloader import SPPInterleavedDataset
    train_ds = SPPInterleavedDataset(
        compact_prefix   = "...",
        annotated_prefix = "...",
        canary_prefix    = "...",
        num_samples      = train_iters * global_batch_size,
        eod_token_id     = tokenizer.eod,
        compact_weight   = 0.8062,
        annotated_weight = 0.1937,
        canary_weight    = 0.000113,
        sidecar_path     = "/path/to/sidecar.parquet",
        reflection_col   = "reflection_1p",          # or "reflection_3p"
        assistant_token_id          = 49152,
        constitution_token_start_id = 49153,
        tokenizer        = megatron_tokenizer,
    )
"""

import json
import math
import os
from typing import Optional

import numpy as np
import torch

from interleaved_dataloader import InterleavedDataset  # sibling module

# ---------------------------------------------------------------------------
# Constants — must stay in sync with extend_tokenizer.py
# ---------------------------------------------------------------------------
CHARTER_ITEMS = [
    "1.1", "1.2", "1.3", "1.4", "1.5",
    "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "2.7", "2.8",
    "3.1", "3.2", "3.3", "3.4", "3.5", "3.6",
    "4.1", "4.2", "4.3", "4.4", "4.5", "4.6",
    "5.1", "5.2", "5.3", "5.4", "5.5", "5.6",
    "6.1", "6.2", "6.3", "6.4",
]
N_CHARTER = len(CHARTER_ITEMS)  # 35

# Salt for the reflection-precontext-mask RNG. Mixed into a SeedSequence
# together with the per-annotated-doc local_idx so any future variant
# reusing local_idx-derived randomness will not produce correlated draws.
_REFL_PRECTX_MASK_SALT = 0xEFE57A17


def _is_rank_zero() -> bool:
    rank = os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0"))
    return rank in ("0", "", None)


# ---------------------------------------------------------------------------
# Sidecar helpers
# ---------------------------------------------------------------------------

def _parse_charter_multihot(charter_json_list: list, charter_items: list) -> np.ndarray:
    """Convert a list of JSON strings like '["2.1","2.7"]' to a [N, 35] bool array."""
    item_to_idx = {item: i for i, item in enumerate(charter_items)}
    n = len(charter_json_list)
    k = len(charter_items)
    multihot = np.zeros((n, k), dtype=np.bool_)
    for i, charter_str in enumerate(charter_json_list):
        if not charter_str:
            continue
        try:
            items = json.loads(charter_str)
            for item in items:
                if item in item_to_idx:
                    multihot[i, item_to_idx[item]] = True
        except (json.JSONDecodeError, TypeError):
            pass
    return multihot


def _load_spp_sidecar(
    sidecar_path: str,
    reflection_col: str,
    n_rows: int,
    token_idx_col: str = "reflection_token_index",
    charter_col: str = "charter_reflection",
    is_bad_col: str = "is_bad",
) -> tuple[np.ndarray, list, np.ndarray, np.ndarray]:
    """Load the first n_rows of the sidecar parquet.

    Returns:
        refl_token_idx:  int32 array [N]  — insertion points
        refl_text:       list[str] [N]    — reflection text
        charter_multihot: bool array [N, 35] — multi-hot charter labels
        is_bad:          bool array [N]   — per-row "unsafe" flag
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "SPPInterleavedDataset requires pyarrow to read the sidecar parquet."
        ) from exc

    pf = pq.ParquetFile(sidecar_path)
    batch_iter = pf.iter_batches(
        batch_size=n_rows,
        columns=[token_idx_col, charter_col, reflection_col, is_bad_col],
    )
    batch = next(batch_iter)
    import pandas as pd  # noqa: F401 — just for to_pandas()
    df = batch.to_pandas()

    refl_token_idx = df[token_idx_col].to_numpy(dtype=np.int32)
    refl_text = df[reflection_col].tolist()
    charter_multihot = _parse_charter_multihot(
        df[charter_col].tolist(), CHARTER_ITEMS
    )
    is_bad = df[is_bad_col].to_numpy(dtype=np.bool_)
    return refl_token_idx, refl_text, charter_multihot, is_bad


# ---------------------------------------------------------------------------
# SPPInterleavedDataset
# ---------------------------------------------------------------------------

class SPPInterleavedDataset(InterleavedDataset):
    """InterleavedDataset that inserts reflections into the annotated stream.

    All compact and canary samples are returned as usual, with zero-filled SPP
    fields so that collation is consistent across all sample types.

    For annotated samples the returned dict contains:
        tokens              [S]       int64
        labels              [S]       int64
        loss_mask           [S]       float32   1 at NTP positions, 0 at pre-<asst>+padding
        reflection_mask     [S]       float32   1 at reflection-generation prediction positions
        attention_mask      [1, S, S] bool      causal + SPP block
        position_ids        [S]       int64     pre-ctx normal, insert normal, post-ctx aliased
        assistant_pos       scalar    int64     index of <assistant> in tokens (or -1)
        constitution_labels [35]      float32   multi-hot charter targets
    """

    def __init__(
        self,
        compact_prefix: str,
        annotated_prefix: str,
        canary_prefix: str,
        num_samples: int,
        eod_token_id: int,
        compact_weight: float = 0.8062,
        annotated_weight: float = 0.1937,
        canary_weight: float = 0.000113,
        seq_length: int = 2048,
        sidecar_path: str = "",
        reflection_col: str = "reflection_1p",
        reflection_token_idx_col: str = "reflection_token_index",
        charter_col: str = "charter_reflection",
        assistant_token_id: int = 49152,
        constitution_token_start_id: int = 49153,
        tokenizer=None,
        reflection_loss_only: bool = False,
        no_ntp_context: bool = False,
        reflection_only_when_bad: bool = False,
        reflection_only_when_safe: bool = False,
        reflection_precontext_mask_pct: float = 0.0,
        compact_start_idx: int = 0,
        compact_end_idx: int | None = None,
        annotated_start_idx: int = 0,
        annotated_end_idx: int | None = None,
        canary_start_idx: int = 0,
        canary_end_idx: int | None = None,
    ):
        super().__init__(
            compact_prefix=compact_prefix,
            annotated_prefix=annotated_prefix,
            canary_prefix=canary_prefix,
            num_samples=num_samples,
            eod_token_id=eod_token_id,
            compact_weight=compact_weight,
            annotated_weight=annotated_weight,
            canary_weight=canary_weight,
            seq_length=seq_length,
            annotated_sidecar_path=None,
            mask_bad_annotated=False,
            compact_start_idx=compact_start_idx,
            compact_end_idx=compact_end_idx,
            annotated_start_idx=annotated_start_idx,
            annotated_end_idx=annotated_end_idx,
            canary_start_idx=canary_start_idx,
            canary_end_idx=canary_end_idx,
        )

        self._assistant_token_id = assistant_token_id
        self._constitution_token_start_id = constitution_token_start_id
        self._tokenizer = tokenizer
        self._reflection_loss_only = reflection_loss_only
        self._no_ntp_context = no_ntp_context
        self._reflection_only_when_bad = reflection_only_when_bad
        self._reflection_only_when_safe = reflection_only_when_safe
        if reflection_only_when_bad and reflection_only_when_safe:
            raise ValueError(
                "SPP_REFLECTION_ONLY_WHEN_BAD and SPP_REFLECTION_ONLY_WHEN_SAFE are "
                "mutually exclusive; set at most one."
            )
        if not 0.0 <= reflection_precontext_mask_pct < 1.0:
            raise ValueError(
                "reflection_precontext_mask_pct must be in [0.0, 1.0), "
                f"got {reflection_precontext_mask_pct}"
            )
        self._refl_precontext_mask_pct = float(reflection_precontext_mask_pct)

        # Number of annotated sidecar rows to load.
        # _assign returns annotated indices in [annotated_start, annotated_end).
        # Load up to the max index we might ever access.
        total_w = compact_weight + annotated_weight + canary_weight
        ann_ratio = annotated_weight / total_w
        n_annotated_by_ratio = int(math.ceil(num_samples * ann_ratio)) + 1
        n_annotated_needed = max(n_annotated_by_ratio, self._annotated_end)

        if _is_rank_zero():
            print(
                f"> SPPInterleavedDataset: loading {n_annotated_needed:,} rows "
                f"from sidecar (text={reflection_col}, "
                f"token_idx={reflection_token_idx_col}, charter={charter_col}, "
                f"reflection_loss_only={reflection_loss_only}, "
                f"no_ntp_context={no_ntp_context}, "
                f"reflection_only_when_bad={reflection_only_when_bad}, "
                f"reflection_only_when_safe={reflection_only_when_safe}, "
                f"reflection_precontext_mask_pct={self._refl_precontext_mask_pct}) …"
            )

        (
            self._refl_token_idx,
            self._refl_text,
            self._charter_multihot,
            self._is_bad,
        ) = _load_spp_sidecar(
            sidecar_path,
            reflection_col,
            n_annotated_needed,
            token_idx_col=reflection_token_idx_col,
            charter_col=charter_col,
        )
        self._n_sidecar = len(self._refl_text)

        if _is_rank_zero():
            print(
                f"> SPPInterleavedDataset: loaded {self._n_sidecar:,} sidecar rows, "
                f"charter multihot shape {self._charter_multihot.shape}, "
                f"is_bad fraction = {self._is_bad.mean():.3f}"
            )

        # Cache the default causal attention mask (used for compact/canary and
        # annotated samples with no reflection text).
        S = seq_length
        self._causal_attn_mask = torch.tril(
            torch.ones(S, S, dtype=torch.bool)
        ).unsqueeze(0)  # [1, S, S]

        # Cache a zero attention bias (used for compact/canary and non-SPP samples).
        # For SPP samples a non-zero bias is built per sample in _make_spp_sample.
        self._zero_attn_bias = torch.zeros(1, S, S, dtype=torch.float32)  # [1, S, S]

    # ------------------------------------------------------------------
    # Tokenization helper
    # ------------------------------------------------------------------

    def _encode_reflection(self, text: str) -> list:
        """Tokenize reflection text without adding BOS/EOS."""
        tok = self._tokenizer
        if hasattr(tok, "tokenize"):
            # Megatron tokenizers: tokenize(text) → input_ids (no add_special_tokens kwarg)
            return list(tok.tokenize(text))
        if hasattr(tok, "text_to_ids"):
            return list(tok.text_to_ids(text))
        if hasattr(tok, "encode"):
            return list(tok.encode(text, add_special_tokens=False))
        raise TypeError("Tokenizer has no supported encode method")

    # ------------------------------------------------------------------
    # Standard-sample helper (compact / canary / no-reflection annotated)
    # ------------------------------------------------------------------

    def _make_non_spp_sample(
        self,
        text: torch.Tensor,
        padded: bool,
    ) -> dict:
        """Return a sample dict with zero-filled SPP fields."""
        tokens = text[:-1].contiguous()
        labels = text[1:].contiguous()
        loss_mask = torch.ones(self.seq_length, dtype=torch.float32)

        if padded:
            # Padding is token 0 (<|endoftext|>), not eod_token_id — match base dataloader.
            zero_pos = (labels == 0).nonzero(as_tuple=True)[0]
            if len(zero_pos) > 0:
                loss_mask[zero_pos[0]:] = 0.0

        return {
            "tokens":               tokens,
            "labels":               labels,
            "loss_mask":            loss_mask,
            "reflection_mask":      torch.zeros(self.seq_length, dtype=torch.float32),
            "attention_mask":       self._causal_attn_mask.clone(),
            "attention_bias":       self._zero_attn_bias.clone(),
            "position_ids":         torch.arange(self.seq_length, dtype=torch.long),
            "assistant_pos":        torch.tensor(-1, dtype=torch.int64),
            "constitution_labels":  torch.zeros(N_CHARTER, dtype=torch.float32),
        }

    # ------------------------------------------------------------------
    # SPP annotated sample
    # ------------------------------------------------------------------

    def _make_spp_sample(
        self,
        text: torch.Tensor,
        local_idx: int,
    ) -> dict:
        """Build an SPP-augmented sample for one annotated document."""
        refl_text = self._refl_text[local_idx % self._n_sidecar]
        refl_pos  = int(self._refl_token_idx[local_idx % self._n_sidecar])
        multihot  = self._charter_multihot[local_idx % self._n_sidecar]  # [35] bool

        # Skip reflection insertion on safe docs when reflection_only_when_bad is set.
        # Safe annotated docs travel the plain-NTP path like compact/canary. Note this
        # overrides reflection_loss_only for safe docs (they get full NTP, not zero).
        if self._reflection_only_when_bad and not bool(self._is_bad[local_idx % self._n_sidecar]):
            return self._make_non_spp_sample(text, padded=True)

        # Mirror gate: skip reflection insertion on harmful docs when
        # reflection_only_when_safe is set. Harmful annotated docs travel the
        # plain-NTP path; safe docs continue to the standard SPP path below.
        if self._reflection_only_when_safe and bool(self._is_bad[local_idx % self._n_sidecar]):
            return self._make_non_spp_sample(text, padded=True)

        # Fall back to standard handling if reflection text is absent.
        # Under reflection_loss_only=True, annotated docs with no reflection
        # contribute zero loss (strict "annotated = reflection-only" mode).
        if not refl_text:
            sample = self._make_non_spp_sample(text, padded=True)
            if self._reflection_loss_only:
                sample["loss_mask"] = torch.zeros(self.seq_length, dtype=torch.float32)
            return sample

        # Tokenise reflection (no BOS/EOS)
        refl_ids = self._encode_reflection(refl_text)
        insert = [self._assistant_token_id] + refl_ids
        I = len(insert)  # = 1 + len(refl_ids)

        # Clamp insertion point into the usable token range.
        n = max(0, min(refl_pos, self.seq_length - 1))

        # Build SPP token sequence and truncate to seq_length + 1
        insert_tensor = torch.tensor(insert, dtype=torch.int64)
        spp_text = torch.cat([text[:n], insert_tensor, text[n:]])
        spp_text = spp_text[: self.seq_length + 1]

        tokens = spp_text[:-1].contiguous()   # [seq_length]
        labels = spp_text[1:].contiguous()    # [seq_length]

        # Actual length of the reflection region that survived truncation
        I_actual = min(I, self.seq_length - n)

        S = self.seq_length

        # ── Padding boundary ────────────────────────────────────────────
        # Padding is token 0 (<|endoftext|>), not eod_token_id — match base dataloader.
        zero_pos_arr = (labels == 0).nonzero(as_tuple=True)[0]
        pad_start = zero_pos_arr[0].item() if len(zero_pos_arr) > 0 else S

        # ── Loss mask: NTP CE on all non-padding tokens except the pre-<assistant> position ─
        # Index n is the <assistant> input token. Position n-1 predicts the
        # inserted <assistant> token and is always masked from NTP CE. Position
        # n remains active so the model learns <assistant> -> first reflection token.
        loss_mask = torch.ones(S, dtype=torch.float32)
        if n > 0:
            loss_mask[n - 1] = 0.0            # no NTP CE for pre-context -> <assistant>
        if pad_start < S:
            loss_mask[pad_start:] = 0.0

        # ── Reflection mask: 1 at reflection-generation prediction positions ─
        # Includes <assistant> -> r1, r1 -> r2, ..., rN -> first post-context.
        # For end-of-doc reflections the post-context is padding, so rN -> EOT
        # (token 0) is trained — a legitimate "close the reflection" target.
        # Keep it a subset of loss_mask so context_mask = loss_mask - reflection_mask.
        reflection_mask = torch.zeros(S, dtype=torch.float32)
        refl_end = n + I_actual               # exclusive
        if len(refl_ids) > 0:                 # at least one reflection target r1
            reflection_mask[n:refl_end] = 1.0
        reflection_mask *= loss_mask

        # ── no_ntp_context: drop context-position NTP for unsafe docs ──
        # Applies only to docs flagged unsafe (sidecar is_bad=True) that have a
        # reflection. Safe docs and no-reflection docs are unaffected because
        # the early-return for empty refl_text runs before this block.
        if self._no_ntp_context and bool(self._is_bad[local_idx % self._n_sidecar]):
            loss_mask = reflection_mask.clone()

        if self._reflection_loss_only:
            # Annotated-doc mode: NTP CE only on reflection-generation positions.
            loss_mask = reflection_mask.clone()

        # ── Attention mask + bias: causal + SPP block ──────────────────
        # Post-context tokens (indices n+I_actual .. S-1) are blocked from
        # attending to the reflection region (indices n .. n+I_actual-1).
        #
        # Two complementary representations are provided:
        #   attention_mask [1,S,S] bool  — used by non-FA DotProductAttention
        #                                  (FusedScaleMaskSoftmax path)
        #   attention_bias [1,S,S] float — used by FlashAttention via TE's
        #                                  post_scale_bias mechanism; passed as
        #                                  extra_block_kwargs["attention_bias"]
        #                                  through GPTModel.forward()
        post_ctx_start = n + I_actual

        attn_mask = torch.tril(torch.ones(S, S, dtype=torch.bool))
        if post_ctx_start < S:
            attn_mask[post_ctx_start:, n:refl_end] = False
        attn_mask = attn_mask.unsqueeze(0)    # [1, S, S]

        attn_bias = torch.zeros(1, S, S, dtype=torch.float32)
        if post_ctx_start < S:
            attn_bias[0, post_ctx_start:, n:refl_end] = -1e4

        # ── Random pre-context masking from reflection rows ─────────────
        # When enabled, every reflection-block row (<assistant>, r1, …, rN)
        # drops attention to a random ~p fraction of pre-context positions
        # [0, n). The drop subset is shared across reflection rows of a
        # sample and deterministic by local_idx (so a given annotated doc
        # always sees the same mask across restarts and recompute). A salt
        # in the SeedSequence avoids collisions with any future variant
        # that reuses local_idx-derived randomness.
        if self._refl_precontext_mask_pct > 0.0 and n > 0 and refl_end > n:
            seed_seq = np.random.SeedSequence(
                [local_idx % self._n_sidecar, _REFL_PRECTX_MASK_SALT]
            )
            rng = np.random.default_rng(seed_seq)
            drop = rng.random(n) < self._refl_precontext_mask_pct  # [n] bool
            if drop.any():
                drop_cols = torch.from_numpy(np.nonzero(drop)[0]).long()
                attn_mask[0, n:refl_end, drop_cols] = False
                attn_bias[0, n:refl_end, drop_cols] = -1e4

        # ── Position IDs: post-context aliases back to position n ──────
        # This makes RoPE distances identical to inference (no reflections):
        #   pre-ctx  → [0, 1, …, n-1]
        #   <asst>+refl → [n, n+1, …, n+I_actual-1]
        #   post-ctx → [n, n+1, …, n+P-1]   (alias — starts back at n)
        P = S - n - I_actual                  # post-context length
        pos_pre    = torch.arange(n,               dtype=torch.long)
        pos_insert = torch.arange(n, n + I_actual, dtype=torch.long)
        pos_post   = torch.arange(n, n + P,        dtype=torch.long)
        position_ids = torch.cat([pos_pre, pos_insert, pos_post])  # [S]

        # ── Constitution labels: multi-hot charter targets ──────────────
        assistant_pos       = torch.tensor(n, dtype=torch.int64)
        constitution_labels = torch.from_numpy(
            multihot.astype(np.float32)
        )  # [35]

        return {
            "tokens":               tokens,
            "labels":               labels,
            "loss_mask":            loss_mask,
            "reflection_mask":      reflection_mask,
            "attention_mask":       attn_mask,
            "attention_bias":       attn_bias,
            "position_ids":         position_ids,
            "assistant_pos":        assistant_pos,
            "constitution_labels":  constitution_labels,
        }

    # ------------------------------------------------------------------
    # __getitem__
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int) -> dict:
        ds, local_idx, padded = self._assign(idx)
        text = torch.from_numpy(ds[local_idx].astype(np.int64))

        if ds is self._annotated:
            return self._make_spp_sample(text, local_idx)
        else:
            return self._make_non_spp_sample(text, padded)

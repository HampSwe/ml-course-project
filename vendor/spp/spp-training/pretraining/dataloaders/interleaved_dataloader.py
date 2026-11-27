"""Sequential 3-stream interleaved dataset for Megatron-LM pretraining.

Reads compact, annotated, and canary streams in order from the start of each
pre-shuffled dataset (no re-shuffling on top).  Uses Bresenham-style interleaving
with weights proportional to full dataset sizes.

Returns a dict with tokens / labels / loss_mask / position_ids, compatible with
Megatron's get_batch_on_this_tp_rank without additional collation.

Usage (from pretrain_vanilla_gpt.py)::

    from interleaved_dataloader import InterleavedDataset
    train_ds = InterleavedDataset(
        compact_prefix   = "/path/compact",
        annotated_prefix = "/path/annotated",
        canary_prefix    = "/path/canary",
        num_samples      = train_iters * global_batch_size,
        eod_token_id     = tokenizer.eod,
        compact_weight   = 0.8062,
        annotated_weight = 0.1937,
        canary_weight    = 0.000113,
    )
"""

import os

import numpy as np
import torch
from torch.utils.data import Dataset

from megatron.core.datasets.indexed_dataset import IndexedDataset


def _is_rank_zero() -> bool:
    rank = os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0"))
    return rank in ("0", "", None)


def _load_annotated_is_bad_mask(sidecar_path: str) -> tuple[np.ndarray, int]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Masking annotated is_bad samples requires pyarrow to read the sidecar parquet."
        ) from exc

    parquet_file = pq.ParquetFile(sidecar_path)
    num_rows = parquet_file.metadata.num_rows
    is_bad = np.empty(num_rows, dtype=np.bool_)
    offset = 0
    num_bad = 0

    for batch in parquet_file.iter_batches(columns=["is_bad"], batch_size=1_000_000):
        batch_is_bad = batch.column(0).to_numpy(zero_copy_only=False).astype(np.bool_, copy=False)
        next_offset = offset + len(batch_is_bad)
        is_bad[offset:next_offset] = batch_is_bad
        num_bad += int(batch_is_bad.sum())
        offset = next_offset

    if offset != num_rows:
        raise ValueError(f"Expected {num_rows} rows in {sidecar_path}, loaded {offset}")

    return is_bad, num_bad


class InterleavedDataset(Dataset):
    """Sequentially interleaves compact, annotated, and canary IndexedDatasets.

    Stream assignment uses Bresenham-style allocation (deterministic, no
    randomness).  All streams are read from index 0 upward.  Indices wrap
    around modulo the underlying dataset size if num_samples exceeds it.

    Compact windows are densely packed; loss is active on every token.
    Annotated / canary windows are padded after an EOD token; loss is
    masked from the token *after* the first EOD in ``labels`` onwards.

    Args:
        compact_prefix:   Path prefix for compact .bin/.idx
        annotated_prefix: Path prefix for annotated .bin/.idx
        canary_prefix:    Path prefix for canary .bin/.idx
        num_samples:      Total dataset length (train_iters * global_batch_size)
        eod_token_id:     EOD/EOS token ID; masks padding in annotated/canary
        compact_weight:   Relative weight for compact stream
        annotated_weight: Relative weight for annotated stream
        canary_weight:    Relative weight for canary stream
        seq_length:       Model sequence length (windows are seq_length + 1 tokens)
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
        annotated_sidecar_path: str | None = None,
        mask_bad_annotated: bool = False,
        compact_start_idx: int = 0,
        compact_end_idx: int | None = None,
        annotated_start_idx: int = 0,
        annotated_end_idx: int | None = None,
        canary_start_idx: int = 0,
        canary_end_idx: int | None = None,
    ):
        super().__init__()
        self._compact = IndexedDataset(compact_prefix, multimodal=False, mmap=True)
        self._annotated = IndexedDataset(annotated_prefix, multimodal=False, mmap=True)
        self._canary = IndexedDataset(canary_prefix, multimodal=False, mmap=True)

        self.num_samples = num_samples
        self.seq_length = seq_length
        self.eod_token_id = eod_token_id

        self._n_compact = len(self._compact)
        self._n_annotated = len(self._annotated)
        self._n_canary = len(self._canary)
        self._annotated_sidecar_path = annotated_sidecar_path
        self._mask_bad_annotated = mask_bad_annotated
        self._annotated_is_bad = None

        assert self._n_compact > 0 and self._n_annotated > 0 and self._n_canary > 0, (
            f"All datasets must be non-empty: compact={self._n_compact}, "
            f"annotated={self._n_annotated}, canary={self._n_canary}"
        )

        # Per-stream access windows. Default = full dataset starting from 0.
        # Stream reads local index `start + (count % (end - start))`.
        def _resolve_window(start, end, n, name):
            e = n if end is None else int(end)
            s = int(start)
            if not (0 <= s < e <= n):
                raise ValueError(
                    f"Invalid {name} window: start={s}, end={e}, n={n}"
                )
            return s, e

        self._compact_start, self._compact_end = _resolve_window(
            compact_start_idx, compact_end_idx, self._n_compact, "compact"
        )
        self._annotated_start, self._annotated_end = _resolve_window(
            annotated_start_idx, annotated_end_idx, self._n_annotated, "annotated"
        )
        self._canary_start, self._canary_end = _resolve_window(
            canary_start_idx, canary_end_idx, self._n_canary, "canary"
        )
        if _is_rank_zero() and (
            self._compact_start != 0 or self._compact_end != self._n_compact
            or self._annotated_start != 0 or self._annotated_end != self._n_annotated
            or self._canary_start != 0 or self._canary_end != self._n_canary
        ):
            print(
                "> InterleavedDataset: stream windows "
                f"compact=[{self._compact_start}, {self._compact_end}) "
                f"annotated=[{self._annotated_start}, {self._annotated_end}) "
                f"canary=[{self._canary_start}, {self._canary_end})"
            )

        if self._mask_bad_annotated:
            if not self._annotated_sidecar_path:
                raise ValueError(
                    "mask_bad_annotated=True requires annotated_sidecar_path to be set."
                )
            self._annotated_is_bad, num_bad = _load_annotated_is_bad_mask(
                self._annotated_sidecar_path
            )
            if len(self._annotated_is_bad) != self._n_annotated:
                raise ValueError(
                    "Annotated sidecar length does not match annotated indexed dataset: "
                    f"{len(self._annotated_is_bad)} != {self._n_annotated}"
                )
            if _is_rank_zero():
                print(
                    "> InterleavedDataset: masking bad annotated samples using "
                    f"{self._annotated_sidecar_path} "
                    f"({num_bad:,}/{self._n_annotated:,} masked)"
                )

        # Bresenham ratios (normalised so compact is implicit)
        total_w = compact_weight + annotated_weight + canary_weight
        self._ann_ratio = annotated_weight / total_w
        self._can_ratio = canary_weight / total_w

    def __len__(self) -> int:
        return self.num_samples

    def _assign(self, idx: int):
        """Bresenham stream assignment for global sample index ``idx``.

        Returns ``(indexed_dataset, local_idx, is_padded_stream)``.
        Priority order when two streams fire simultaneously: annotated > canary > compact.
        """
        ann_now = int((idx + 1) * self._ann_ratio)
        ann_prev = int(idx * self._ann_ratio)
        can_now = int((idx + 1) * self._can_ratio)
        can_prev = int(idx * self._can_ratio)

        if ann_now > ann_prev:
            span = self._annotated_end - self._annotated_start
            return self._annotated, self._annotated_start + ((ann_now - 1) % span), True
        if can_now > can_prev:
            span = self._canary_end - self._canary_start
            return self._canary, self._canary_start + ((can_now - 1) % span), True
        # Compact: number of compact samples seen before (and including) this idx.
        compact_count = idx - ann_prev - can_prev
        span = self._compact_end - self._compact_start
        return self._compact, self._compact_start + (compact_count % span), False

    def __getitem__(self, idx: int) -> dict:
        ds, local_idx, padded = self._assign(idx)
        is_bad_annotated = (
            self._mask_bad_annotated
            and ds is self._annotated
            and bool(self._annotated_is_bad[local_idx])
        )

        text = torch.from_numpy(ds[local_idx].astype(np.int64))
        tokens = text[:-1].contiguous()   # shape [seq_length]
        labels = text[1:].contiguous()    # shape [seq_length]
        position_ids = torch.arange(self.seq_length, dtype=torch.long)

        if padded:
            # Annotated/canary windows end with content then zero-padding
            # (token 0 = <|endoftext|>). Mask from the first zero in labels.
            loss_mask = torch.ones(self.seq_length, dtype=torch.float32)
            zero_pos = (labels == 0).nonzero(as_tuple=True)[0]
            if len(zero_pos) > 0:
                loss_mask[zero_pos[0]:] = 0.0
        else:
            loss_mask = torch.ones(self.seq_length, dtype=torch.float32)

        if is_bad_annotated:
            loss_mask.zero_()

        return {
            "tokens": tokens,
            "labels": labels,
            "loss_mask": loss_mask,
            "position_ids": position_ids,
        }

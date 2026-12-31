"""Frozen schedule and original SPP insertion draw for mixed input preparation.

Use freeze.py to combine the token shards. There is no language fallback.
"""

import hashlib
import random

from spp_mvp.data import token_boundary

TOKENIZER_SHA = "be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638"
SEED, LENGTH, CONTENT = 42, 2048, 1919
STEPS, BATCH, PER_LABEL, HOLDOUT = 1464, 960, 200000, 5000


def boundary(row, encoded, tok):
    text = row["text"]
    if "reflection_position" in row:
        offset = row["reflection_position"]
        if type(offset) is not int or not 0 < offset < len(text):
            return None
        prefix = text[:offset]
        if (
            row["source"] == "fineweb"
            and hashlib.sha256(prefix.encode()).hexdigest() != row["prefix_sha256"]
        ):
            raise ValueError(f"Annotation prefix does not match {row['doc_id']}")
        ids = tok.encode(prefix, add_special_tokens=False).ids
        if (
            0 < len(ids) < min(CONTENT, len(encoded.ids))
            and encoded.ids[: len(ids)] == ids
        ):
            return offset, len(ids)
        return None
    # Only older FineWeb rows without a released prefix use the original seeded draw.
    from pipeline.tokenizer import _sample_tok_idx

    limit = min(1024, len(encoded.ids))
    if limit > 1:
        target = _sample_tok_idx(limit, random.Random(f"42_{row['doc_id']}"))
        return token_boundary(text, encoded, tok, target, limit)
    return None


if __name__ == "__main__":
    raise SystemExit(
        "Use the staged instructions in README.md and finish with freeze.py."
    )

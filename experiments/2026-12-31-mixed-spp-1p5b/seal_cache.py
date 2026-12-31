"""Seal a complete mixed cache after CPU checks against the frozen split and loader."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from count_safe import LANGS, TOKENIZER, TOKENIZER_SHA, digest, require
from schedule import HERE, schedule
from tokenizers import Tokenizer
from validation import check_shapes, load_validation

from spp_mvp.mixed_streams import cached_streams
from spp_mvp.training import check_mixed_schedule, make_collator

MODEL = "swiss-ai/Apertus-v1.1-1.5B"
REVISION = "dbe8919b2f0389888bada6b3a19e81e0ef4286c1"


def receipt(folder, name):
    return json.loads((folder / name).read_bytes())


def metadata(root, stage):
    plan = schedule()
    require(
        plan == receipt(HERE, "schedule.json") and digest(TOKENIZER) == TOKENIZER_SHA,
        "Schedule/tokenizer mismatch",
    )
    split = receipt(HERE, "selection.json")
    marked = receipt(stage, "marked-receipt.json")
    for name in (
        "groups",
        "marked_ids_sha256",
        "validation_sha256",
        "validation_ids_sha256",
    ):
        require(marked[name] == split[name], "Marked selection changed: " + name)
    require(
        marked["tokenizer_sha256"] == TOKENIZER_SHA
        and marked["documents"] == plan["marked_per_epoch"]
        and marked["pins"]["selection.json"] == plan["selection_sha256"],
        "Wrong marked cache",
    )
    held = stage / "validation.jsonl"
    if not held.exists():
        source = root / "revised-marked/validation.jsonl"
        require(digest(source) == split["validation_sha256"], "Holdout changed")
        tmp = held.with_suffix(".tmp")
        shutil.copyfile(source, tmp)
        tmp.replace(held)
    files = {
        "marked.arrow": marked["marked_sha256"],
        "validation.jsonl": split["validation_sha256"],
        "marked-receipt.json": digest(stage / "marked-receipt.json"),
    }
    ordinary = receipt(HERE, "ordinary-selection.json")
    for lang in LANGS:
        stem = f"ordinary-{lang}"
        r = receipt(stage, stem + ".json")
        selected = ordinary["groups"][lang]
        require(
            r["selection_sha256"] == plan["ordinary_selection_sha256"]
            and all(
                r[f] == selected[f]
                for f in ("windows", "documents", "ids_sha256", "article_tokens")
            )
            and r["language"] == lang
            and r["tokenizer_sha256"] == TOKENIZER_SHA
            and r["inputs"]
            == selected["plain_inputs"]
            == selected["reflections_inputs"]
            and r["dtype"] == "<u4"
            and r["lookahead"] == 1,
            "Wrong packed receipt: " + lang,
        )
        files[stem + ".bin"] = r["sha256"]
        files[stem + ".json"] = digest(stage / (stem + ".json"))
    plan.update(
        status="cache_verified",
        cache_version=1,
        files=files,
        model=MODEL,
        model_revision=REVISION,
        tokenizer_sha256=TOKENIZER_SHA,
        validation_size=split["validation_size"],
        validation_sha256=split["validation_sha256"],
        marked_ids_sha256=split["marked_ids_sha256"],
        validation_ids_sha256=split["validation_ids_sha256"],
        schedule_sha256=digest(HERE / "schedule.json"),
    )
    return plan


def verify(stage, plan):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    print("Checking both memory-mapped arms and full file digests", flush=True)
    plain, ordinary = cached_streams(stage, plan, tokenizer, False)
    annotated, other = cached_streams(stage, plan, tokenizer, True)
    require(
        len(plain) == len(annotated) == 946000
        and len(ordinary) == len(other) == 453680,
        "Unexpected stream lengths",
    )
    # Validate dataset and optimizer settings without loading a model or running Trainer.
    check_mixed_schedule(
        SimpleNamespace(**plan, batch_size=2, gradient_accumulation_steps=40),
        plan,
        4,
        annotated,
        ordinary,
    )
    order = hashlib.sha256()
    for chunk in plain.ids.chunks:
        for key in chunk.to_pylist():
            order.update((key + "\n").encode())
    require(
        order.hexdigest() == plan["marked_ids_sha256"], "Marked ID sequence changed"
    )
    size = plan["sequence_length"]
    collate = make_collator(size, 3, defer_mask=True)
    for idx in sorted({0, len(plain) - 1, *range(0, len(plain), 1024)}):
        a, b = plain[idx], annotated[idx]
        pos, stop = b.insertion
        require(
            a.doc_id == b.doc_id
            and a.insertion is None
            and b.tokens[pos] == 67
            and np.array_equal(a.tokens[:pos], b.tokens[:pos])
            and pos < stop <= size
            and len(b.tokens) <= size + 1,
            "Marked readback mismatch",
        )
        if idx in (0, len(plain) - 1):
            collate([a, b])
    offset = 0
    for lang in LANGS:
        n = plan["ordinary_windows"][lang]
        a, b, c = ordinary[offset], other[offset + 1], ordinary[offset + n - 1]
        require(
            a.language == b.language == c.language == lang
            and len(a.tokens) == len(c.tokens) == size + 1
            and a.tokens[-1] == b.tokens[0]
            and np.array_equal(a.tokens, other[offset].tokens)
            and np.array_equal(c.tokens, other[offset + n - 1].tokens),
            "Broken ordinary boundary",
        )
        collate([a, c])
        offset += n
    print("Checking held-out IDs, all prefixes and target counts", flush=True)
    groups = load_validation(stage, plan, tokenizer)
    checked = check_shapes(groups)
    require(
        [{"source": s, "language": l, **c} for (s, l), c in checked.items()]
        == receipt(HERE, "validation-check.json")["groups"],
        "Validation coverage changed",
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--publish", type=Path, required=True)
    args = parser.parse_args()
    stage, final = args.stage.resolve(), args.publish.resolve()
    require(
        stage.parent == final.parent and not final.exists() and stage.is_dir(),
        "Unsafe cache destination",
    )
    plan = metadata(Path(os.environ["RUN"]), stage)
    verify(stage, plan)
    require(
        {f.name for f in stage.iterdir()} == set(plan["files"]),
        "Unexpected cache files",
    )
    require(
        all(f.is_file() and not f.is_symlink() for f in stage.iterdir()),
        "Expected regular private files",
    )
    manifest = stage / "corpus.metadata.json"
    with manifest.open("x") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    stage.rename(final)
    print("Published verified cache", final, digest(final / manifest.name), flush=True)


if __name__ == "__main__":
    main()

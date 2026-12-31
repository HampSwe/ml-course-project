"""Plan two exact passes after reserving multilingual validation.

The old unscreened token-count receipt cannot authorize trainer arguments.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPOCHS = 2
GLOBAL_BATCH = 320
ORDINARY_PER_EPOCH = 453_680
LEARNING_RATE = 3e-5
WARMUP_RATIO = 0.03
LANGS = ("en", "fr", "tr", "ar")
SELECTION_SHA = "2b8339047be50a4b053f69a11115b506025b9ef06ac29d0b5cc6dd01765e2821"


def split_windows(total, weights):
    """Largest-remainder allocation with ties resolved in insertion order."""
    n = sum(weights.values())
    q = {lang: total * docs // n for lang, docs in weights.items()}
    order = sorted(q, key=lambda lang: -(total * weights[lang] % n))
    for lang in order[: total - sum(q.values())]:
        q[lang] += 1
    return q


def pdf_batch_estimates(marked_presentations, model_billions=1.5):
    """Reproduce Appendix B(c) using marked presentations as the data proxy."""
    return {
        f"{ref_n:g}B": 960
        * (marked_presentations / ref_d) ** 0.47
        * (model_billions / ref_n) ** 0.087
        for ref_n, ref_d in ((1.7, 14_000_000), (3, 70_000_000))
    }


def schedule(*, with_selection=True):
    raw = (HERE / "selection.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SELECTION_SHA:
        raise ValueError("Unexpected marked training or validation split")
    data = json.loads(raw)
    old = json.loads((HERE / "mixed.metadata.json").read_text())
    validation = json.loads((HERE / "validation-check.json").read_text())
    if (
        data["original_ids_sha256"] != old["marked_ids_sha256"]
        or old["validation_ids_sha256"] != data["dlab_validation_ids_sha256"]
        or data["validation_sha256"] != validation["validation_sha256"]
        or not validation["verified_all_prefixes"]
        or data["validation_size"] != sum(r["documents"] for r in validation["groups"])
        or data["validation_size"] != 9000
    ):
        raise ValueError("Unverified validation split")
    by_language = Counter()
    for r in data["groups"]:
        by_language[r["language"]] += r["documents"]
    marked = data["marked_sequences"]
    if sum(by_language.values()) != marked or marked != 946000:
        raise ValueError("Incomplete marked split")
    batch, length = GLOBAL_BATCH, old["sequence_length"]
    estimates = pdf_batch_estimates(marked * EPOCHS)
    if not min(estimates.values()) <= batch <= max(estimates.values()):
        raise ValueError("Global batch lies outside the two PDF scaling estimates")
    # The supply calculation uses the same window budget as the frozen selection.
    # Changing optimizer batch size must never resample the ordinary corpus.
    ordinary = ORDINARY_PER_EPOCH
    windows = marked + ordinary
    interval, remainder = divmod(windows, 2 * batch)
    if remainder or length != 2048:
        raise ValueError("Expected full batches at every half epoch of the frozen mix")
    steps = 2 * interval
    total = steps * EPOCHS
    saves = list(range(interval, total + 1, interval))
    quarters = [(q * steps + 3) // 4 for q in range(4 * EPOCHS + 1)]
    plan = {
        "recipe": old["recipe"],
        "status": "proposed_until_safe_ordinary_selection",
        "selection_sha256": SELECTION_SHA,
        "arms": ["plain", "reflections"],
        "seed": data["seed"],
        "epochs": EPOCHS,
        "steps_per_epoch": steps,
        "max_steps": total,
        "save_steps": interval,
        "keep_full_steps": saves,
        # Evaluate after the first completed update at each nominal quarter.
        # A fixed rounded interval would drift away from the full saves.
        "annotation_loss_steps": quarters,
        "ordinary_loss_steps": quarters,
        "global_batch": batch,
        "optimizer": "adamw",
        "precision_policy": "bf16_model_grad_fp32_master_adamw_v1",
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_epsilon": 1e-8,
        "weight_decay": 0.1,
        "max_grad_norm": 1.0,
        "pdf_batch_estimates": {k: round(v, 3) for k, v in estimates.items()},
        "learning_rate": LEARNING_RATE,
        "lr_scheduler_type": "linear",
        "warmup_ratio": WARMUP_RATIO,
        "warmup_steps": math.ceil(total * WARMUP_RATIO),
        "article_content_limit": 1919,
        "reflection_limit": "remaining_context_including_one_lookahead_target",
        "sequence_length": length,
        "annotated_weight": marked / windows,
        "marked_per_epoch": marked,
        "ordinary_per_epoch": ordinary,
        "proportional_ordinary_windows": split_windows(
            ordinary, {l: by_language[l] for l in LANGS}
        ),
        "marked_presentations_per_arm": marked * EPOCHS,
        "compact_presentations_per_arm": ordinary * EPOCHS,
        "padded_positions_per_arm": windows * length * EPOCHS,
        "planned_unpadded_inputs": {
            arm: EPOCHS
            * (sum(row[arm + "_inputs"] for row in data["groups"]) + ordinary * length)
            for arm in ("plain", "reflections")
        },
    }

    if not with_selection:
        return plan
    raw = (HERE / "ordinary-selection.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != "07bcf12b7d6075b803a4e1b549b6066f2a789f7702afeb2a27bb3c7c1bf216b9":
        raise ValueError("Unexpected ordinary selection")
    selected = json.loads(raw)
    groups = selected["groups"]
    capacity = (HERE / "safe-capacity.json").read_bytes()
    if (
        selected["marked_selection_sha256"] != SELECTION_SHA
        or selected["capacity_sha256"] != hashlib.sha256(capacity).hexdigest()
        or selected["seed"] != plan["seed"]
        or selected["sequence_length"] != length
        or selected["safety"] != "positive safe label only"
        or set(groups) != set(LANGS)
        or sum(r["windows"] for r in groups.values()) != ordinary
        or {l: groups[l]["windows"] for l in LANGS}
        != json.loads(capacity)["illustrative_capped_proportional_windows"]
        or any(
            r["plain_inputs"] != r["windows"] * length
            or r["reflections_inputs"] != r["plain_inputs"]
            or r["article_tokens"] + r["documents"]
            != r["plain_inputs"] + 1 + r["unused_after_lookahead"]
            for r in groups.values()
        )
    ):
        raise ValueError("Inconsistent safety-screened stream")
    plan.pop("proportional_ordinary_windows")
    plan["ordinary_windows"] = {l: groups[l]["windows"] for l in LANGS}
    plan["ordinary_selection_sha256"] = sha
    plan["status"] = "schedule_frozen"
    return plan


def trainer_args(cache, world_size, microbatch):
    """Emit one CLI argument per line only for the verified, complete run cache."""
    plan = schedule()
    if min(world_size, microbatch) < 1 or GLOBAL_BATCH % (world_size * microbatch):
        raise ValueError("World size times microbatch must divide 320")
    raw = (cache / "corpus.metadata.json").read_bytes()
    if raw != (HERE / "cache-receipt.json").read_bytes():
        raise ValueError("Cache manifest differs from the verified run receipt")
    manifest = json.loads(raw)
    saved = (HERE / "schedule.json").read_bytes()
    expected = {
        "marked.arrow",
        "marked-receipt.json",
        "validation.jsonl",
        *(f"ordinary-{lang}.{ext}" for lang in LANGS for ext in ("bin", "json")),
    }
    if (
        manifest["status"] != "cache_verified"
        or manifest["cache_version"] != 1
        or json.loads(saved) != plan
        or manifest["schedule_sha256"] != hashlib.sha256(saved).hexdigest()
        or any(manifest[k] != v for k, v in plan.items() if k != "status")
        or set(manifest["files"]) != expected
    ):
        raise ValueError("Cache and approved schedule disagree")
    for name, sha in manifest["files"].items():
        path = cache / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular cache file: {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Cache file changed: {name}")
    flags = {
        "run_dir": cache.resolve(),
        "model": manifest["model"],
        "model_revision": manifest["model_revision"],
        "batch_size": microbatch,
        "gradient_accumulation_steps": GLOBAL_BATCH // (world_size * microbatch),
        "reflection_budget": plan["sequence_length"]
        - 1
        - plan["article_content_limit"],
        **{
            k: plan[k]
            for k in (
                "max_steps",
                "sequence_length",
                "annotated_weight",
                "seed",
                "learning_rate",
                "warmup_ratio",
                "save_steps",
                "keep_full_steps",
            )
        },
    }
    for key, value in flags.items():
        yield "--" + key.replace("_", "-")
        yield from map(str, value if isinstance(value, list) else [value])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trainer-args",
        action="store_true",
        help="Requires a verified mixed training cache.",
    )
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--microbatch", type=int)
    args = parser.parse_args()
    if args.trainer_args:
        if None in (args.cache, args.world_size, args.microbatch):
            parser.error(
                "--trainer-args requires --cache, --world-size and --microbatch"
            )
        try:
            print(*trainer_args(args.cache, args.world_size, args.microbatch), sep="\n")
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        return
    if any(v is not None for v in (args.cache, args.world_size, args.microbatch)):
        parser.error("Cache and hardware options require --trainer-args")
    print(json.dumps(schedule(), indent=2))


if __name__ == "__main__":
    main()

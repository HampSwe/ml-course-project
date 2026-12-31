"""Measure unique, screened ordinary capacity at the original language shares.

No new labels, new draws, repetition, training cache or filling from another language.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from count_safe import LANGS, TOKENIZER_SHA, digest, hash_bytes, require
from schedule import HERE, schedule, split_windows

MANIFESTS = {
    "en": "ca5d64cd7a951a96e00ccddd79f46134077866cee05a9214710c4643d3081370",
    "fr": "8133a3da9e10e42b471d8f36ca128f4095ed21153d68fa20a12269ec8cbe1408",
    "tr": "90d3a8b075aec6d2bc46bfbbfd34be20fc5ded302f6dfad3c7ab681f73928327",
    "ar": "42e4cb2101e32ba2444c03ec634e3109fb95c3889ae84558f2bf710e42893472",
}


def exclusions(root):
    """Recover the union of train and validation identities from the pinned shards."""
    split = json.loads((HERE / "selection.json").read_bytes())
    train = root / "revised-marked/train.ids"
    val = train.with_name("validation.jsonl")
    require(
        digest(train) == split["marked_ids_sha256"]
        and digest(val) == split["validation_sha256"],
        "Split changed",
    )
    with val.open() as f:
        held = {r["doc_id"]: hash_bytes(r["text"]) for r in map(json.loads, f)}
    keys = set(train.read_text().splitlines())
    require(
        len(keys) == 946000 and len(held) == 9000 and keys.isdisjoint(held),
        "Incomplete or overlapping split",
    )
    keys.update(held)
    hashes = json.loads((HERE / "input-hashes.json").read_bytes())
    observed = {}
    for name, sha in hashes.items():
        if name.split("/")[0] not in ("fw-tokens", "dlab-tokens"):
            continue
        p = root / name
        require(digest(p) == sha, "Marked shard changed")
        for b in pq.ParquetFile(p).iter_batches(
            batch_size=1024, columns=["doc_id", "text"], use_threads=False
        ):
            for key, text in zip(
                b["doc_id"].to_pylist(), b["text"].to_pylist(), strict=True
            ):
                if key in keys:
                    h = hash_bytes(text)
                    require(
                        observed.setdefault(key, h) == h,
                        "Conflicting article for an ID",
                    )
    require(
        observed.keys() == keys and all(observed[k] == h for k, h in held.items()),
        "Unmatched articles",
    )
    set_held = set(held.values())
    require(
        len(set_held) == len(held)
        and sum(h in set_held for h in observed.values()) == len(held),
        "Held-out text in training",
    )
    return {hash_bytes(k.partition(":")[2]) for k in keys}, set(observed.values())


def candidates(root, lang):
    src = root / "safe-pool" / lang
    counts = root / "safe-counts" / lang
    manifest = src / "manifest.json"
    require(digest(manifest) == MANIFESTS[lang], "Source manifest changed")
    m = json.loads(manifest.read_bytes())
    r = json.loads((counts / "receipt.json").read_bytes())
    require(
        r["manifest_sha256"] == MANIFESTS[lang]
        and r["tokenizer_sha256"] == TOKENIZER_SHA
        and list(r["files"]) == list(m["files"]),
        "Incomplete tokenization",
    )
    for name, expected in m["files"].items():
        p = src / name
        q = counts / name
        require(
            digest(p) == expected and digest(q) == r["files"][name],
            "Corrupt candidate or lengths",
        )
        b = pq.ParquetFile(q).read(use_threads=False)
        require(
            b.num_rows == pq.ParquetFile(p).metadata.num_rows, "Length coverage changed"
        )
        yield from zip(
            *(b[k].to_pylist() for k in ("key", "article", "length")), strict=True
        )


def audit(root, langs):
    plan = schedule(with_selection=False)
    seen, texts = exclusions(root)
    size = plan["sequence_length"]
    report = {}
    for lang in langs:
        n = eligible = tokens = 0
        ids = hashlib.sha256()
        for key, h, length in candidates(root, lang):
            n += 1
            if length <= 0 or key in seen or h in texts:
                continue
            seen.add(key)
            texts.add(h)
            eligible += 1
            tokens += length
            ids.update(key)
        require(
            n
            == json.loads((root / "safe-pool" / lang / "manifest.json").read_bytes())[
                "documents"
            ],
            "Candidate count mismatch",
        )
        capacity = (tokens + eligible - 1) // size
        goal = plan["proportional_ordinary_windows"][lang]
        report[lang] = {
            "candidate_ids": n,
            "eligible_documents": eligible,
            "article_tokens": tokens,
            "available_windows": capacity,
            "available_inputs": capacity * size,
            "target_windows": goal,
            "target_inputs": goal * size,
            "missing_windows": max(0, goal - capacity),
            "candidate_manifest_sha256": MANIFESTS[lang],
            "ordered_key_hashes_sha256": ids.hexdigest(),
            "count_receipt_sha256": digest(
                root / "safe-counts" / lang / "receipt.json"
            ),
        }
        print(lang, eligible, tokens, capacity, goal, flush=True)
    if tuple(langs) != LANGS:
        return
    total = plan["ordinary_per_epoch"]
    capacity = {l: r["available_windows"] for l, r in report.items()}
    weights = plan["proportional_ordinary_windows"]
    # A feasibility illustration only. No plan changes and no training rows selected.
    proposal = {}
    if sum(capacity.values()) >= total:
        active = {
            l: sum(
                g["documents"]
                for g in json.loads((HERE / "selection.json").read_bytes())["groups"]
                if g["language"] == l
            )
            for l in weights
        }
        while active:
            quotas = split_windows(total - sum(proposal.values()), active)
            short = [l for l in active if capacity[l] < quotas[l]]
            if not short:
                proposal.update(quotas)
                break
            for l in short:
                proposal[l] = capacity[l]
                del active[l]
        require(
            sum(proposal.values()) == total
            and all(proposal[l] <= capacity[l] for l in capacity),
            "Infeasible illustration",
        )
    result = {
        "scope": "screened FineWeb replay and Arabic archives, one pass, no repeats",
        "tokenizer_sha256": TOKENIZER_SHA,
        "selection_sha256": plan["selection_sha256"],
        "sequence_length": size,
        "groups": report,
        "proportional_mix_feasible": all(
            r["missing_windows"] == 0 for r in report.values()
        ),
        "illustrative_capped_proportional_windows": proposal,
    }
    (root / "safe-capacity.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    audit(Path(os.environ["RUN"]), LANGS[: args.first])

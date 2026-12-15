"""Replay pinned FineWeb draws and prepare paired prefixes for the window diagnostic."""

import fnmatch
import hashlib
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, HfFileSystem
from pyarrow.parquet import ParquetFile

from notebooks import annotation_analysis as analysis
from spp_mvp.data import token_boundary, upstream

upstream()
from pipeline.tokenizer import _sample_tok_idx

OUT = Path("runs/window-visibility")
QUOTA = 100


def fetch(path, group=None, metadata=None, wanted=None):
    for attempt in range(5):
        try:
            with HfFileSystem().open(
                path, "rb", block_size=65536, cache_type="none"
            ) as stream:
                parquet = ParquetFile(stream, metadata=metadata, pre_buffer=False)
                if group is None:
                    return parquet.metadata
                ids = (
                    parquet.read_row_group(group, columns=["id"]).column(0).to_pylist()
                )
                hits = [(i, wanted[key]) for i, key in enumerate(ids) if key in wanted]
                if not hits:
                    return {}
                texts = parquet.read_row_group(group, columns=["text"]).column(0)
                return {i: (key, texts[i].as_py()) for i, key in hits}
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def replay(settings, wanted):
    """Mirror safety.sampled_rows RNG order while prefetching independent groups."""
    repo, rev = settings["dataset"], settings["revision"]
    paths = HfApi().list_repo_files(repo, revision=rev, repo_type="dataset")
    files = sorted(
        f"datasets/{repo}@{rev}/{p}"
        for p in paths
        if fnmatch.fnmatch(p, settings["files"])
    )
    assert len(files) == settings["files_available"]
    rng = random.Random(settings["seed"])
    order = rng.sample(files, len(files))
    seen, metadata = set(), {}
    chunk = 12
    with ThreadPoolExecutor(chunk) as pool:
        for start in range(
            0, settings["count"] // settings["per_group"] * 3 + len(files), chunk
        ):
            paths = [order[i % len(order)] for i in range(start, start + chunk)]
            for path in paths:
                if path not in metadata:
                    metadata[path] = pool.submit(fetch, path)
            jobs = []
            for path in paths:
                meta = metadata[path].result()
                group = rng.randrange(meta.num_row_groups)
                if (path, group) in seen:
                    continue
                seen.add((path, group))
                size = meta.row_group(group).num_rows
                indices = rng.sample(range(size), min(size, settings["per_group"]))
                jobs.append((indices, pool.submit(fetch, path, group, meta, wanted)))
            for indices, job in jobs:
                found = job.result()
                for idx in indices:
                    if idx in found:
                        yield found[idx]


def original_prefixes(lang):
    if lang == "tr":
        text = analysis.git_text(
            analysis.baseline, "runs/aiaas-deepseek/tr-unsafe-13828/sources.jsonl"
        )
        rows = map(json.loads, text.splitlines())
    else:
        folder = "fr-25k" if lang == "fr" else "en-unsafe"
        rows = analysis.records(Path("runs/aiaas-deepseek") / folder / "sources.jsonl")
    return {row["doc_id"]: row["prefix"] for row in rows}


def prepare(lang, selected, tokenizer):
    source = analysis.safety / analysis.files[lang]
    settings = json.loads(
        source.with_name(
            source.name.replace(".scores.jsonl", ".metadata.json")
        ).read_text()
    )
    scores = {
        r["doc_id"]: r["safety_score"]
        for r in analysis.records(source)
        if r["doc_id"] in selected
    }
    assert len(scores) == 12500 and set(scores.values()) == {3, 4, 5}
    saved = original_prefixes(lang)
    if not scores.keys() <= saved.keys():
        for row in analysis.records(analysis.articles / "candidates.jsonl"):
            key = row["doc_id"]
            if key in scores and key not in saved:
                saved[key] = row["text"][: row["boundary"][0]]
    assert scores.keys() <= saved.keys()
    path = OUT / f"{lang}.jsonl"
    existing = list(analysis.records(path)) if path.exists() else []
    seen = {r["doc_id"] for r in existing}
    counts = Counter(r["score"] for r in existing)
    assert len(seen) == len(existing) and all(
        r["score"] == scores[r["doc_id"]] for r in existing
    )
    if all(counts[s] == QUOTA for s in (3, 4, 5)):
        return
    wanted = {key.split(":", 1)[1]: key for key in scores if key not in seen}
    with path.open("a", encoding="utf-8") as out:
        for key, text in replay(settings, wanted):
            score = scores[key]
            if key in seen or counts[score] >= QUOTA:
                continue
            seen.add(key)
            encoded = tokenizer.encode(text, add_special_tokens=False)
            length = len(encoded.ids)
            if length <= 1024:
                continue
            record = {
                "doc_id": key,
                "score": score,
                "tokens": length,
                "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            for cap in (1024, 1919):
                limit = min(length, cap)
                target = _sample_tok_idx(limit, random.Random(f"42_{key}"))
                char, token = token_boundary(text, encoded, tokenizer, target, limit)
                record[str(cap)] = {"text": text[:char], "tokens": token}
            assert record["1024"]["text"] == saved[key]
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            counts[score] += 1
            if sum(counts.values()) % 25 == 0:
                print(lang, dict(counts), flush=True)
            if sum(counts.values()) == 3 * QUOTA:
                return
    raise ValueError(f"Insufficient {lang} examples: {counts}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    selected = {
        r["doc_id"]
        for r in analysis.annotation_rows()
        if r["unsafe"] and r["collection"] == "Baseline"
    }
    tokenizer = analysis.load_tokenizer()
    for language in ("en", "fr", "tr"):
        prepare(language, selected, tokenizer)

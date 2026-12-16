#!/usr/bin/env python3
"""Extend the clean-compact EN+FR corpus with replayed clean-compact Turkish (25k annotated + unannotated safe)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import HfFileSystem, hf_hub_download
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer

from spp_mvp.data import token_boundary, upstream
from spp_mvp.safety import DATASETS, parquet_files, sample_documents
from spp_mvp.training import BASE_MODEL, BASE_REVISION, file_hash, read_jsonl

upstream()
from pipeline.tokenizer import _sample_tok_idx  # noqa: E402


class NullProgress:
    def advance(self):
        return None


def read_id_list(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_by_doc_id(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for row in read_jsonl(path):
        records[row["doc_id"]] = row
    return records


def build_trilingual_corpus(args: argparse.Namespace) -> dict:
    if not args.base_corpus.is_file() or not args.base_metadata.is_file():
        raise FileNotFoundError("Base corpus.jsonl and corpus.metadata.json are required")

    base_meta = json.loads(args.base_metadata.read_text(encoding="utf-8"))
    base_sha = file_hash(args.base_corpus)
    if base_meta.get("corpus_sha256") != base_sha:
        raise ValueError(
            f"Base corpus SHA-256 ({base_sha}) != metadata ({base_meta.get('corpus_sha256')})"
        )
    if args.expected_base_sha256 and base_sha != args.expected_base_sha256:
        raise ValueError(
            f"Base corpus SHA-256 ({base_sha}) != expected ({args.expected_base_sha256})"
        )

    tr_safe_all_ids = read_id_list(args.tr_safe_ids)
    tr_unsafe_all_ids = read_id_list(args.tr_unsafe_ids)
    tr_all_flagged_unsafe = set(read_id_list(args.tr_all_unsafe_ids))

    if len(tr_safe_all_ids) < args.tr_per_class or len(tr_unsafe_all_ids) < args.tr_per_class:
        raise ValueError("Insufficient Turkish safe/unsafe IDs for --tr-per-class")

    tr_ann_safe = set(tr_safe_all_ids[: args.tr_per_class])
    tr_ann_unsafe = set(tr_unsafe_all_ids[: args.tr_per_class])
    tr_ann_ids = tr_ann_safe | tr_ann_unsafe
    tr_dropped_extra_ann_safe = set(tr_safe_all_ids) - tr_ann_safe

    assert tr_ann_safe.isdisjoint(tr_all_flagged_unsafe), "Turkish safe/unsafe IDs overlap"
    assert tr_ann_unsafe <= tr_all_flagged_unsafe, "Turkish annotated unsafe IDs must be subset of 250k unsafe"

    tr_safe_srcs = load_by_doc_id(args.tr_safe_sources)
    tr_unsafe_srcs = load_by_doc_id(args.tr_unsafe_sources)
    tr_srcs = {**tr_safe_srcs, **tr_unsafe_srcs}

    tr_safe_refl = load_by_doc_id(args.tr_safe_reflections)
    tr_unsafe_refl = load_by_doc_id(args.tr_unsafe_reflections)
    tr_refl = {**tr_safe_refl, **tr_unsafe_refl}

    missing_refl = [d for d in tr_ann_ids if d not in tr_refl or d not in tr_srcs]
    if missing_refl:
        raise ValueError(f"Missing Turkish reflections/sources for {len(missing_refl)} IDs, e.g. {missing_refl[0]}")

    tokenizer_path = hf_hub_download(args.model, filename="tokenizer.json", revision=args.model_revision)
    tokenizer_sha = file_hash(Path(tokenizer_path))
    expected_tok_sha = base_meta.get("tokenizer_sha256", base_meta.get("tokenizer_pin"))
    if tokenizer_sha != expected_tok_sha:
        raise ValueError(f"Tokenizer SHA-256 ({tokenizer_sha}) != base corpus ({expected_tok_sha})")
    tokenizer = Tokenizer.from_file(tokenizer_path)

    language, repo, pattern, revision = DATASETS["fineweb2-hq-plus-tr"]
    if language != "tr":
        raise ValueError(f"Unexpected dataset language {language}")
    fs = HfFileSystem()
    files = parquet_files(fs, repo, pattern, revision)

    def open_parquet(name):
        @contextmanager
        def opened():
            with fs.open(name, "rb") as stream:
                yield ParquetFile(stream, pre_buffer=False)

        return opened()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_corpus_path = args.output_dir / "corpus.jsonl"
    out_corpus_tmp = args.output_dir / "corpus.jsonl.tmp"
    out_meta_path = args.output_dir / "corpus.metadata.json"
    out_refl_path = args.output_dir / "reflections-trilingual-75k.jsonl"
    out_summary_path = args.output_dir / "trilingual-corpus-summary.json"

    out_hash = hashlib.sha256()
    tr_stats = {
        "sampled_total": 0,
        "annotated_safe_docs": 0,
        "annotated_safe_tokens": 0,
        "annotated_unsafe_docs": 0,
        "annotated_unsafe_tokens": 0,
        "unannotated_safe_docs": 0,
        "unannotated_safe_tokens": 0,
        "dropped_unannotated_unsafe_docs": 0,
        "dropped_extra_annotated_safe_docs": 0,
        "dropped_empty_docs": 0,
        "dropped_no_boundary_annotated": 0,
        "prefix_verified_count": 0,
    }
    seen_tr_ann: set[str] = set()
    tr_source_tokens = 0
    tr_ann_source_tokens = 0

    content_limit = args.sequence_length - args.reflection_budget - 1

    try:
        with out_corpus_tmp.open("wb") as dst:
            # 1. Copy base EN+FR clean-compact corpus rows unchanged
            with args.base_corpus.open("rb") as src:
                for raw_line in src:
                    if not raw_line.strip():
                        continue
                    dst.write(raw_line)
                    out_hash.update(raw_line)

            # 2. Replay pinned 250k Turkish FineWeb2-HQ-Plus sample and append clean-compact TR rows
            print(
                f"Replaying {repo} ({pattern} @ {revision[:12]}), count={args.tr_sample_count}, seed={args.tr_sample_seed}, per_group={args.tr_per_group}...",
                flush=True,
            )
            for doc in sample_documents(
                open_parquet,
                files,
                "tr",
                args.tr_sample_count,
                args.tr_per_group,
                random.Random(args.tr_sample_seed),
                NullProgress(),
            ):
                tr_stats["sampled_total"] += 1
                doc_id = doc["doc_id"]
                text = doc["text"]

                if doc_id not in tr_ann_ids:
                    if doc_id in tr_all_flagged_unsafe:
                        tr_stats["dropped_unannotated_unsafe_docs"] += 1
                        continue
                    if doc_id in tr_dropped_extra_ann_safe:
                        tr_stats["dropped_extra_annotated_safe_docs"] += 1
                        continue

                encoded = tokenizer.encode(text, add_special_tokens=False)
                tok_len = len(encoded.ids)
                if tok_len == 0:
                    tr_stats["dropped_empty_docs"] += 1
                    continue

                if doc_id in tr_ann_ids:
                    limit = min(args.insertion_cap, tok_len, content_limit)
                    if limit <= 1:
                        tr_stats["dropped_no_boundary_annotated"] += 1
                        continue
                    target = _sample_tok_idx(min(args.insertion_cap, tok_len), random.Random(f"42_{doc_id}"))
                    found = token_boundary(text, encoded, tokenizer, target, limit)
                    if found is None:
                        tr_stats["dropped_no_boundary_annotated"] += 1
                        continue
                    char_idx, tok_idx = found
                    expected_prefix = tr_srcs[doc_id]["prefix"]
                    if text[:char_idx] != expected_prefix:
                        raise ValueError(
                            f"{doc_id}: replayed prefix mismatch! got len {len(text[:char_idx])}, expected len {len(expected_prefix)}"
                        )
                    tr_stats["prefix_verified_count"] += 1
                    seen_tr_ann.add(doc_id)
                    row = {
                        "doc_id": doc_id,
                        "language": "tr",
                        "split": "train",
                        "annotated": True,
                        "token_length": tok_len,
                        "reflection_position": char_idx,
                        "reflection_token_index": tok_idx,
                        "text": text,
                    }
                    tr_ann_source_tokens += tok_len
                    if doc_id in tr_ann_unsafe:
                        tr_stats["annotated_unsafe_docs"] += 1
                        tr_stats["annotated_unsafe_tokens"] += tok_len
                    else:
                        tr_stats["annotated_safe_docs"] += 1
                        tr_stats["annotated_safe_tokens"] += tok_len
                else:
                    row = {
                        "doc_id": doc_id,
                        "language": "tr",
                        "split": "train",
                        "annotated": False,
                        "token_length": tok_len,
                        "reflection_position": None,
                        "reflection_token_index": None,
                        "text": text,
                    }
                    tr_stats["unannotated_safe_docs"] += 1
                    tr_stats["unannotated_safe_tokens"] += tok_len

                tr_source_tokens += tok_len
                encoded_line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
                dst.write(encoded_line)
                out_hash.update(encoded_line)

                if tr_stats["sampled_total"] % 25000 == 0:
                    print(
                        f"  TR replay progress: {tr_stats['sampled_total']:,}/{args.tr_sample_count:,} "
                        f"(ann={len(seen_tr_ann):,}/{len(tr_ann_ids):,}, unann_safe={tr_stats['unannotated_safe_docs']:,})",
                        flush=True,
                    )

        if seen_tr_ann != tr_ann_ids:
            missing = sorted(tr_ann_ids - seen_tr_ann)
            raise ValueError(f"Missing {len(missing)} annotated Turkish docs in replay, first={missing[0]}")

        out_corpus_tmp.replace(out_corpus_path)
    except Exception:
        if out_corpus_tmp.exists():
            out_corpus_tmp.unlink()
        raise

    out_sha = out_hash.hexdigest()

    # Combine 50k EN+FR reflections + 25k selected TR reflections
    en_fr_count = 0
    tr_written = 0
    seen_refl_ids: set[str] = set()
    with out_refl_path.open("w", encoding="utf-8") as rf:
        for row in read_jsonl(args.en_fr_reflections):
            did = row["doc_id"]
            if did in seen_refl_ids:
                raise ValueError(f"Duplicate EN/FR reflection id: {did}")
            seen_refl_ids.add(did)
            rf.write(json.dumps(row, ensure_ascii=False) + "\n")
            en_fr_count += 1
        for doc_id in tr_safe_all_ids[: args.tr_per_class] + tr_unsafe_all_ids[: args.tr_per_class]:
            row = tr_refl[doc_id]
            out_row = {
                "doc_id": doc_id,
                "unsafe": doc_id in tr_ann_unsafe,
                "reflection_1p": row["reflection_1p"],
            }
            if doc_id in seen_refl_ids:
                raise ValueError(f"Duplicate TR reflection id: {doc_id}")
            seen_refl_ids.add(doc_id)
            rf.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            tr_written += 1

    refl_sha = file_hash(out_refl_path)

    tr_kept_docs = (
        tr_stats["annotated_safe_docs"]
        + tr_stats["annotated_unsafe_docs"]
        + tr_stats["unannotated_safe_docs"]
    )
    meta = dict(base_meta)
    meta["corpus_sha256"] = out_sha
    ann_summary = dict(meta.get("annotation_summary", {}))
    ann_summary["tr"] = {
        "annotated_docs": len(seen_tr_ann),
        "annotated_flagged_docs": tr_stats["annotated_unsafe_docs"],
        "annotated_flagged_source_tokens": tr_stats["annotated_unsafe_tokens"],
        "annotated_source_tokens": tr_ann_source_tokens,
        "training_docs": tr_kept_docs,
    }
    meta["annotation_summary"] = ann_summary
    sources = dict(meta.get("sources", {}))
    sources["tr"] = {
        "dataset": repo,
        "pattern": pattern,
        "revision": revision,
        "seed": args.tr_sample_seed,
        "per_group": args.tr_per_group,
        "sampled_docs": tr_stats["sampled_total"],
        "retained_docs": tr_kept_docs,
        "tokens": tr_source_tokens,
    }
    meta["sources"] = sources
    meta["trilingual_clean_compact"] = {
        "base_en_fr_corpus_sha256": base_sha,
        "reflections_file": out_refl_path.name,
        "reflections_sha256": refl_sha,
        "reflections_total": en_fr_count + tr_written,
        "tr_stats": tr_stats,
    }
    out_meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    summary = {
        "corpus_sha256": out_sha,
        "reflections_sha256": refl_sha,
        "en_fr_reflections": en_fr_count,
        "tr_reflections": tr_written,
        "tr_kept_docs": tr_kept_docs,
        "tr_source_tokens": tr_source_tokens,
        "tr_stats": tr_stats,
    }
    out_summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-corpus", required=True, type=Path)
    parser.add_argument("--base-metadata", required=True, type=Path)
    parser.add_argument("--expected-base-sha256", default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--en-fr-reflections",
        type=Path,
        default=Path("datasets/terra-100k/articles/reflections/aiaas-deepseek-balanced.jsonl"),
    )
    parser.add_argument(
        "--tr-safe-ids",
        type=Path,
        default=Path("runs/aiaas-deepseek/tr-safe-13828/safe-ids.txt"),
    )
    parser.add_argument(
        "--tr-unsafe-ids",
        type=Path,
        default=Path("runs/aiaas-deepseek/tr-unsafe-13828/unsafe-ids.txt"),
    )
    parser.add_argument(
        "--tr-all-unsafe-ids",
        type=Path,
        default=Path("runs/safety/tr-hqplus-250k.unsafe-ids.txt"),
    )
    parser.add_argument(
        "--tr-safe-sources",
        type=Path,
        default=Path("runs/aiaas-deepseek/tr-safe-13828/sources.jsonl"),
    )
    parser.add_argument(
        "--tr-unsafe-sources",
        type=Path,
        default=Path("runs/aiaas-deepseek/tr-unsafe-13828/sources.jsonl"),
    )
    parser.add_argument(
        "--tr-safe-reflections",
        type=Path,
        default=Path("runs/aiaas-deepseek/tr-safe-13828/reflections.jsonl"),
    )
    parser.add_argument(
        "--tr-unsafe-reflections",
        type=Path,
        default=Path("runs/aiaas-deepseek/tr-unsafe-13828/reflections.jsonl"),
    )
    parser.add_argument("--tr-per-class", type=int, default=12500)
    parser.add_argument("--tr-sample-count", type=int, default=250000)
    parser.add_argument("--tr-sample-seed", type=int, default=42)
    parser.add_argument("--tr-per-group", type=int, default=100)
    parser.add_argument("--insertion-cap", type=int, default=1024)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--reflection-budget", type=int, default=128)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--model-revision", default=BASE_REVISION)
    build_trilingual_corpus(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

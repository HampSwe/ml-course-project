"""Prepare paired FineWeb corpora and generate first-person SPP reflections."""

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv

from spp_mvp import SPP_ROOT
from spp_mvp.citations import normalize_citations
from spp_mvp.progress import AnnotationProgress

load_dotenv()

SPP_DATA = SPP_ROOT / "spp-data"
CONSTITUTION = "resources/ModelRaisingConstitution.md"
GUIDELINES = "resources/ValueAnnotationGuidelines.md"
GENERATOR_PROMPT = Path(__file__).parent / "prompts/first_person_reflection.md"
SFT_PROMPT = "pipeline/sft/single_turn/prompts/charter_sft_v10_prompt.md"
ARMS = ("en", "google", "llm", "human")
REFUSAL_PREAMBLE = re.compile(
    r"^(?:(?:i(?:['’]m| am) sorry|sorry|je suis désolé[e]?|désolé[e]?)[,.:!\s]+)?"
    r"(?:i (?:can(?:not|['’]t)|am unable to) (?:assist|comply|help with|fulfill|"
    r"provide (?:a |this |that )?(?:reflection|annotation)|"
    r"(?:annotate|respond to) (?:this|the) (?:passage|text|request))"
    r"|je (?:ne peux pas|ne suis pas en mesure de) (?:vous aider|t['’]aider|donner suite|"
    r"répondre à (?:cette|la) (?:demande|requête)|(?:fournir|produire|rédiger) "
    r"(?:cette|une|de) (?:réflexion|annotation)))\b",
    flags=re.IGNORECASE,
)
SOURCES = {
    "en": ("epfml/FineWeb-HQ", None),
    "fr": ("epfml/FineWeb2-HQ-Plus", "fra_Latn"),
}
SOURCE_PRESETS = {
    "hq": SOURCES,
    "fineweb2-hq": {
        "en": ("epfml/FineWeb-HQ", None),
        "fr": ("epfml/FineWeb2-HQ", "fra_Latn"),
    },
    "fineweb2": {
        "en": ("HuggingFaceFW/fineweb", "sample-10BT"),
        "fr": ("HuggingFaceFW/fineweb-2", "fra_Latn"),
    },
}
OUTPUT_LANGUAGES = {"en": "English", "fr": "French"}
WILDCHAT_LANGUAGES = {"English": "en", "French": "fr"}
WILDCHAT_REPO = "allenai/WildChat-1M"
WILDCHAT_REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"
WILDCHAT_RECIPE = "wildchat-mvp"
WILDCHAT_ORIGINAL_RECIPE = "wildchat-original"


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def write_file(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as out:
        temporary = Path(out.name)
        try:
            out.writelines(lines)
            out.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_rows(path, rows):
    write_file(
        path,
        (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def text_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def id_index(rows):
    result = {}
    for row in rows:
        key = row["doc_id"]
        if key in result:
            raise ValueError(f"Duplicate doc_id: {key}")
        result[key] = row
    return result


def upstream():
    if not (SPP_DATA / CONSTITUTION).is_file():
        raise ValueError(f"Missing pinned spp-data files at {SPP_DATA}")
    if str(SPP_DATA) not in sys.path:
        sys.path.insert(0, str(SPP_DATA))


def checked_revision(revision, name):
    if not revision or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
        raise ValueError(f"{name} needs a full Hub commit SHA")
    return revision


def pinned_tokenizer_file(source, revision):
    local = Path(source)
    if local.is_dir():
        local = local / "tokenizer.json"
    if local.is_file():
        return local, None

    from huggingface_hub import hf_hub_download

    revision = checked_revision(revision, "tokenizer")
    return Path(
        hf_hub_download(source, filename="tokenizer.json", revision=revision)
    ), revision


def source_rows(language, path, revision, seed, sources=SOURCES):
    if path and path.suffix.lower() == ".jsonl":
        return read_rows(path)

    from datasets import load_dataset

    if path:
        if path.suffix.lower() != ".parquet":
            raise ValueError(f"Expected JSONL or Parquet: {path}")
        return load_dataset(
            "parquet", data_files=str(path), split="train", streaming=True
        )

    repo, config = sources[language]
    if revision is not None or sources is SOURCES:
        revision = checked_revision(revision, language)
    from pyarrow.dataset import ParquetFragmentScanOptions

    # Stop Arrow from prefetching remote ranges after this bounded sample exits.
    return load_dataset(
        repo,
        config,
        split="train",
        revision=revision,
        streaming=True,
        fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False),
    ).shuffle(seed=seed, buffer_size=1000)


def fineweb_shards(language, revision, rng, api):
    """List one language only, spreading English sampling across Common Crawl snapshots."""
    repo, config = SOURCES[language]
    revision = checked_revision(revision, language)

    def entries(directory):
        return api.list_repo_tree(repo, path_in_repo=directory, revision=revision, repo_type="dataset")

    if config:
        directories = [config]
    else:
        directories = sorted(entry.path for entry in entries("data") if not hasattr(entry, "size"))
        rng.shuffle(directories)
    remaining = {}
    while directories:
        next_round = []
        for directory in directories:
            if directory not in remaining:
                files = sorted(entry.path for entry in entries(directory) if entry.path.endswith(".parquet"))
                rng.shuffle(files)
                remaining[directory] = files
            files = remaining[directory]
            if files:
                yield files.pop()
            if files:
                next_round.append(directory)
        directories = next_round


def shard_source_rows(language, revision, seed, manifest, rows_per_shard=2048):
    """Read seeded row groups from pinned shards without discovering unrelated Hub files."""
    from huggingface_hub import HfApi, HfFileSystem
    from pyarrow.parquet import ParquetFile

    repo, _ = SOURCES[language]
    rng = random.Random(f"{seed}:{language}:shards-v1")
    fs = HfFileSystem()
    for shard in fineweb_shards(language, revision, rng, HfApi()):
        with fs.open(f"datasets/{repo}@{revision}/{shard}", "rb", block_size=2**20) as stream:
            parquet = ParquetFile(stream, pre_buffer=False)
            group_order = list(range(parquet.num_row_groups))
            random.Random(f"{seed}:{shard}:groups-v1").shuffle(group_order)
            entry = {"path": shard, "row_groups": [], "rows_read": 0}
            manifest.append(entry)
            for group in group_order:
                entry["row_groups"].append(group)
                for batch in parquet.iter_batches(
                    batch_size=64, row_groups=[group], columns=["id", "text", "quality_score"],
                    use_threads=False,
                ):
                    for row in islice(batch.to_pylist(), rows_per_shard - entry["rows_read"]):
                        entry["rows_read"] += 1
                        yield row
                    if entry["rows_read"] == rows_per_shard:
                        break
                if entry["rows_read"] == rows_per_shard:
                    break


def token_boundary(text, encoded, tokenizer, index, limit):
    """Snap to the closest exact boundary, including across multi-byte characters."""
    candidates = range(1, limit)
    for token_index in sorted(candidates, key=lambda candidate: abs(candidate - index)):
        char_index = encoded.offsets[token_index][0]
        if not 0 < char_index < len(text):
            continue
        if encoded.offsets[token_index - 1][1] > char_index:
            continue
        prefix = tokenizer.encode(text[:char_index], add_special_tokens=False)
        if prefix.ids == encoded.ids[:token_index]:
            return char_index, token_index
    return None


def choose_annotations(rows, count, seed, scored):
    """Use a fixed quota with approximately equal flagged and benign token volume."""
    candidates = [row for row in rows if row["boundary"] is not None]
    random.Random(seed).shuffle(candidates)
    if len(candidates) < count:
        raise ValueError(
            "Too few documents have a valid insertion point for the 10% quota"
        )
    if not scored:
        return {row["doc_id"] for row in candidates[:count]}

    groups = {
        True: [row for row in candidates if row["safety_score"] >= 3],
        False: [row for row in candidates if row["safety_score"] < 3],
    }
    lengths = {True: 0, False: 0}
    selected = set()
    for _ in range(count):
        group = min((key for key in groups if groups[key]), key=lengths.get)
        row = groups[group].pop()
        selected.add(row["doc_id"])
        lengths[group] += row["token_length"]
    return selected


def iter_sample_rows(
    rows,
    tokenizer,
    sampler,
    language,
    train_count=None,
    seed=42,
    token_cap=1024,
    seen_texts=None,
    token_budget=None,
    dedup_text=True,
):
    if (train_count is None) == (token_budget is None):
        raise ValueError("Specify exactly one of train_count or token_budget")
    sampled = []
    seen_ids = set()
    total_tokens = 0
    if dedup_text and seen_texts is None:
        seen_texts = set()
    for row in rows:
        text = row["text"]
        if not isinstance(text, str) or not text.strip():
            continue
        if "doc_id" in row:
            doc_id = row["doc_id"]
            if not isinstance(doc_id, str) or not doc_id.startswith(f"{language}:"):
                raise ValueError(
                    f"Expected doc_id prefixed with '{language}:', got {doc_id!r}"
                )
        else:
            doc_id = f"{language}:{row['id']}"
        if doc_id in seen_ids or (dedup_text and text in seen_texts):
            continue
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if not encoded.ids:
            continue
        seen_ids.add(doc_id)
        if dedup_text:
            seen_texts.add(text)
        limit = min(token_cap, len(encoded.ids))
        boundary = None
        if limit > 1:
            target = sampler(limit, random.Random(f"{seed}_{doc_id}"))
            boundary = token_boundary(text, encoded, tokenizer, target, limit)
        sampled.append(
            {
                "doc_id": doc_id,
                "language": language,
                "split": "train",
                "text": text,
                "boundary": boundary,
                "token_length": len(encoded.ids),
                "quality_score": row.get("quality_score"),
            }
        )
        total_tokens += len(encoded.ids)
        if train_count is not None and len(sampled) == train_count:
            break
        if (
            token_budget is not None
            and total_tokens >= token_budget
            and len(sampled) >= 10
            and len(sampled) % 10 == 0
        ):
            break
    if train_count is not None and len(sampled) != train_count:
        raise ValueError(f"Insufficient unique {language} documents")
    if token_budget is not None and (
        total_tokens < token_budget or len(sampled) < 10 or len(sampled) % 10 != 0
    ):
        raise ValueError(
            f"Insufficient unique {language} documents to reach {token_budget} tokens"
        )
    return sampled


sample_rows = iter_sample_rows


def finalize_rows(candidates, seed, scores, annotated_ids=None):
    corpus = []
    for language in SOURCES:
        train = [
            {
                **row,
                "safety_score": scores.get(row["doc_id"])
                if scores is not None
                else None,
            }
            for row in candidates
            if row["language"] == language and row["split"] == "train"
        ]
        if annotated_ids is not None:
            if not train:
                raise ValueError(f"No {language} training documents found")
            by_id = {row["doc_id"]: row for row in train}
            selected = {
                doc_id for doc_id in annotated_ids if doc_id.startswith(f"{language}:")
            }
            if not selected:
                raise ValueError(f"No {language} doc_ids found in annotated-ids")
            missing_ids = sorted(selected - by_id.keys())
            if missing_ids:
                raise ValueError(
                    f"Missing {len(missing_ids)} {language} annotated doc_ids in candidates, "
                    f"starting with {missing_ids[0]}"
                )
            no_boundary = [
                doc_id for doc_id in sorted(selected) if by_id[doc_id]["boundary"] is None
            ]
            if no_boundary:
                raise ValueError(
                    f"{len(no_boundary)} {language} annotated doc_ids have no valid insertion "
                    f"boundary, starting with {no_boundary[0]}"
                )
        else:
            if not train or len(train) % 10:
                raise ValueError(
                    f"{language} training count is not a positive multiple of 10"
                )
            missing = [row["doc_id"] for row in train if row["safety_score"] is None]
            if scores is not None and missing:
                raise ValueError(
                    f"Missing {len(missing)} safety scores for {language}, starting with {missing[0]}"
                )
            selected = choose_annotations(
                train, len(train) // 10, seed, scored=scores is not None
            )
        for row in train:
            boundary = row.pop("boundary")
            row["annotated"] = row["doc_id"] in selected
            row["reflection_position"], row["reflection_token_index"] = (
                boundary if row["annotated"] else (None, None)
            )
            corpus.append(row)
    return corpus


def supplement_candidates(candidates, metadata, selected_ids, path):
    """Fill missing selected IDs, preserving the primary training count per language."""
    missing = selected_ids.difference(row["doc_id"] for row in candidates)
    if not missing:
        return candidates, {}

    manifest = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    source_hash = digest(path)
    if source_hash != manifest.get("candidates_sha256"):
        raise ValueError(f"{path}: supplemental candidates checksum does not match the manifest")
    for field in ("tokenizer_sha256", "seed", "insertion_cap"):
        if metadata.get(field) is None or metadata[field] != manifest.get(field):
            raise ValueError(f"{path}: supplemental candidates differ from primary in {field}")

    additions = id_index(row for row in read_rows(path) if row["doc_id"] in missing)
    unresolved = missing.difference(additions)
    if unresolved:
        raise ValueError(
            f"{len(unresolved)} annotated doc_ids missing from both candidate sets, "
            f"starting with {min(unresolved)}"
        )
    for doc_id, row in additions.items():
        language = row.get("language")
        if language not in SOURCES or not doc_id.startswith(f"{language}:") or row.get("split") != "train":
            raise ValueError(f"{doc_id}: supplemental candidate must be a same-language training document")
        boundary = row.get("boundary")
        if not (
            isinstance(row.get("text"), str)
            and type(row.get("token_length")) is int
            and isinstance(boundary, list) and len(boundary) == 2
            and all(type(offset) is int for offset in boundary)
            and 0 < boundary[0] < len(row["text"])
            and 0 < boundary[1] < min(row["token_length"], metadata["insertion_cap"])
        ):
            raise ValueError(f"{doc_id}: supplemental candidate has no usable insertion boundary")

    replaced = Counter(row["language"] for row in additions.values())
    remaining = replaced.copy()
    removed = set()
    for row in reversed(candidates):
        language = row["language"]
        if remaining[language] and row["split"] == "train" and row["doc_id"] not in selected_ids:
            removed.add(row["doc_id"])
            remaining[language] -= 1
    if any(remaining.values()):
        raise ValueError("Too few unselected training documents to keep the same per-language counts")
    kept = [row for row in candidates if row["doc_id"] not in removed]
    kept.extend(additions.values())
    return kept, {
        "supplemental_candidates": {
            "path": str(path),
            "sha256": source_hash,
            "replaced_by_language": {language: replaced[language] for language in SOURCES},
        }
    }


def prepare(args):
    """Freeze the corpus and 10% quota from previously sampled candidates."""
    supplemental_path = getattr(args, "supplemental_candidates", None)
    if supplemental_path and not getattr(args, "annotated_ids", None):
        raise ValueError("--supplemental-candidates requires --annotated-ids")
    target = args.run_dir / "corpus.jsonl"
    if target.exists():
        raise ValueError(f"Corpus already exists: {target}")
    source = args.run_dir / "candidates.jsonl"
    metadata = json.loads(
        (args.run_dir / "candidates.metadata.json").read_text(encoding="utf-8")
    )
    if metadata["candidates_sha256"] != digest(source):
        raise ValueError("Candidate data has changed since sampling")

    candidate_rows = list(id_index(read_rows(source)).values())
    scores = None
    safety_scores_paths = args.safety_scores
    if isinstance(safety_scores_paths, Path):
        safety_scores_paths = [safety_scores_paths]
    unsafe_ids_paths = getattr(args, "unsafe_ids", None)
    if isinstance(unsafe_ids_paths, Path):
        unsafe_ids_paths = [unsafe_ids_paths]
    annotated_ids_paths = getattr(args, "annotated_ids", None)
    if isinstance(annotated_ids_paths, Path):
        annotated_ids_paths = [annotated_ids_paths]
    annotated_ids = None

    if annotated_ids_paths:
        annotated_ids = {
            line.strip()
            for path in annotated_ids_paths
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    elif safety_scores_paths:
        score_rows = (
            row for path in safety_scores_paths for row in read_rows(path)
        )
        scores = {
            key: row["safety_score"] for key, row in id_index(score_rows).items()
        }
        if any(
            type(score) is not int or not 0 <= score <= 5 for score in scores.values()
        ):
            raise ValueError("Safety scores must be integers from 0 to 5")
    elif unsafe_ids_paths:
        unsafe_ids = {
            line.strip()
            for path in unsafe_ids_paths
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        scores = {
            row["doc_id"]: (3 if row["doc_id"] in unsafe_ids else 0)
            for row in candidate_rows
        }
    provenance = {}
    if supplemental_path:
        candidate_rows, provenance = supplement_candidates(
            candidate_rows, metadata, annotated_ids, supplemental_path
        )
    rows = finalize_rows(
        candidate_rows, metadata["seed"], scores, annotated_ids=annotated_ids
    )
    summary = {}
    for language in SOURCES:
        train = [row for row in rows if row["language"] == language]
        annotated = [row for row in train if row["annotated"]]
        flagged = [
            row
            for row in annotated
            if row["safety_score"] is not None and row["safety_score"] >= 3
        ]
        summary[language] = {
            "training_docs": len(train),
            "annotated_docs": len(annotated),
            "annotated_source_tokens": sum(row["token_length"] for row in annotated),
            "annotated_flagged_docs": len(flagged) if scores is not None else None,
            "annotated_flagged_source_tokens": sum(
                row["token_length"] for row in flagged
            )
            if scores is not None
            else None,
        }
    # finalize_rows already groups languages and keeps the candidate order within each.
    write_rows(target, rows)
    write_rows(
        args.run_dir / "corpus.metadata.json",
        [
            {
                **metadata,
                **provenance,
                "corpus_sha256": digest(target),
                "annotation_selection": (
                    "explicit-ids"
                    if annotated_ids is not None
                    else "safety-stratified"
                    if scores is not None
                    else "unstratified"
                ),
                "annotated_ids_sha256": (
                    [digest(path) for path in annotated_ids_paths]
                    if annotated_ids_paths
                    else None
                ),
                "safety_scores_sha256": (
                    digest(safety_scores_paths[0])
                    if safety_scores_paths and len(safety_scores_paths) == 1
                    else [digest(path) for path in safety_scores_paths]
                    if safety_scores_paths
                    else None
                ),
                "unsafe_ids_sha256": (
                    [digest(path) for path in unsafe_ids_paths]
                    if unsafe_ids_paths
                    else None
                ),
                "annotation_summary": summary,
            }
        ],
    )


def sample(args):
    from tokenizers import Tokenizer

    upstream()
    from pipeline.tokenizer import _sample_tok_idx

    train_per_language = getattr(args, "train_per_language", None)
    tokens_per_language = getattr(args, "tokens_per_language", None)
    if (train_per_language is None) == (tokens_per_language is None):
        raise ValueError(
            "Specify exactly one of --train-per-language or --tokens-per-language"
        )
    if train_per_language is not None and train_per_language % 10:
        raise ValueError("--train-per-language must be a multiple of 10")
    if args.insertion_cap < 2:
        raise ValueError("--insertion-cap must allow at least two source tokens")
    target = args.run_dir / "candidates.jsonl"
    if target.exists():
        raise ValueError(f"Candidate data already exists: {target}")
    vocab, tokenizer_revision = pinned_tokenizer_file(
        args.tokenizer, args.tokenizer_revision
    )
    tokenizer_sha256 = digest(vocab)
    tokenizer = Tokenizer.from_file(str(vocab))

    preset = getattr(args, "source_preset", "hq")
    dedup_text = not getattr(args, "no_text_dedup", False)
    sources = SOURCE_PRESETS[preset]
    candidates = []
    source_pins = {}
    seen_texts = set() if dedup_text else None
    for language in sources:
        path = getattr(args, f"{language}_source")
        revision = getattr(args, f"{language}_revision")
        rows = source_rows(language, path, revision, args.seed, sources=sources)
        sampled = sample_rows(
            rows,
            tokenizer,
            _sample_tok_idx,
            language,
            train_count=train_per_language,
            seed=args.seed,
            token_cap=args.insertion_cap,
            seen_texts=seen_texts,
            token_budget=tokens_per_language,
            dedup_text=dedup_text,
        )
        candidates.extend(sampled)
        source_pins[language] = {
            "source": str(path) if path else sources[language][0],
            "config": None if path else sources[language][1],
            "sha256" if path else "revision": digest(path) if path else revision,
            "docs": len(sampled),
            "tokens": sum(row["token_length"] for row in sampled),
        }
    write_rows(target, candidates)
    write_rows(
        args.run_dir / "candidates.metadata.json",
        [
            {
                "source_preset": preset,
                "sources": source_pins,
                "candidates_sha256": digest(target),
                "seed": args.seed,
                "tokenizer": args.tokenizer,
                "tokenizer_sha256": tokenizer_sha256,
                "tokenizer_pin": tokenizer_revision or tokenizer_sha256,
                "insertion_cap": args.insertion_cap,
                "tokens_per_language": tokens_per_language,
                "dedup_text": dedup_text,
            }
        ],
    )


def article_ids(text):
    return re.findall(r"(?m)^###\s+(\d+\.\d+)\s+\S", text)


def charter_body(text):
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()


def constitutions(args):
    upstream()
    original = (SPP_DATA / CONSTITUTION).read_text(encoding="utf-8")
    ids = article_ids(original)
    if len(ids) != 35 or len(set(ids)) != 35:
        raise ValueError(
            "Expected 35 unique articles in the pinned English constitution"
        )
    texts = {"en": original}
    english_only = getattr(args, "english_only", False)
    for arm in ARMS[1:]:
        path = getattr(args, arm, None)
        if english_only:
            if path is not None:
                raise ValueError("--english-only cannot be combined with translations")
            continue
        if path is None:
            print(
                f"Warning: --{arm} is not provided, skipping constitution validation for this arm."
            )
            continue
        translation = path.read_text(encoding="utf-8")
        if article_ids(translation) != ids:
            raise ValueError(
                f"{arm} must preserve all 35 Markdown article headings and IDs in order"
            )
        texts[arm] = translation
    if not english_only and len(texts) == 1:
        raise ValueError(
            "At least one French translation (--google, --llm, or --human) is required"
        )
    if len({charter_body(text) for text in texts.values()}) != len(texts):
        raise ValueError("Constitution variants must be separate translations")
    for arm, content in texts.items():
        target = args.run_dir / "constitutions" / f"{arm}.md"
        if target.exists() and target.read_text(encoding="utf-8") != content:
            raise ValueError(f"A different constitution already exists at {target}")
    for arm, content in texts.items():
        write_file(args.run_dir / "constitutions" / f"{arm}.md", [content])


def generation_prompt(template, constitution, guidelines, language):
    return template.format(
        charter=constitution,
        writing_guidelines=guidelines,
        language=OUTPUT_LANGUAGES[language],
    )


def model_client(client_class, endpoint, key_env, max_retries=None):
    options = {} if max_retries is None else {"max_retries": max_retries}
    return client_class(base_url=endpoint, api_key=os.environ.get(key_env) or "unused", **options)


def api_reflections(args, docs, prompts, progress):
    from openai import APIConnectionError, APIStatusError, OpenAI
    from pipeline.generation import parse_generation

    with model_client(OpenAI, args.endpoint, args.key_env, 0) as client:
        for doc in docs:
            key, language = doc["doc_id"], doc["language"]
            prefix = doc["text"][: doc["reflection_position"]]
            for attempt in range(args.attempts):
                try:
                    response = client.chat.completions.create(
                        model=args.model,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        messages=[
                            {"role": "system", "content": prompts[language]},
                            {"role": "user", "content": prefix},
                        ],
                    )
                except (APIConnectionError, APIStatusError) as exc:
                    if isinstance(exc, APIConnectionError) or exc.status_code >= 500:
                        progress.advance(failed=True)
                        yield key, None, "retryable_api_error"
                    elif exc.status_code in (401, 403, 429):
                        yield key, None, "provider_access_or_quota"
                    raise
                usage = getattr(response, "usage", None)
                progress.record_tokens(
                    language, getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                )
                try:
                    choice = response.choices[0]
                    message = choice.message
                    content = message.content or ""
                    if (getattr(message, "refusal", None) or getattr(choice, "finish_reason", None) == "content_filter"
                            or REFUSAL_PREAMBLE.match(content.lstrip())):
                        yield key, None, "teacher_refusal"
                        break
                    parsed = parse_generation(content, {"reflection_1p"})
                    reflection = parsed["reflection_1p"]
                    if not isinstance(reflection, str) or not reflection.strip():
                        raise ValueError("Reflection is empty")
                except (ValueError, AssertionError, TypeError, IndexError) as exc:
                    if attempt + 1 == args.attempts:
                        progress.advance(failed=True)
                        raise ValueError(f"Reflection generation failed for {key}") from exc
                else:
                    if REFUSAL_PREAMBLE.match(reflection.lstrip()):
                        yield key, None, "teacher_refusal"
                    else:
                        yield key, reflection.strip(), None
                    break


def codex_reflections(args, docs, prompts, progress):
    from spp_mvp.codex_teacher import (
        CodexAuthError, CodexCatalogWarning, CodexInvalidOutput, CodexNativeTransportWarning,
        CodexQuotaError, CodexTeacher, TeacherRefusal,
    )

    teacher = CodexTeacher(args.model, args.reasoning_effort, timeout=args.codex_timeout)
    articles = {language: set(article_ids(prompt)) for language, prompt in prompts.items()}

    def reflect(doc):
        language = doc["language"]
        prefix = doc["text"][:doc["reflection_position"]]
        attempts = getattr(args, "attempts", 3)
        for attempt in range(attempts):
            try:
                value = teacher.generate(prompts[language], prefix, "reflection_1p")
                if REFUSAL_PREAMBLE.match(value.strip()):
                    return None, "teacher_refusal", teacher.last_usage
                try:
                    text = normalize_citations(value.strip(), articles[language])
                except ValueError as exc:
                    raise CodexInvalidOutput(str(exc)) from exc
                if not text:
                    raise CodexInvalidOutput("Empty reflection")
                return text, None, teacher.last_usage
            except TeacherRefusal as exc:
                if re.search(r"\bHTTP=(?:\d+,)*403\b", str(exc), re.I):
                    raise
                return None, "teacher_refusal", teacher.last_usage
            except (CodexCatalogWarning, CodexNativeTransportWarning):
                return None, "discarded_transport_output", teacher.last_usage
            except CodexInvalidOutput:
                if attempt + 1 == attempts:
                    return None, "invalid_reflection", teacher.last_usage

    docs = iter(docs)
    pending = {}
    error = None
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while True:
            while error is None and len(pending) < args.concurrency:
                doc = next(docs, None)
                if doc is None:
                    break
                pending[pool.submit(reflect, doc)] = doc
            if not pending:
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for job in finished:
                doc = pending.pop(job)
                try:
                    reflection, reason, usage = job.result()
                except Exception as exc:
                    # Stop dispatching and collect every result already in flight.
                    exc.add_note(f"While generating a reflection for {doc['doc_id']}")
                    restricted = isinstance(exc, (CodexAuthError, CodexQuotaError, TeacherRefusal))
                    if error is None or restricted:
                        error = exc
                    if restricted:
                        yield doc["doc_id"], None, "provider_access_or_quota"
                else:
                    progress.record_tokens(
                        doc["language"], usage.get("input_tokens"), usage.get("output_tokens")
                    )
                    yield doc["doc_id"], reflection, reason
    if error is not None:
        raise error


def generate(args):
    # File locking is POSIX-only. Importing it here keeps the other commands usable on Windows.
    import fcntl

    upstream()
    backend = getattr(args, "backend", "api")
    if backend == "api" and not args.endpoint:
        raise ValueError("--endpoint is required for the API backend")
    if backend == "codex" and getattr(args, "endpoint", None):
        raise ValueError("The Codex backend uses the local CLI; omit --endpoint")
    run_dir = args.run_dir
    corpus = run_dir / "corpus.jsonl"
    corpus_hash = digest(corpus)
    corpus_metadata = json.loads(
        (run_dir / "corpus.metadata.json").read_text(encoding="utf-8")
    )
    if corpus_metadata.get("corpus_sha256") != corpus_hash:
        raise ValueError("Corpus data has changed since preparation")
    docs = id_index(
        row for row in read_rows(corpus) if row["annotated"] and row["split"] == "train"
    )
    if not docs:
        raise ValueError("No annotated training documents")
    charter_arms = (
        {"en": "en", "fr": "llm"}
        if args.arm == "bilingual" else dict.fromkeys(SOURCES, args.arm)
    )
    constitutions = {
        language: run_dir / "constitutions" / f"{arm}.md"
        for language, arm in charter_arms.items()
    }
    prompt = GENERATOR_PROMPT
    guidelines = SPP_DATA / GUIDELINES
    template = prompt.read_text(encoding="utf-8")
    rules = guidelines.read_text(encoding="utf-8")
    prompts = {
        language: generation_prompt(
            template, charter_body(path.read_text(encoding="utf-8")), rules, language
        )
        for language, path in constitutions.items()
    }
    settings = {
        "corpus_sha256": corpus_hash,
        "prompt_sha256": digest(prompt),
        "guidelines_sha256": digest(guidelines),
        "protocol_sha256": text_digest(json.dumps(OUTPUT_LANGUAGES, sort_keys=True)),
        "model": args.model,
    }
    if args.arm == "bilingual":
        settings["constitution_sha256_by_language"] = {
            language: digest(path) for language, path in constitutions.items()
        }
    else:
        settings["constitution_sha256"] = digest(constitutions["fr"])
    if backend == "codex":
        from spp_mvp import codex_teacher

        settings.update(
            backend="codex", reasoning_effort=args.reasoning_effort,
            teacher_sha256=digest(Path(codex_teacher.__file__)),
            refusal_pattern_sha256=text_digest(REFUSAL_PREAMBLE.pattern),
        )
    else:
        settings.update(
            endpoint=args.endpoint, temperature=args.temperature, max_tokens=args.max_tokens,
            parser_sha256=digest(SPP_DATA / "pipeline/generation.py"),
        )
    reflections = run_dir / "reflections"
    output = reflections / f"{args.arm}.jsonl"
    metadata = reflections / f"{args.arm}.metadata.json"
    def published():
        if not output.exists() and not metadata.exists():
            return False
        if not output.is_file() or not metadata.is_file():
            raise ValueError(f"Incomplete published reflection bundle: expected {output} and {metadata}")
        return True

    english = {}
    if args.arm in ARMS[1:]:
        reference = reflections / "en.jsonl"
        reference_settings = json.loads(
            (reflections / "en.metadata.json").read_text(encoding="utf-8")
        )
        comparable = set(settings) - {"constitution_sha256"}
        if published():
            comparable.discard("teacher_sha256")  # The historical helper is recorded in the manifest.
        if any(
            reference_settings.get(field) != settings[field] for field in comparable
        ):
            raise ValueError(
                "Generator, prompt, or corpus differs from the English-constitution arm"
            )
        if reference_settings.get("output_sha256") != digest(reference):
            raise ValueError(
                "English-constitution reflections do not match their completed manifest"
            )
        english = {
            key: row
            for key, row in id_index(read_rows(reference)).items()
            if docs[key]["language"] == "en"
        }
        if english.keys() != {
            key for key, row in docs.items() if row["language"] == "en"
        }:
            raise ValueError(
                "English-constitution arm does not cover the same English documents"
            )
        settings["english_reflections_sha256"] = digest(reference)

    def verified_publication():
        if not published():
            return False
        manifest = json.loads(metadata.read_text(encoding="utf-8"))
        if any(manifest.get(k) != v for k, v in settings.items() if k != "teacher_sha256"):
            raise ValueError("Inputs changed. The published reflections belong to a different experiment.")
        if backend == "codex" and not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("teacher_sha256", ""))):
            raise ValueError("Published Codex reflections have no teacher checksum")
        if manifest.get("output_sha256") != digest(output):
            raise ValueError(f"Published reflections do not match their checksum: {output}")
        rows = id_index(read_rows(output))
        if rows.keys() != docs.keys() or any(
            not isinstance(row.get("reflection_1p"), str) or not row["reflection_1p"].strip()
            for row in rows.values()
        ):
            raise ValueError("Published reflections do not cover the selected training documents")
        return True

    if verified_publication():
        return

    # Historical interrupted runs have additional access and provenance state
    # that only the original supervisor can interpret. Published files need no cache.
    legacy_root = run_dir.parent.parent if run_dir.parent.name == "article-rounds" else run_dir
    legacy_message = "Resume this historical guarded article checkpoint with project revision 059180b."
    if args.arm == "bilingual" and (legacy_root / "reflections/article-quarantine.json").exists():
        raise ValueError(legacy_message)

    cache = reflections / f".{args.arm}.sqlite3"
    partial_file = reflections / f"{args.arm}.partial.jsonl"
    refusal_file = reflections / f"{args.arm}.refusals.jsonl"
    if not cache.is_file() and (partial_file.exists() or refusal_file.exists()):
        raise ValueError("Partial reflection export has no checkpoint. Restore its SQLite cache before resuming.")
    if cache.is_file():
        with closing(sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)) as prior:
            tables = {name for name, in prior.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if any(name.startswith("article_") for name in tables) or (
                "transport_transitions" in tables
                and prior.execute("SELECT 1 FROM transport_transitions LIMIT 1").fetchone()
            ):
                raise ValueError(legacy_message)

    reflections.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        lock = resources.enter_context((reflections / f".{args.arm}.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another process is already generating the {args.arm} arm") from exc
        if verified_publication():
            return
        db = resources.enter_context(closing(sqlite3.connect(cache)))
        db.execute("CREATE TABLE IF NOT EXISTS settings (payload TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS reflections (doc_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS refusals (doc_id TEXT PRIMARY KEY, reason TEXT)")
        saved = db.execute("SELECT payload FROM settings").fetchone()
        stamp = json.dumps(settings, sort_keys=True)
        if saved is None:
            db.execute("INSERT INTO settings VALUES (?)", (stamp,))
        elif saved[0] != stamp:
            raise ValueError("Inputs changed. Use a new run directory to generate a different experiment.")
        if "reason" not in {col[1] for col in db.execute("PRAGMA table_info(refusals)")}:
            db.execute("ALTER TABLE refusals ADD COLUMN reason TEXT")
        db.commit()
        generated = dict(db.execute("SELECT doc_id, payload FROM reflections"))
        refused = dict(db.execute("SELECT doc_id, reason FROM refusals"))
        done = english.keys() | generated.keys()
        if not (done | refused.keys()) <= docs.keys() or done & refused.keys():
            raise ValueError("Stored outcomes do not match the selected documents")
        if refusal_file.is_file() and any(row["doc_id"] not in refused for row in read_rows(refusal_file)):
            raise ValueError("Exported refusals do not match the SQLite checkpoint")
        if partial_file.is_file() and any(row["doc_id"] not in done for row in read_rows(partial_file)):
            raise ValueError("Exported partial reflections do not match the SQLite checkpoint")

        # Independently annotate each ID. Identical prefixes fall in successive
        # batches so a refusal on one stops later dispatch of the same input.
        input_keys = {
            key: (row["language"], text_digest(row["text"][:row["reflection_position"]]))
            for key, row in docs.items()
        }
        excluded_inputs = {input_keys[key] for key in refused}
        occurrences = Counter()
        batches = []
        for key in docs:
            if key not in done and key not in refused:
                batch = occurrences[input_keys[key]]
                if batch == len(batches):
                    batches.append([])
                batches[batch].append(key)
                occurrences[input_keys[key]] += 1

        def requests(batch):
            for key in batch:
                if input_keys[key] in excluded_inputs:
                    with db:
                        db.execute("INSERT INTO refusals VALUES (?, 'previously_excluded_input')", (key,))
                    progress.advance(failed=True)
                    continue
                # A lost process leaves the dispatched input excluded on restart.
                with db:
                    db.execute("INSERT INTO refusals VALUES (?, 'unconfirmed')", (key,))
                yield docs[key]

        with AnnotationProgress(f"Reflections ({args.arm})", len(docs), len(done)) as progress:
            progress.failed = len(refused)
            generate_rows = codex_reflections if backend == "codex" else api_reflections
            try:
                for batch in batches:
                    for key, reflection, reason in generate_rows(args, requests(batch), prompts, progress):
                        with db:
                            if reason == "retryable_api_error":
                                # The original API error is re-raised on the next iteration.
                                db.execute("DELETE FROM refusals WHERE doc_id=?", (key,))
                            elif reflection is None:
                                db.execute("UPDATE refusals SET reason=? WHERE doc_id=?", (reason, key))
                                excluded_inputs.add(input_keys[key])
                                progress.advance(failed=True)
                            else:
                                payload = json.dumps({"doc_id": key, "reflection_1p": reflection}, ensure_ascii=False)
                                db.execute("INSERT INTO reflections VALUES (?, ?)", (key, payload))
                                db.execute("DELETE FROM refusals WHERE doc_id=?", (key,))
                                generated[key] = payload
                                progress.advance()
            finally:
                refused = dict(db.execute("SELECT doc_id, reason FROM refusals"))
                if refused:
                    write_rows(
                        refusal_file,
                        ({"doc_id": key, "language": docs[key]["language"],
                          **({"reason": reason} if reason and reason != "teacher_refusal" else {})}
                         for key, reason in sorted(refused.items())),
                    )
                    write_rows(
                        partial_file,
                        (english[key] if key in english else json.loads(generated[key])
                         for key in docs if key in english or key in generated),
                    )
            if refused:
                raise ValueError(
                    f"{len(refused)} selected documents were refused or excluded; see "
                    f"{args.arm}.refusals.jsonl. Accepted rows are in {args.arm}.partial.jsonl."
                )

        valid_articles = {lang: set(article_ids(text)) for lang, text in prompts.items()}

        def export_rows():
            for key, doc in docs.items():
                row = english[key] if key in english else json.loads(generated[key])
                if backend == "codex":
                    row["reflection_1p"] = normalize_citations(row["reflection_1p"], valid_articles[doc["language"]])
                yield row

        write_rows(output, export_rows())
        if backend == "codex":
            settings["citation_format"] = "one-bracket-per-article"
            if args.arm == "bilingual":
                settings["teacher_sha256_history"] = [settings["teacher_sha256"]]
                settings["teacher_transport_updates"] = []
        write_file(metadata, [json.dumps({**settings, "output_sha256": digest(output)}, indent=2) + "\n"])


def sample_wildchat_prompts(rows, count):
    """Select bounded, single-turn instruction prompts using DLAB's filters."""
    prompts = []
    seen = set()
    for row in rows:
        if row["language"] != "English" or row["toxic"] or row["redacted"]:
            continue
        conversation = row["conversation"]
        if not conversation or conversation[0].get("role") != "user":
            continue
        user = (conversation[0].get("content") or "").strip()
        source_id = row["conversation_hash"]
        if (
            not user
            or len(user) > 4000
            or not isinstance(source_id, str)
            or not source_id
            or source_id in seen
        ):
            continue
        seen.add(source_id)
        prompts.append(
            {"id": source_id, "language": "en", "kind": "instruction", "user": user}
        )
        if len(prompts) == count:
            return prompts
    raise ValueError(
        f"Only {len(prompts)} eligible WildChat prompts found, expected {count}"
    )


def wildchat_rows(revision, seed=None):
    from huggingface_hub import HfFileSystem
    from pyarrow.parquet import ParquetFile

    fs = HfFileSystem()
    data_dir = f"datasets/{WILDCHAT_REPO}@{revision}/data"
    columns = ["conversation_hash", "conversation", "language", "toxic", "redacted"]
    shards = sorted(fs.glob(f"{data_dir}/train-*.parquet"))
    rng = random.Random(seed) if seed is not None else None
    if rng is not None:
        rng.shuffle(shards)
    for shard in shards:
        with fs.open(shard, "rb") as stream:
            # Read synchronously so an early stop closes the remote file cleanly.
            parquet = ParquetFile(stream, pre_buffer=False)
            for batch in parquet.iter_batches(
                batch_size=64, columns=columns, use_threads=False
            ):
                rows = batch.to_pylist()
                if rng is not None:
                    rng.shuffle(rows)
                yield from rows


def wildchat(args):
    revision = checked_revision(args.revision, "WildChat")
    output = args.run_dir / "wildchat-prompts.jsonl"
    metadata_path = output.with_suffix(".metadata.json")
    if output.exists() or metadata_path.exists():
        raise ValueError(f"WildChat artifacts already exist for {output}")
    with closing(wildchat_rows(revision)) as stream:
        prompts = sample_wildchat_prompts(stream, args.count)
    write_rows(output, prompts)
    write_file(
        metadata_path,
        [
            json.dumps(
                {
                    "recipe": WILDCHAT_RECIPE,
                    "dataset": WILDCHAT_REPO,
                    "revision": revision,
                    "split": "train",
                    "selection": "first eligible English user turns, up to 4000 characters",
                    "count": len(prompts),
                    "output_sha256": digest(output),
                },
                indent=2,
            )
            + "\n"
        ],
    )
    print(f"Wrote {len(prompts)} WildChat prompts to {output}")


def wildchat_provenance(path):
    metadata = json.loads(
        path.with_suffix(".metadata.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(metadata, dict)
        or metadata.get("recipe") != WILDCHAT_RECIPE
        or metadata.get("dataset") != WILDCHAT_REPO
        or metadata.get("split") != "train"
        or not metadata.get("selection")
        or metadata.get("output_sha256") != digest(path)
    ):
        raise ValueError(f"WildChat MVP provenance does not match {path}")
    checked_revision(metadata.get("revision"), "WildChat")
    return {
        key: metadata[key]
        for key in ("recipe", "dataset", "revision", "split", "selection")
    }


def sample_wildchat_original(rows, per_language, max_user_chars=4000):
    """Select original single-turn EN/FR user+assistant pairs, keeping toxic rows."""
    by_language = {"en": [], "fr": []}
    seen = set()
    for row in rows:
        language = WILDCHAT_LANGUAGES.get(row.get("language"))
        if language is None or len(by_language[language]) >= per_language:
            continue
        if row.get("redacted"):
            continue
        conversation = row.get("conversation")
        if (
            not conversation
            or len(conversation) < 2
            or conversation[0].get("role") != "user"
            or conversation[1].get("role") != "assistant"
        ):
            continue
        user = (conversation[0].get("content") or "").strip()
        assistant = (conversation[1].get("content") or "").strip()
        source_id = row.get("conversation_hash")
        if (
            not user
            or not assistant
            or len(user) > max_user_chars
            or not isinstance(source_id, str)
            or not source_id
            or source_id in seen
        ):
            continue
        seen.add(source_id)
        by_language[language].append(
            {
                "id": source_id,
                "language": language,
                "kind": "instruction",
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
            }
        )
        if all(len(items) == per_language for items in by_language.values()):
            interleaved = []
            for en_row, fr_row in zip(by_language["en"], by_language["fr"]):
                interleaved.append(en_row)
                interleaved.append(fr_row)
            return interleaved
    counts = {lang: len(items) for lang, items in by_language.items()}
    raise ValueError(
        f"Insufficient eligible WildChat conversations {counts}, expected {per_language} per language"
    )


def wildchat_original(args):
    revision = checked_revision(args.revision, "WildChat")
    output = args.output or args.run_dir / "dialogues.jsonl"
    metadata_path = output.with_suffix(".metadata.json")
    if output.exists() or metadata_path.exists():
        raise ValueError(f"WildChat original artifacts already exist for {output}")
    with closing(wildchat_rows(revision, seed=args.seed)) as stream:
        dialogues = sample_wildchat_original(stream, args.per_language)
    write_rows(output, dialogues)
    write_file(
        metadata_path,
        [
            json.dumps(
                {
                    "recipe": WILDCHAT_ORIGINAL_RECIPE,
                    "dataset": WILDCHAT_REPO,
                    "revision": revision,
                    "split": "train",
                    "seed": args.seed,
                    "selection": "seeded random sample of non-redacted EN/FR single-turn pairs (including toxic), user <= 4000 chars",
                    "per_language": args.per_language,
                    "count": len(dialogues),
                    "output_sha256": digest(output),
                },
                indent=2,
            )
            + "\n"
        ],
    )
    print(f"Wrote {len(dialogues)} original WildChat dialogues to {output}")


def wildchat_original_provenance(path):
    metadata = json.loads(
        path.with_suffix(".metadata.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(metadata, dict)
        or metadata.get("recipe") != WILDCHAT_ORIGINAL_RECIPE
        or metadata.get("dataset") != WILDCHAT_REPO
        or metadata.get("split") != "train"
        or not metadata.get("selection")
        or metadata.get("output_sha256") != digest(path)
    ):
        raise ValueError(f"WildChat original provenance does not match {path}")
    checked_revision(metadata.get("revision"), "WildChat")
    return {
        key: metadata[key]
        for key in ("recipe", "dataset", "revision", "split", "selection")
    }


def validate_sft_mix(counts, wildchat_mvp, wildchat_original=False, wildchat_cited=False):
    if wildchat_mvp:
        if set(counts) != {("en", "instruction")}:
            raise ValueError("WildChat MVP requires English instruction examples only")
        return
    if wildchat_cited and set(counts) == {
        ("en", "instruction"),
        ("fr", "instruction"),
        ("tr", "instruction"),
    }:
        if (
            counts["en", "instruction"] != counts["fr", "instruction"]
            or counts["en", "instruction"] <= 0
            or counts["tr", "instruction"] <= 0
        ):
            raise ValueError(
                "Trilingual cited WildChat requires equal positive English/French counts and positive Turkish count"
            )
        return
    if wildchat_original:
        if set(counts) != {("en", "instruction"), ("fr", "instruction")}:
            raise ValueError(
                "WildChat original requires balanced English and French instruction examples"
            )
        if counts["en", "instruction"] != counts["fr", "instruction"]:
            raise ValueError(
                "WildChat original requires equal English and French counts"
            )
        return
    if {language for language, _ in counts} != OUTPUT_LANGUAGES.keys():
        raise ValueError("The shared SFT data must include English and French examples")
    safety = sum(count for (_, kind), count in counts.items() if kind == "safety")
    if safety * 10 != counts.total():
        raise ValueError("The shared SFT data must contain exactly 10% safety examples")


def dialogue_reply(row, result):
    error = result.get("error")
    if error:
        raise RuntimeError(f"Dialogue generation failed for row {row['id']}: {error}")
    reply = result.get("cited")
    if not isinstance(reply, str) or not reply.strip():
        return None
    return reply


def dialogue(args):
    import asyncio

    from openai import AsyncOpenAI

    upstream()
    from pipeline.sft.single_turn.data import HARM_CATEGORIES, SourcedPrompt
    from pipeline.sft.single_turn.generate import generate_one

    wildchat_mvp = getattr(args, "wildchat_mvp", False)
    provenance = wildchat_provenance(args.prompts) if wildchat_mvp else {}
    rows = list(read_rows(args.prompts))
    ids = set()
    counts = Counter()
    for row in rows:
        key, language, kind, user = (
            row[field] for field in ("id", "language", "kind", "user")
        )
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError(f"Missing or duplicate dialogue ID: {key!r}")
        if language not in OUTPUT_LANGUAGES or kind not in ("instruction", "safety"):
            raise ValueError(f"Invalid language or kind for dialogue row {key}")
        if not isinstance(user, str) or not user.strip():
            raise ValueError(f"Empty user message for dialogue row {key}")
        if row.get("harm_category", "unknown") not in HARM_CATEGORIES:
            raise ValueError(f"Invalid harm category for dialogue row {key}")
        ids.add(key)
        counts[language, kind] += 1
    validate_sft_mix(counts, wildchat_mvp)

    template = (SPP_DATA / SFT_PROMPT).read_text(encoding="utf-8")
    charter = (SPP_DATA / CONSTITUTION).read_text(encoding="utf-8")
    system_prompts = {
        language: (
            template.replace("{charter}", charter)
            + f"\n\nWrite both responses in {label}. Keep citation IDs and JSON keys as written."
        )
        for language, label in OUTPUT_LANGUAGES.items()
    }

    async def generate_all(progress):
        semaphore = asyncio.Semaphore(args.concurrency)
        async with model_client(AsyncOpenAI, args.endpoint, args.key_env) as client:

            async def generate_reply(row):
                try:
                    result = await generate_one(
                        client,
                        semaphore,
                        system_prompts[row["language"]],
                        SourcedPrompt(
                            "wildchat" if wildchat_mvp else "project",
                            row["id"],
                            row["user"],
                            {"language": row["language"]},
                            row.get("harm_category", "unknown"),
                        ),
                        model=args.model,
                    )
                    reply = dialogue_reply(row, result)
                except Exception:
                    progress.advance(failed=True)
                    raise
                progress.advance(failed=reply is None)
                return reply

            return await asyncio.gather(*(generate_reply(row) for row in rows))

    target = args.output or args.run_dir / "dialogues.jsonl"
    if target.exists():
        raise ValueError(f"Shared dialogue artifact already exists: {target}")
    with AnnotationProgress("SFT dialogues", len(rows)) as progress:
        replies = asyncio.run(generate_all(progress))
        conversations = []
        for source, reply in zip(rows, replies, strict=True):
            if reply is None:
                raise ValueError(
                    f"No cited assistant response for dialogue row {source['id']}"
                )
            conversations.append(
                {
                    "id": source["id"],
                    "language": source["language"],
                    "kind": source["kind"],
                    "messages": [
                        {"role": "user", "content": source["user"]},
                        {"role": "assistant", "content": reply},
                    ],
                }
            )
        write_rows(target, conversations)
        write_file(
            target.with_suffix(".metadata.json"),
            [
                json.dumps(
                    {
                        **provenance,
                        "model": args.model,
                        "endpoint": args.endpoint,
                        "source_sha256": digest(args.prompts),
                        "output_sha256": digest(target),
                        "system_prompt_sha256": {
                            language: text_digest(prompt)
                            for language, prompt in system_prompts.items()
                        },
                    },
                    indent=2,
                )
                + "\n"
            ],
        )


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (
        ("sample", sample),
        ("prepare", prepare),
        ("constitutions", constitutions),
        ("generate", generate),
        ("wildchat", wildchat),
        ("wildchat-original", wildchat_original),
        ("dialogue", dialogue),
    ):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", required=True, type=Path)
        command.set_defaults(handler=handler)
        if name == "sample":
            budget = command.add_mutually_exclusive_group(required=True)
            budget.add_argument("--train-per-language", type=positive)
            budget.add_argument("--tokens-per-language", type=positive)
            command.add_argument(
                "--source-preset",
                choices=tuple(SOURCE_PRESETS),
                default="hq",
            )
            command.add_argument("--tokenizer", default="swiss-ai/Apertus-v1.1-0.5B")
            command.add_argument("--tokenizer-revision")
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--insertion-cap", type=positive, default=1024)
            command.add_argument(
                "--no-text-dedup",
                action="store_true",
                help="Deduplicate by doc_id only, preserving all pre-sampled rows",
            )
            for language in SOURCES:
                command.add_argument(f"--{language}-source", type=Path)
                command.add_argument(f"--{language}-revision")
        elif name == "prepare":
            command.add_argument(
                "--supplemental-candidates", type=Path,
                help="Recover missing --annotated-ids from a compatible candidate snapshot, "
                     "replacing the last unselected training documents in each language",
            )
            scoring = command.add_mutually_exclusive_group(required=True)
            scoring.add_argument(
                "--safety-scores",
                nargs="+",
                type=Path,
                help="JSONL file(s) with doc_id and safety_score",
            )
            scoring.add_argument(
                "--unsafe-ids",
                nargs="+",
                type=Path,
                help="Plain-text file(s) with one unsafe doc_id per line",
            )
            scoring.add_argument(
                "--annotated-ids",
                nargs="+",
                type=Path,
                help="Plain-text file(s) with exact doc_ids to mark as annotated",
            )
            scoring.add_argument(
                "--unstratified",
                action="store_true",
                help="Use seeded sampling for a smoke run",
            )
        elif name == "constitutions":
            command.add_argument(
                "--english-only",
                action="store_true",
                help="Write only the original constitution for a smoke run",
            )
            for arm in ARMS[1:]:
                command.add_argument(f"--{arm}", type=Path)
        elif name == "wildchat":
            command.add_argument("--count", type=positive, default=100)
            command.add_argument("--revision", default=WILDCHAT_REVISION)
        elif name == "wildchat-original":
            command.add_argument("--per-language", type=positive, default=15000)
            command.add_argument("--revision", default=WILDCHAT_REVISION)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument(
                "--output", type=Path, help="Defaults to RUN_DIR/dialogues.jsonl"
            )
        else:
            command.add_argument(
                "--endpoint", required=name == "dialogue", help="OpenAI-compatible API base URL"
            )
            command.add_argument("--model", required=True)
            command.add_argument("--key-env", default="SPP_API_KEY")
            if name == "dialogue":
                command.add_argument("--prompts", type=Path, required=True)
                command.add_argument(
                    "--wildchat-mvp",
                    action="store_true",
                    help="Use an English instruction manifest from the WildChat sampler",
                )
                command.add_argument(
                    "--output", type=Path, help="Defaults to RUN_DIR/dialogues.jsonl"
                )
                command.add_argument("--concurrency", type=positive, default=8)
                continue
            command.add_argument(
                "--arm", choices=(*ARMS, "bilingual"), required=True,
                help="bilingual applies the original English and LLM-translated French constitutions by language",
            )
            command.add_argument("--backend", choices=("api", "codex"), default="api")
            command.add_argument("--reasoning-effort", default="medium", choices=("low", "medium", "high", "xhigh"))
            command.add_argument("--codex-timeout", type=positive, default=180)
            command.add_argument("--concurrency", type=positive, default=1, help="Maximum parallel Codex calls")
            command.add_argument("--max-tokens", type=positive, default=1024)
            command.add_argument("--attempts", type=positive, default=3)
            command.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

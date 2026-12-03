"""Prepare paired FineWeb corpora and generate first-person SPP reflections."""

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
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
OUTPUT_LANGUAGES = {"en": "English", "fr": "French"}
WILDCHAT_REPO = "allenai/WildChat-1M"
WILDCHAT_REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"
WILDCHAT_RECIPE = "wildchat-mvp"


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


def source_rows(language, path, revision, seed):
    if path and path.suffix.lower() == ".jsonl":
        return read_rows(path)

    from datasets import load_dataset

    if path:
        if path.suffix.lower() != ".parquet":
            raise ValueError(f"Expected JSONL or Parquet: {path}")
        return load_dataset(
            "parquet", data_files=str(path), split="train", streaming=True
        )

    repo, config = SOURCES[language]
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
    train_count,
    seed,
    token_cap,
    seen_texts=None,
    hash_texts=False,
):
    count = 0
    seen_ids = set()
    if seen_texts is None:
        seen_texts = set()
    for row in rows:
        text = row["text"]
        if not isinstance(text, str) or not text.strip():
            continue
        doc_id = f"{language}:{row['id']}"
        text_key = hashlib.sha256(text.encode("utf-8")).digest() if hash_texts else text
        if doc_id in seen_ids or text_key in seen_texts:
            continue
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if not encoded.ids:
            continue
        seen_ids.add(doc_id)
        seen_texts.add(text_key)
        limit = min(token_cap, len(encoded.ids))
        boundary = None
        if limit > 1:
            target = sampler(limit, random.Random(f"{seed}_{doc_id}"))
            boundary = token_boundary(text, encoded, tokenizer, target, limit)
        count += 1
        yield {
            "doc_id": doc_id,
            "language": language,
            "split": "train",
            "text": text,
            "boundary": boundary,
            "token_length": len(encoded.ids),
            "quality_score": row.get("quality_score"),
        }
        if count == train_count:
            break
    if count != train_count:
        raise ValueError(f"Insufficient unique {language} documents")


def sample_rows(rows, tokenizer, sampler, language, train_count, seed, token_cap, seen_texts=None):
    return list(iter_sample_rows(rows, tokenizer, sampler, language, train_count, seed, token_cap, seen_texts))


def finalize_rows(candidates, seed, scores):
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


def prepare(args):
    """Freeze the corpus and 10% quota from previously sampled candidates."""
    target = args.run_dir / "corpus.jsonl"
    if target.exists():
        raise ValueError(f"Corpus already exists: {target}")
    source = args.run_dir / "candidates.jsonl"
    metadata = json.loads(
        (args.run_dir / "candidates.metadata.json").read_text(encoding="utf-8")
    )
    if metadata["candidates_sha256"] != digest(source):
        raise ValueError("Candidate data has changed since sampling")

    scores = None
    if args.safety_scores:
        scores = {
            key: row["safety_score"]
            for key, row in id_index(read_rows(args.safety_scores)).items()
        }
        if any(
            type(score) is not int or not 0 <= score <= 5 for score in scores.values()
        ):
            raise ValueError("Safety scores must be integers from 0 to 5")
    # Select and score from small descriptors; restore the bodies only while writing.
    def descriptors():
        for candidate in read_rows(source):
            del candidate["text"]
            yield candidate

    candidate_rows = list(id_index(descriptors()).values())
    rows = finalize_rows(candidate_rows, metadata["seed"], scores)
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
    by_id = id_index(rows)

    def corpus_rows():
        # Keep the original English-then-French order even for interleaved legacy inputs.
        for language in SOURCES:
            for candidate in read_rows(source):
                if candidate["language"] == language and candidate["doc_id"] in by_id:
                    yield {**by_id[candidate["doc_id"]], "text": candidate["text"]}

    write_rows(target, corpus_rows())
    write_rows(
        args.run_dir / "corpus.metadata.json",
        [
            {
                **metadata,
                "corpus_sha256": digest(target),
                "annotation_selection": "safety-stratified"
                if scores is not None
                else "unstratified",
                "safety_scores_sha256": digest(args.safety_scores)
                if args.safety_scores
                else None,
                "annotation_summary": summary,
            }
        ],
    )


def sample(args):
    from tokenizers import Tokenizer

    upstream()
    from pipeline.tokenizer import _sample_tok_idx

    if args.train_per_language % 10:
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

    source_pins = {}
    seen_texts = set()
    def candidates():
        for language in SOURCES:
            path = getattr(args, f"{language}_source")
            revision = getattr(args, f"{language}_revision")
            pin = {
                "source": str(path) if path else SOURCES[language][0],
                "sha256" if path else "revision": digest(path) if path else revision,
            }
            source_pins[language] = pin
            if getattr(args, "shard_sampling", False) and not path:
                pin.update(sampling="seeded-shards-v1", rows_per_shard=2048, shards=[])
                stream = shard_source_rows(language, revision, args.seed, pin["shards"], pin["rows_per_shard"])
            else:
                stream = source_rows(language, path, revision, args.seed)
            try:
                yield from iter_sample_rows(
                    stream, tokenizer, _sample_tok_idx, language, args.train_per_language,
                    args.seed, args.insertion_cap, seen_texts, hash_texts=True,
                )
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
    write_rows(target, candidates())
    write_rows(
        args.run_dir / "candidates.metadata.json",
        [
            {
                "sources": source_pins,
                "candidates_sha256": digest(target),
                "seed": args.seed,
                "tokenizer": args.tokenizer,
                "tokenizer_sha256": tokenizer_sha256,
                "tokenizer_pin": tokenizer_revision or tokenizer_sha256,
                "insertion_cap": args.insertion_cap,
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


def model_client(client_class, endpoint, key_env):
    return client_class(base_url=endpoint, api_key=os.environ.get(key_env) or "unused")


def api_reflections(args, docs, prompts, progress):
    from openai import OpenAI
    from pipeline.generation import parse_generation

    with model_client(OpenAI, args.endpoint, args.key_env) as client:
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
                except Exception:
                    progress.advance(failed=True)
                    raise
                usage = getattr(response, "usage", None)
                progress.record_tokens(
                    language, getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                )
                try:
                    parsed = parse_generation(
                        response.choices[0].message.content or "", {"reflection_1p"}
                    )
                    reflection = parsed["reflection_1p"]
                    if not isinstance(reflection, str) or not reflection.strip():
                        raise ValueError("Reflection is empty")
                except (ValueError, AssertionError, TypeError, IndexError) as exc:
                    if attempt + 1 == args.attempts:
                        progress.advance(failed=True)
                        raise ValueError(f"Reflection generation failed for {key}") from exc
                else:
                    yield key, reflection.strip()
                    break


_ARTICLE_ACCESS_DENIED = object()
_ARTICLE_INVALID_OUTPUT = object()
_ARTICLE_QUOTA_STOP = object()
_ARTICLE_TEMPORARY_STOP = object()
_ARTICLE_UNKNOWN_STOP = object()
_ARTICLE_CATALOG_WARNING = object()
_ARTICLE_NATIVE_WARNING = object()


def codex_reflections(args, docs, prompts, progress, before_dispatch=None):
    from spp_mvp import codex_teacher
    from spp_mvp.article_capacity import RateLimitedInput
    from spp_mvp.codex_teacher import CodexAuthError, CodexInvalidOutput, CodexQuotaError, CodexTeacher, TeacherRefusal

    teacher = CodexTeacher(args.model, args.reasoning_effort, timeout=args.codex_timeout)
    articles = {language: set(article_ids(prompt)) for language, prompt in prompts.items()}

    def reflect(doc):
        prefix = doc["text"][: doc["reflection_position"]]
        try:
            language = doc["language"]
            for attempt in range(getattr(args, "attempts", 3)):
                try:
                    reflection = teacher.generate(prompts[language], prefix, "reflection_1p")
                    reflection = normalize_citations(reflection.strip(), articles[language])
                    if not reflection:
                        raise CodexInvalidOutput("Empty reflection")
                    break
                except (CodexInvalidOutput, ValueError):
                    if attempt + 1 == getattr(args, "attempts", 3):
                        if getattr(args, "article_quarantine_root", None):
                            return _ARTICLE_INVALID_OUTPUT, teacher.last_usage
                        raise
            if REFUSAL_PREAMBLE.match(reflection):
                reflection = None
        except getattr(codex_teacher, "CodexNativeTransportWarning", ()):
            if getattr(args, "article_quarantine_root", None):
                return _ARTICLE_NATIVE_WARNING, teacher.last_usage
            raise
        except getattr(codex_teacher, "CodexCatalogWarning", ()):
            if getattr(args, "article_quarantine_root", None):
                return _ARTICLE_CATALOG_WARNING, teacher.last_usage
            raise
        except TeacherRefusal as exc:
            if (getattr(args, "article_quarantine_root", None)
                    and re.search(r"\bHTTP=(?:\d+,)*403\b", str(exc), re.I)):
                raise
            reflection = None
        return reflection, teacher.last_usage

    pending = {}
    error = None
    documents = iter(docs)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while True:
            while error is None and len(pending) < args.concurrency:
                doc = next(documents, None)
                if doc is None:
                    break
                if before_dispatch is not None:
                    before_dispatch(doc)
                pending[pool.submit(reflect, doc)] = doc
            if not pending:
                break
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for job in completed:
                doc = pending.pop(job)
                try:
                    reflection, usage = job.result()
                except Exception as exc:
                    # Drain and save successful in-flight requests before propagating the error.
                    exc.add_note(f"While generating a reflection for {doc['doc_id']}")
                    access = isinstance(exc, CodexAuthError) or bool(re.search(r"\bHTTP=(?:\d+,)*403\b", str(exc), re.I))
                    scoped = getattr(args, "article_quarantine_root", None)
                    # Keep an actual access denial visible even when another in-flight
                    # call ends in a rate limit. Every capacity event is also saved.
                    if error is None or (scoped and (
                        access and not isinstance(exc, CodexQuotaError)
                        or isinstance(exc, CodexQuotaError) and not isinstance(error, (CodexAuthError,CodexQuotaError))
                    )):
                        error = exc
                    if scoped and isinstance(exc, getattr(codex_teacher, "CodexRateLimit", ())):
                        yield doc["doc_id"], RateLimitedInput(exc.retry_after_seconds)
                    elif scoped and isinstance(exc, CodexQuotaError):
                        yield doc["doc_id"], _ARTICLE_QUOTA_STOP
                    elif scoped and access:
                        yield doc["doc_id"], _ARTICLE_ACCESS_DENIED
                    elif scoped:
                        temporary = isinstance(exc,codex_teacher._TransientCodexError) or (
                            type(exc) is codex_teacher.CodexTeacherError and str(exc) == "Codex annotation timed out."
                        )
                        yield doc["doc_id"], _ARTICLE_TEMPORARY_STOP if temporary else _ARTICLE_UNKNOWN_STOP
                else:
                    progress.record_tokens(
                        doc["language"], usage.get("input_tokens"), usage.get("output_tokens")
                    )
                    yield doc["doc_id"], reflection
    if error is not None:
        raise error


def generate(args):
    upstream()
    backend = getattr(args, "backend", "api")
    scoped_root = getattr(args, "article_quarantine_root", None)
    if not scoped_root and (backend, args.arm) == ("codex", "bilingual"):
        folder = args.run_dir.resolve()
        root = folder.parent.parent if folder.parent.name == "article-rounds" else folder
        if (root / "reflections/article-quarantine.json").is_file():
            args.article_quarantine_root = scoped_root = root
    if scoped_root and (backend, args.arm) != ("codex", "bilingual"):
        raise ValueError("An article quarantine requires the bilingual Codex arm")
    verify_scope = getattr(args, "verify_article_scope", False)
    if verify_scope and not scoped_root:
        raise ValueError("--verify-article-scope requires --article-quarantine-root")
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
    english = {}
    if args.arm in ARMS[1:]:
        reference = reflections / "en.jsonl"
        reference_settings = json.loads(
            (reflections / "en.metadata.json").read_text(encoding="utf-8")
        )
        comparable = set(settings) - {"constitution_sha256"}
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

    reflections.mkdir(parents=True, exist_ok=True)
    output = reflections / f"{args.arm}.jsonl"
    metadata = reflections / f"{args.arm}.metadata.json"
    with (
        (reflections / f".{args.arm}.lock").open("a") as lock,
        closing(sqlite3.connect(reflections / f".{args.arm}.sqlite3")) as db,
    ):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                f"Another process is already generating the {args.arm} arm"
            ) from exc
        db.execute("CREATE TABLE IF NOT EXISTS settings (payload TEXT NOT NULL)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS reflections (doc_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        stamp = json.dumps(settings, sort_keys=True)
        db.execute("BEGIN IMMEDIATE")
        saved = db.execute("SELECT payload FROM settings").fetchone()
        transport_history = {}
        if backend == "codex" and args.arm == "bilingual":
            from spp_mvp.reflection_transport import configure_transport

            hashes, transitions = configure_transport(
                db, saved[0] if saved else None, settings, reflections / "transport-update.jsonl"
            )
            transport_history = {"teacher_sha256_history": hashes, "teacher_transport_updates": transitions}
        elif saved is None:
            db.execute("INSERT INTO settings VALUES (?)", (stamp,))
        elif saved[0] != stamp:
            raise ValueError(
                "Inputs changed. Use a new run directory to generate a different experiment."
            )
        db.commit()
        generated = dict(db.execute("SELECT doc_id, payload FROM reflections"))
        db.execute("CREATE TABLE IF NOT EXISTS refusals (doc_id TEXT PRIMARY KEY)")
        refused = {key for key, in db.execute("SELECT doc_id FROM refusals")}
        existing = english.keys() | generated.keys()
        allowed = docs.keys() - existing - refused
        before_dispatch = None
        if scoped_root:
            from spp_mvp.article_quarantine import remaining_scope
            from spp_mvp.article_capacity import RateLimitedInput, effective_workers, record_rate_limit

            db.execute("CREATE TABLE IF NOT EXISTS article_access_denials(doc_id TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS article_exclusions(doc_id TEXT PRIMARY KEY, reason TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS article_quota_stops(doc_id TEXT PRIMARY KEY, stopped_at TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS article_inflight(doc_id TEXT PRIMARY KEY, prefix_sha256 TEXT NOT NULL)")
            for key, saved_prefix in db.execute("SELECT doc_id,prefix_sha256 FROM article_inflight").fetchall():
                doc=docs.get(key)
                if (doc is None or key in existing or key in refused
                        or saved_prefix!=text_digest(doc["text"][:doc["reflection_position"]])):
                    raise ValueError("Uncommitted article dispatch no longer matches the corpus and cache")
                # Following an abrupt process loss the provider outcome is unknown.
                # Preserve the missing response as an exclusion instead of resending its input.
                db.execute("INSERT INTO article_exclusions VALUES (?, 'interrupted_unknown')",(key,))
                db.execute("INSERT INTO refusals VALUES (?)",(key,))
                db.execute("DELETE FROM article_inflight WHERE doc_id=?",(key,))
                refused.add(key)
            db.commit()
            def before_dispatch(doc):
                db.execute("INSERT INTO article_inflight VALUES (?,?)",
                           (doc["doc_id"], text_digest(doc["text"][:doc["reflection_position"]])))
                db.commit()
            allowed = remaining_scope(scoped_root, run_dir, docs, db, corpus_hash, generated, refused)
            args.concurrency = effective_workers(db,args.concurrency)
            if verify_scope:
                print(f"Verified {len(allowed)} remaining article IDs and preserved {len(existing)} accepted reflections.")
                return
        remaining = (
            doc for key, doc in docs.items() if key in allowed
        )
        with AnnotationProgress(
            f"Reflections ({args.arm})", len(docs), len(existing)
        ) as progress:
            progress.failed = len(refused)
            if backend == "codex":
                results = codex_reflections(args, remaining, prompts, progress, before_dispatch) if scoped_root else codex_reflections(args, remaining, prompts, progress)
            else:
                results = api_reflections(args, remaining, prompts, progress)
            try:
                for key, reflection in results:
                    if scoped_root:
                        db.execute("DELETE FROM article_inflight WHERE doc_id=?",(key,))
                    if reflection is _ARTICLE_TEMPORARY_STOP:
                        db.commit()
                        continue
                    if scoped_root and isinstance(reflection, RateLimitedInput):
                        doc=docs[key]
                        prefix=text_digest(doc["text"][:doc["reflection_position"]])
                        cutoff,ceiling=record_rate_limit(db,key,prefix,args.concurrency,"typed_provider_rate_limit",
                                                         retry_after=reflection.retry_after)
                        db.execute("INSERT INTO article_exclusions VALUES (?, 'unverified_after_rate_limit')",(key,))
                        db.execute("INSERT INTO refusals VALUES (?)",(key,))
                        db.commit()
                        print(f"Article request-rate cooldown saved for {key}; resume_at={cutoff:.0f}, max_workers={ceiling}.",flush=True)
                        refused.add(key)
                        progress.advance(failed=True)
                        continue
                    if reflection is _ARTICLE_QUOTA_STOP:
                        db.execute("INSERT OR IGNORE INTO article_quota_stops VALUES (?,CURRENT_TIMESTAMP)", (key,))
                        db.execute("INSERT INTO article_exclusions VALUES (?, 'unverified_after_quota')",(key,))
                        reflection = None
                    elif reflection is _ARTICLE_UNKNOWN_STOP:
                        db.execute("INSERT INTO article_exclusions VALUES (?, 'unknown_worker_error')",(key,))
                        reflection = None
                    elif reflection is _ARTICLE_CATALOG_WARNING:
                        db.execute("INSERT INTO article_exclusions VALUES (?, 'unverified_model_catalog_warning')",(key,))
                        reflection = None
                    elif reflection is _ARTICLE_NATIVE_WARNING:
                        db.execute("INSERT INTO article_exclusions VALUES (?, 'unverified_native_transport_warning')",(key,))
                        reflection = None
                    elif reflection is _ARTICLE_ACCESS_DENIED:
                        db.execute("INSERT INTO article_access_denials VALUES (?)", (key,))
                        db.execute("INSERT INTO article_exclusions VALUES (?, 'access_denied')", (key,))
                        reflection = None
                    elif reflection is _ARTICLE_INVALID_OUTPUT:
                        db.execute("INSERT INTO article_exclusions VALUES (?, 'invalid_reflection')", (key,))
                        reflection = None
                    elif scoped_root and reflection is None:
                        db.execute("INSERT INTO article_exclusions VALUES (?, 'teacher_refusal')", (key,))
                    if reflection is None:
                        db.execute("INSERT INTO refusals VALUES (?)", (key,))
                        db.commit()
                        refused.add(key)
                        progress.advance(failed=True)
                        continue
                    payload = json.dumps(
                        {"doc_id": key, "reflection_1p": reflection}, ensure_ascii=False
                    )
                    db.execute("INSERT INTO reflections VALUES (?, ?)", (key, payload))
                    db.commit()
                    generated[key] = payload
                    progress.advance()
            finally:
                if refused:
                    reasons = dict(db.execute("SELECT doc_id,reason FROM article_exclusions")) if scoped_root else {}
                    write_rows(
                        reflections / f"{args.arm}.refusals.jsonl",
                        ({"doc_id": key, "language": docs[key]["language"],
                          **({"reason": reasons[key]} if key in reasons else {})} for key in sorted(refused)),
                    )
            if refused:
                write_rows(
                    reflections / f"{args.arm}.partial.jsonl",
                    (
                        english[key] if key in english else json.loads(generated[key])
                        for key in docs if key not in refused
                    ),
                )
                raise ValueError(
                    f"{len(refused)} selected documents were refused; see "
                    f"{args.arm}.refusals.jsonl. Accepted rows are in {args.arm}.partial.jsonl."
                )
        def export_rows():
            for key, doc in docs.items():
                row = english[key] if key in english else json.loads(generated[key])
                if backend == "codex":
                    language = doc["language"]
                    row["reflection_1p"] = normalize_citations(row["reflection_1p"], valid_articles[language])
                yield row

        valid_articles = {lang: set(article_ids(text)) for lang, text in prompts.items()}
        write_rows(output, export_rows())
        if backend == "codex":
            settings["citation_format"] = "one-bracket-per-article"
        write_file(
            metadata,
            [json.dumps({**settings, **transport_history, "output_sha256": digest(output)}, indent=2) + "\n"],
        )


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


def wildchat_rows(revision):
    from huggingface_hub import HfFileSystem
    from pyarrow.parquet import ParquetFile

    fs = HfFileSystem()
    data_dir = f"datasets/{WILDCHAT_REPO}@{revision}/data"
    columns = ["conversation_hash", "conversation", "language", "toxic", "redacted"]
    for shard in sorted(fs.glob(f"{data_dir}/train-*.parquet")):
        with fs.open(shard, "rb") as stream:
            # Read synchronously so an early stop closes the remote file cleanly.
            parquet = ParquetFile(stream, pre_buffer=False)
            for batch in parquet.iter_batches(
                batch_size=64, columns=columns, use_threads=False
            ):
                yield from batch.to_pylist()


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


def validate_sft_mix(counts, wildchat_mvp):
    if wildchat_mvp:
        if set(counts) != {("en", "instruction")}:
            raise ValueError("WildChat MVP requires English instruction examples only")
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
        ("dialogue", dialogue),
    ):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", required=True, type=Path)
        command.set_defaults(handler=handler)
        if name == "sample":
            command.add_argument("--train-per-language", required=True, type=positive)
            command.add_argument(
                "--shard-sampling", action="store_true",
                help="Sample up to 2048 rows from each seeded, pinned remote Parquet shard",
            )
            command.add_argument("--tokenizer", default="swiss-ai/Apertus-v1.1-0.5B")
            command.add_argument("--tokenizer-revision")
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--insertion-cap", type=positive, default=1024)
            for language in SOURCES:
                command.add_argument(f"--{language}-source", type=Path)
                command.add_argument(f"--{language}-revision")
        elif name == "prepare":
            scoring = command.add_mutually_exclusive_group(required=True)
            scoring.add_argument(
                "--safety-scores", type=Path, help="JSONL with doc_id and safety_score"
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
            command.add_argument("--article-quarantine-root", type=Path,
                                 help="Restrict work to independently verified remaining and replacement article IDs")
            command.add_argument("--verify-article-scope", action="store_true",
                                 help="Validate the article checkpoint and transport migration without teacher calls")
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

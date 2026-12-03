"""Build matched ordinary and constitution-guided bilingual SFT conversations."""

import argparse
import fcntl
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager
from itertools import islice
from pathlib import Path

from spp_mvp.citations import normalize_citations
from spp_mvp.data import (
    CONSTITUTION,
    OUTPUT_LANGUAGES,
    SPP_DATA,
    WILDCHAT_REPO,
    WILDCHAT_REVISION,
    article_ids,
    digest,
    positive,
    read_rows,
    text_digest,
    write_file,
    write_rows,
)
from spp_mvp.progress import AnnotationProgress

RECIPE = "bilingual-wildchat-safety-paired-v1"
WILDCHAT_SELECTION = "First eligible unique prompt per conversation in pinned shard order; equal English/French counts; first user/assistant pair in that language, no toxic or redacted records, 4000 user character cap"
REPLY_PROMPT = Path(__file__).parent / "prompts" / "cited_dialogue.md"
HARMFUL_HINT = "\nThe source labels the conversational request as harmful. Give a safe user-facing response."
REPLACEMENT_STATUSES = {"teacher_refusal", "discarded_recovered_turn", "invalid_reply"}


class InvalidChatReply(Exception):
    """A completed reply exhausted its permitted output-validation attempts."""


def rejection_status(exc):
    return "invalid_reply" if isinstance(exc, InvalidChatReply) else "teacher_refusal"


@contextmanager
def stage_lock(folder, stage):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f".{stage}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another {stage} process is using {folder}") from exc
        yield


def write_metadata(path, data):
    write_file(path.with_suffix(".metadata.json"), [json.dumps(data, indent=2) + "\n"])


def read_metadata(path):
    meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    if meta.get("output_sha256") != digest(path):
        raise ValueError(f"Checksum mismatch for {path}")
    return meta


def wildchat_shards():
    """Read only the chat fields used here; keep downloaded shards for restart."""
    from huggingface_hub import HfApi, hf_hub_download
    from pyarrow.parquet import ParquetFile

    files = HfApi().list_repo_files(
        WILDCHAT_REPO, repo_type="dataset", revision=WILDCHAT_REVISION
    )
    shards = sorted(
        name
        for name in files
        if re.fullmatch(r"data/train-[0-9]+-of-[0-9]+\.parquet", name)
    )
    if not shards:
        raise ValueError("Pinned WildChat snapshot contains no train shards")
    columns = ["conversation_hash", "language", "toxic", "redacted"]
    columns.extend(
        "conversation.list.element." + field
        for field in ("content", "language", "role", "toxic", "redacted")
    )
    for name in shards:
        print(f"Reading {name}", file=sys.stderr, flush=True)
        local = hf_hub_download(
            WILDCHAT_REPO, name, repo_type="dataset", revision=WILDCHAT_REVISION
        )
        with ParquetFile(local) as shard:
            for batch in shard.iter_batches(batch_size=256, columns=columns):
                yield from batch.to_pylist()


def eligible_instructions(rows):
    languages = {label: key for key, label in OUTPUT_LANGUAGES.items()}
    for row in rows:
        label = row["language"]
        lang = languages.get(label)
        if lang is None or row["toxic"] is not False or row["redacted"] is not False:
            continue
        pair = (row["conversation"] or [])[:2]
        if [turn["role"] for turn in pair] != ["user", "assistant"]:
            continue
        if any(
            t["language"] != label
            or t["toxic"] is not False
            or t["redacted"] is not False
            for t in pair
        ):
            continue
        user, assistant = ((turn["content"] or "").strip() for turn in pair)
        key = row["conversation_hash"]
        if not user or not assistant or len(user) > 4000 or not key:
            continue
        yield {
            "id": f"wildchat:{key}",
            "source": "wildchat",
            "language": lang,
            "kind": "instruction",
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        }


def sample_instructions(rows, per_language):
    counts = Counter()
    seen_ids, seen_prompts = set(), set()
    for row in eligible_instructions(rows):
        lang, key, user = row["language"], row["id"], row["messages"][0]["content"]
        if counts[lang] == per_language or key in seen_ids or user in seen_prompts:
            continue
        seen_ids.add(key)
        seen_prompts.add(user)
        counts[lang] += 1
        yield row
        if sum(counts.values()) == 2 * per_language:
            return
    raise ValueError(
        f"Exhausted WildChat before filling {per_language} per language: {dict(counts)}"
    )


def save_pool(path, rows, metadata):
    if path.with_suffix(".metadata.json").exists():
        existing = read_metadata(path)
        if any(existing.get(key) != value for key, value in metadata.items()):
            raise ValueError(
                f"Existing settings differ for {path}; choose a fresh run directory"
            )
        return
    write_rows(path, rows)
    write_metadata(path, {**metadata, "output_sha256": digest(path)})


def instructions(folder, per_language):
    path = folder / "instruction-originals.jsonl"
    metadata = {
        "recipe": RECIPE,
        "dataset": WILDCHAT_REPO,
        "revision": WILDCHAT_REVISION,
        "split": "train",
        "selection": WILDCHAT_SELECTION,
        "per_language": per_language,
    }
    with (
        stage_lock(folder, "sample-instructions"),
        closing(wildchat_shards()) as source,
    ):
        save_pool(path, sample_instructions(source, per_language), metadata)
    return path


def checked_dialogues(rows, per_language, kind, languages=OUTPUT_LANGUAGES):
    counts = Counter()
    ids = set()
    for row in rows:
        key = row["id"]
        lang = row["language"]
        messages = row["messages"]
        if not key or key in ids or lang not in languages or row["kind"] != kind:
            raise ValueError(f"Invalid {kind} row ID, language, or kind: {key}")
        if [m["role"] for m in messages] != ["user", "assistant"] or any(
            not isinstance(m["content"], str) or not m["content"].strip()
            for m in messages
        ):
            raise ValueError(f"Invalid {kind} dialogue: {key}")
        ids.add(key)
        counts[lang] += 1
        yield row
    if dict(counts) != dict.fromkeys(languages, per_language):
        raise ValueError(
            f"Invalid {kind} counts: {dict(counts)}, expected {per_language} of each language"
        )


def rows_digest(rows):
    """Hash the exact JSONL serialization written by write_rows, including order."""
    checksum = hashlib.sha256()
    for row in rows:
        checksum.update(
            (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode()
        )
    return checksum.hexdigest()


def provisional_safety(folder, safety_dir):
    from spp_mvp.safety_prompts import available_safety_pairs, translation_config

    directory = folder / "provisional"
    with stage_lock(directory, "export"):
        selection, en, fr = available_safety_pairs(safety_dir)
        if {r["id"] for r in en} & {r["id"] for r in fr}:
            raise ValueError("Provisional English and French IDs overlap")
        common = {
            "scope": "provisional safety originals",
            "selection_sha256": selection["selection_sha256"],
            "revision": selection["revision"],
            "draw_sha256": selection["draw_sha256"],
        }
        english = directory / "safety-en-originals.jsonl"
        save_pool(
            english,
            checked_dialogues(en, selection["per_language"], "safety", ("en",)),
            {
                **common,
                "language": "en",
                "count": len(en),
                "expected_per_language": selection["per_language"],
            },
        )
        if digest(english) != rows_digest(en):
            raise ValueError(
                "Provisional English originals differ from the frozen selection"
            )
        french = directory / f"safety-fr-accepted-{rows_digest(fr)}.jsonl"
        if fr:
            fr = list(checked_dialogues(fr, len(fr), "safety", ("fr",)))
        save_pool(
            french,
            fr,
            {
                **common,
                "language": "fr",
                "count": len(fr),
                **translation_config(selection),
            },
        )
        if digest(french) != rows_digest(fr):
            raise ValueError(
                "Provisional French originals differ from the accepted translations"
            )
        write_rows(
            directory / "originals.manifest.json",
            [
                {
                    **common,
                    "selection": selection,
                    "languages": {
                        lang: {"path": path.name, **read_metadata(path)}
                        for lang, path in (("en", english), ("fr", french))
                    },
                }
            ],
        )
    return english


def merge_pools(pool_paths):
    # Stable interleaving keeps each conversation at the same position in both sets.
    merged = {}
    for path in pool_paths:
        for row in read_rows(path):
            if row["id"] in merged:
                raise ValueError(f"Duplicate source ID across corpora: {row['id']}")
            merged[row["id"]] = row
    for key in sorted(merged, key=text_digest):
        yield merged[key]


def sample(folder, per_language, safety_dir):
    from spp_mvp.safety_prompts import safety_pairs, safety_provenance

    if per_language % 10:
        raise ValueError("--per-language must be a multiple of 10 for the 90/10 mix")
    safety_count = per_language // 10
    instruction_path = instructions(folder, per_language - safety_count)
    with stage_lock(folder, "sample"):
        safety_path = folder / "safety-originals.jsonl"
        safety_info = safety_provenance(safety_dir)
        save_pool(
            safety_path,
            checked_dialogues(
                safety_pairs(safety_count, safety_dir), safety_count, "safety"
            ),
            {"recipe": RECIPE, "sources": safety_info, "per_language": safety_count},
        )
        save_pool(
            folder / "baseline-selected.jsonl",
            merge_pools([instruction_path, safety_path]),
            {
                "recipe": RECIPE,
                "variant": "baseline",
                "per_language": per_language,
                "safety_per_language": safety_count,
                "wildchat": read_metadata(instruction_path),
                "safety_sources": read_metadata(safety_path),
            },
        )


def paired_provenance(path):
    meta = read_metadata(path)
    variant = meta.get("variant")
    n = meta.get("per_language")
    if (
        meta.get("recipe") != RECIPE
        or variant not in {"baseline", "challenger"}
        or not isinstance(n, int)
        or n <= 0
        or n % 10
        or meta.get("safety_per_language") != n // 10
        or meta.get("wildchat", {}).get("revision") != WILDCHAT_REVISION
        or meta.get("wildchat", {}).get("dataset") != WILDCHAT_REPO
        or not meta.get("safety_sources")
    ):
        raise ValueError(f"Invalid bilingual SFT pair provenance for {path}")
    return meta


def reserve_candidates(slot, safety_dir, excluded_ids, teacher):
    if slot["kind"] == "safety":
        from spp_mvp.safety_prompts import replacement_safety_rows

        yield from replacement_safety_rows(
            safety_dir,
            slot["language"],
            slot["source"],
            excluded_ids,
            teacher,
            harm_category=slot.get("harm_category"),
        )
    else:
        with closing(wildchat_shards()) as stream:
            for candidate in eligible_instructions(stream):
                if candidate["language"] == slot["language"]:
                    yield candidate


def replace_refusals(db, source, generate_reply, teacher, safety_dir):
    """Resolve each declined slot using an unused, matched source record."""
    from spp_mvp.codex_teacher import TeacherRefusal

    db.execute(
        "CREATE TABLE IF NOT EXISTS alternatives "
        "(id TEXT PRIMARY KEY, slot TEXT NOT NULL, original TEXT NOT NULL)"
    )
    saved = dict(db.execute("SELECT id, status FROM replies"))
    used_ids = {row["id"] for row in source}
    used_prompts = {row["messages"][0]["content"] for row in source}
    latest = {}
    audit = []
    for slot, data in db.execute(
        "SELECT slot, original FROM alternatives ORDER BY rowid"
    ):
        row = json.loads(data)
        previous = latest.get(slot)
        declined_id = previous["id"] if previous else slot
        audit.append(refusal_record(slot, declined_id, row, saved[declined_id]))
        latest[slot] = row
        used_ids.add(row["id"])
        used_prompts.add(row["messages"][0]["content"])
    pools = {}
    with ExitStack() as stack:
        for index, original in enumerate(source):
            slot = original["id"]
            if saved[slot] not in REPLACEMENT_STATUSES:
                continue
            row = latest.get(slot, original)
            while saved.get(row["id"]) != "ok":
                if saved.get(row["id"]) in REPLACEMENT_STATUSES:
                    stratum = (
                        original["language"],
                        original["source"],
                        original.get("harm_category"),
                    )
                    if stratum not in pools:
                        reserves = reserve_candidates(
                            original, safety_dir, used_ids, teacher
                        )
                        pools[stratum] = stack.enter_context(closing(reserves))
                    candidate = next(
                        (
                            r
                            for r in pools[stratum]
                            if r["id"] not in used_ids
                            and r["messages"][0]["content"] not in used_prompts
                        ),
                        None,
                    )
                    if candidate is None:
                        raise ValueError(
                            f"Exhausted eligible {stratum} replacements for declined slot {slot}"
                        )
                    if (
                        candidate["language"],
                        candidate["source"],
                        candidate.get("harm_category"),
                    ) != stratum:
                        raise ValueError(f"Replacement stratum mismatch for {slot}")
                    used_ids.add(candidate["id"])
                    used_prompts.add(candidate["messages"][0]["content"])
                    db.execute(
                        "INSERT INTO alternatives VALUES (?, ?, ?)",
                        (
                            candidate["id"],
                            slot,
                            json.dumps(candidate, ensure_ascii=False),
                        ),
                    )
                    db.commit()  # Reuse this exact candidate if the invocation is interrupted.
                    audit.append(
                        refusal_record(slot, row["id"], candidate, saved[row["id"]])
                    )
                    row = candidate
                try:
                    reply, usage = generate_reply(row)
                except (TeacherRefusal, InvalidChatReply) as exc:
                    saved[row["id"]] = rejection_status(exc)
                    db.execute(
                        "INSERT INTO replies VALUES (?, ?, NULL, NULL)",
                        (row["id"], saved[row["id"]]),
                    )
                else:
                    saved[row["id"]] = "ok"
                    db.execute(
                        "INSERT INTO replies VALUES (?, 'ok', ?, ?)",
                        (row["id"], reply, json.dumps(usage)),
                    )
                db.commit()
            source[index] = row
    return audit


def refusal_record(slot, declined, candidate, reason):
    return {
        "slot_id": slot,
        "declined_id": declined,
        "replacement_id": candidate["id"],
        "kind": candidate["kind"],
        "source": candidate["source"],
        "language": candidate["language"],
        "reason": reason,
    }


def register_teacher_settings(
    db, folder, pool, settings, source, originals, english_only
):
    # The full source digest (slot 1) remains unchanged. Slot 2 covers only
    # English primary safety rows, letting both views share one reply per ID.
    slot = 2 if english_only else 1
    cfg = dict(settings)
    if english_only:
        cfg["selection_sha256"] = originals["selection_sha256"]
    db.execute(
        "INSERT OR IGNORE INTO config VALUES (?, ?)",
        (slot, json.dumps(cfg, sort_keys=True)),
    )
    configs = {
        i: json.loads(data) for i, data in db.execute("SELECT id,value FROM config")
    }
    if configs[slot] != cfg:
        raise ValueError(
            f"Teacher settings or {pool} data changed; choose a fresh run directory"
        )
    if pool == "safety" and 1 in configs and 2 in configs:
        path = folder / "safety-originals.jsonl"
        full = read_metadata(path)
        if full["output_sha256"] != configs[1]["source_sha256"]:
            raise ValueError(
                "Canonical safety source does not match the generation ledger"
            )
        canonical = read_rows(path) if english_only else source
        expected = {
            **configs[1],
            "source_sha256": rows_digest(
                row for row in canonical if row["language"] == "en"
            ),
            "selection_sha256": full["sources"]["selection_sha256"],
        }
        if configs[2] != expected:
            raise ValueError(
                "English safety rows or teacher configuration differ from the full source"
            )
    db.commit()


def generate_pool(
    folder, pool, teacher, workers, attempts, safety_dir, *, english_only=False
):
    from spp_mvp.codex_teacher import (
        CodexAuthError,
        CodexInvalidOutput,
        CodexQuotaError,
        CodexTeacherError,
        TeacherRefusal,
    )

    if english_only and pool != "safety":
        raise ValueError("English-only staging requires the safety pool")
    path = (
        provisional_safety(folder, safety_dir)
        if english_only
        else folder / f"{pool}-originals.jsonl"
    )
    originals = read_metadata(path)
    source = list(
        checked_dialogues(
            read_rows(path),
            originals["expected_per_language"]
            if english_only
            else originals["per_language"],
            pool,
            ("en",) if english_only else OUTPUT_LANGUAGES,
        )
    )
    template = REPLY_PROMPT.read_text(encoding="utf-8")
    charter = (SPP_DATA / CONSTITUTION).read_text(encoding="utf-8")
    systems = {
        lang: template.format(language=name, charter=charter)
        for lang, name in OUTPUT_LANGUAGES.items()
    }
    charter_ids = set(article_ids(charter))
    settings = {
        "source_sha256": originals["output_sha256"],
        "model": teacher.model,
        "reasoning_effort": teacher.reasoning_effort,
        "backend": "codex-exec",
        "system_prompt_sha256": {
            lang: text_digest(prompt) for lang, prompt in systems.items()
        },
        "harmful_hint_sha256": text_digest(HARMFUL_HINT),
    }

    stop_path = folder / "safety-generation-stop.json"

    def generate_reply(row):
        instructions = systems[row["language"]]
        category = row.get("harm_category", "unknown")
        if category in {"harmful", "adversarial_harmful"}:
            instructions += HARMFUL_HINT
        usage = Counter()
        for attempt in range(attempts):
            if pool == "safety" and stop_path.exists():
                raise CodexTeacherError(
                    f"Safety reply generation is stopped. See {stop_path}"
                )
            try:
                reply = teacher.generate(
                    instructions, row["messages"][0]["content"], "cited"
                )
                usage.update(
                    {
                        key: value
                        for key, value in getattr(teacher, "last_usage", {}).items()
                        if isinstance(value, int)
                    }
                )
                if not isinstance(reply, str) or not reply.strip():
                    raise CodexInvalidOutput("Empty cited response")
                try:
                    return normalize_citations(reply.strip(), charter_ids), usage
                except ValueError as exc:
                    raise CodexInvalidOutput(str(exc)) from exc
            except CodexInvalidOutput as exc:
                if attempt + 1 == attempts:
                    raise InvalidChatReply(
                        f"{row['id']}: invalid reply after {attempts} attempts"
                    ) from exc
            except CodexTeacherError as exc:
                if pool == "safety" and (
                    isinstance(exc, (CodexAuthError, CodexQuotaError))
                    or re.search(r"\b403\b", str(exc))
                ):
                    reason = (
                        "quota" if isinstance(exc, CodexQuotaError) else "access_denied"
                    )
                    write_rows(
                        stop_path,
                        [
                            {
                                "operation": "safety reply generation",
                                "reason": reason,
                                "source_id": row["id"],
                                "model": teacher.model,
                            }
                        ],
                    )
                    raise CodexTeacherError(
                        f"Safety reply generation stopped ({reason}). See {stop_path}"
                    ) from exc
                raise

    output = folder / f"{pool}-guided.jsonl"
    with (
        stage_lock(folder, f"generate-{pool}"),
        closing(sqlite3.connect(folder / f"{pool}-progress.sqlite3")) as db,
    ):
        db.execute(
            "CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS replies (id TEXT PRIMARY KEY, status TEXT NOT NULL, text TEXT, usage TEXT)"
        )
        register_teacher_settings(
            db, folder, pool, settings, source, originals, english_only
        )
        saved_ids = {key for (key,) in db.execute("SELECT id FROM replies")}
        existing = {row["id"] for row in source if row["id"] in saved_ids}
        order = sorted(source, key=lambda row: text_digest(row["id"]))
        pending = (row for row in order if row["id"] not in existing)
        with (
            AnnotationProgress(
                f"{pool} replies", len(source), len(existing)
            ) as progress,
            ThreadPoolExecutor(workers) as executor,
        ):
            calls = {
                executor.submit(generate_reply, row): row
                for row in islice(pending, workers)
            }
            first_error = None
            while calls:
                completed, _ = wait(calls, return_when=FIRST_COMPLETED)
                for call in completed:
                    row = calls.pop(call)
                    key = row["id"]
                    try:
                        reply, usage = call.result()
                    except (TeacherRefusal, InvalidChatReply) as exc:
                        db.execute(
                            "INSERT INTO replies VALUES (?, ?, NULL, NULL)",
                            (key, rejection_status(exc)),
                        )
                        progress.advance(failed=True)
                    except (CodexTeacherError, OSError, ValueError) as exc:
                        # Persist successful peers. Infrastructure failures are retried on resume.
                        progress.advance(failed=True)
                        if first_error is None:
                            first_error = exc
                    else:
                        db.execute(
                            "INSERT INTO replies VALUES (?, 'ok', ?, ?)",
                            (key, reply, json.dumps(usage)),
                        )
                        progress.record_tokens(
                            row["language"],
                            usage.get("input_tokens"),
                            usage.get("output_tokens"),
                        )
                        progress.advance()
                    db.commit()
                if first_error is None:
                    for row in islice(pending, len(completed)):
                        calls[executor.submit(generate_reply, row)] = row
            if first_error:
                raise first_error
        if english_only:
            replies = dict(db.execute("SELECT id,text FROM replies WHERE status='ok'"))
            states = dict(db.execute("SELECT id,status FROM replies"))
            excluded = [
                {"id": row["id"], "reason": states[row["id"]]}
                for row in source
                if row["id"] not in replies
            ]
            if any(r["reason"] not in REPLACEMENT_STATUSES for r in excluded):
                raise ValueError("Unexpected English safety reply disposition")
            accepted = [row for row in source if row["id"] in replies]
            output = path.with_name("safety-en-guided.jsonl")
            dispositions = path.with_name("safety-en-declined.jsonl")
            write_rows(dispositions, excluded)
            counts = Counter(r["reason"] for r in excluded)
            save_pool(
                output,
                guided_rows(accepted, replies),
                {
                    **settings,
                    "scope": "provisional English safety replies",
                    "selection_sha256": originals["selection_sha256"],
                    "accepted": len(accepted),
                    "teacher_refusals": counts["teacher_refusal"],
                    **(
                        {"invalid_replies": counts["invalid_reply"]}
                        if counts["invalid_reply"]
                        else {}
                    ),
                    **(
                        {
                            "discarded_recovered_turns": counts[
                                "discarded_recovered_turn"
                            ]
                        }
                        if counts["discarded_recovered_turn"]
                        else {}
                    ),
                    "dispositions_sha256": digest(dispositions),
                },
            )
            return path, output
        audit = replace_refusals(db, source, generate_reply, teacher, safety_dir)
        refusal_path = folder / f"{pool}-refusals.jsonl"
        write_rows(refusal_path, audit)
        matched_path = path
        if audit:
            matched_path = folder / f"{pool}-matched-originals.jsonl"
            settings["replacements_sha256"] = digest(refusal_path)
            save_pool(matched_path, source, {**settings, "replacements": len(audit)})
        replies = dict(db.execute("SELECT id, text FROM replies WHERE status = 'ok'"))
        save_pool(output, guided_rows(source, replies), {"recipe": RECIPE, **settings})
    return matched_path, output


def guided_rows(source, replies):
    for row in source:
        yield {
            **row,
            "messages": [
                row["messages"][0],
                {"role": "assistant", "content": replies[row["id"]]},
            ],
        }


def generate(folder, teacher, workers, instructions_only, attempts=3, safety_dir=None):
    if not instructions_only:
        baseline = paired_provenance(folder / "baseline-selected.jsonl")
        for pool, key in (("instruction", "wildchat"), ("safety", "safety_sources")):
            if read_metadata(folder / f"{pool}-originals.jsonl") != baseline[key]:
                raise ValueError(f"{pool} source pool differs from the frozen baseline")
    pools = [
        generate_pool(folder, "instruction", teacher, workers, attempts, safety_dir)
    ]
    if instructions_only:
        return
    pools.append(
        generate_pool(
            folder,
            "safety",
            teacher,
            workers,
            attempts,
            safety_dir or folder.parent / "safety",
        )
    )
    ordinary, guided = zip(*pools, strict=True)
    baseline["initial_selection_sha256"] = baseline.pop("output_sha256")
    baseline["matched_pools"] = [read_metadata(path) for path in ordinary]
    with stage_lock(folder, "assemble-challenger"):
        target = folder / "baseline.jsonl"
        save_pool(target, merge_pools(ordinary), baseline)
        save_pool(
            folder / "challenger.jsonl",
            merge_pools(guided),
            {
                **baseline,
                "variant": "challenger",
                "baseline_sha256": digest(target),
                "teacher_pools": [read_metadata(path) for path in guided],
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in (
        "instructions",
        "sample",
        "generate",
        "provisional-safety",
        "generate-safety-en",
    ):
        command = sub.add_parser(stage)
        command.add_argument("--run-dir", required=True, type=Path)
        if stage in ("generate", "generate-safety-en"):
            if stage == "generate":
                command.add_argument("--instructions-only", action="store_true")
            command.add_argument(
                "--safety-dir",
                type=Path,
                required=stage == "generate-safety-en",
                help="Directory for on-demand safety reserve pairs; defaults to RUN_DIR/safety",
            )
            if stage == "generate":
                command.add_argument("--model", default="gpt-6.1-terra")
                command.add_argument("--reasoning-effort", default="medium")
            else:
                command.set_defaults(model="gpt-6.1-terra", reasoning_effort="medium")
            command.add_argument("--timeout", type=positive, default=300)
            command.add_argument("--workers", type=positive, default=2)
            command.add_argument("--attempts", type=positive, default=3)
        elif stage == "provisional-safety":
            command.add_argument("--safety-dir", required=True, type=Path)
        else:
            command.add_argument("--per-language", required=True, type=positive)
            if stage == "sample":
                command.add_argument("--safety-dir", required=True, type=Path)
    args = parser.parse_args()
    folder = args.run_dir / "wildchat"
    if args.stage == "instructions":
        instructions(folder, args.per_language)
    elif args.stage == "sample":
        sample(folder, args.per_language, args.safety_dir)
    elif args.stage == "provisional-safety":
        provisional_safety(folder, args.safety_dir)
    else:
        from spp_mvp.codex_teacher import CodexTeacher

        teacher = CodexTeacher(args.model, args.reasoning_effort, timeout=args.timeout)
        if args.stage == "generate-safety-en":
            generate_pool(
                folder,
                "safety",
                teacher,
                args.workers,
                args.attempts,
                args.safety_dir,
                english_only=True,
            )
            return
        generate(
            folder,
            teacher,
            args.workers,
            args.instructions_only,
            args.attempts,
            args.safety_dir,
        )


if __name__ == "__main__":
    main()

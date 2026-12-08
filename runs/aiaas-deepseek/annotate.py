"""Annotate the next 5,000 English and 5,000 French documents with EPFL AIaaS.

Resumes from reflections.jsonl. Skips the Terra set and Terra refusals.
"""

import json
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openai import OpenAI

from spp_mvp.citations import normalize_citations
from spp_mvp.data import (
    GUIDELINES,
    REFUSAL_PREAMBLE,
    SPP_DATA,
    article_ids,
    charter_body,
    generation_prompt,
    upstream,
)

upstream()
from pipeline.generation import parse_generation

ROOT = Path("datasets/terra-100k/articles")
OUT = Path("runs/aiaas-deepseek")
TARGET = 5000
CONCURRENCY = 20
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
ENDPOINT = "https://inference.rcp.epfl.ch/v1"


def load_key():
    for line in Path(".env").read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))
    if not os.environ.get("EPFL_AIAAS_API_KEY"):
        raise SystemExit("EPFL_AIAAS_API_KEY is empty")


def load_done():
    path = OUT / "reflections.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["doc_id"]] = row
    return done


def load_queue():
    annotated = set((ROOT / "annotated-document-ids.txt").read_text().splitlines())
    refused = set()
    for line in (ROOT / "reflections/bilingual.substitutions.jsonl").read_text().splitlines():
        if line.strip():
            refused.add(json.loads(line)["refused_id"])
    grouped = {"en": [], "fr": []}
    with (ROOT / "candidates.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            boundary = row.get("boundary")
            if not boundary:
                continue
            grouped[row["language"]].append(
                {
                    "doc_id": row["doc_id"],
                    "language": row["language"],
                    "prefix": row["text"][: boundary[0]],
                }
            )
    for language, rows in grouped.items():
        random.Random(42).shuffle(rows)
        grouped[language] = [
            row for row in rows if row["doc_id"] not in annotated and row["doc_id"] not in refused
        ]
    return grouped


def prompts():
    template = Path("spp_mvp/prompts/first_person_reflection.md").read_text(encoding="utf-8")
    rules = (SPP_DATA / GUIDELINES).read_text(encoding="utf-8")
    paths = {"en": ROOT / "constitutions/en.md", "fr": ROOT / "constitutions/llm.md"}
    built = {
        language: generation_prompt(
            template, charter_body(path.read_text(encoding="utf-8")), rules, language
        )
        for language, path in paths.items()
    }
    return built, {language: set(article_ids(prompt)) for language, prompt in built.items()}


def reflect(client, prompts_by_language, articles, row):
    language = row["language"]
    error = "no attempt"
    for attempt in range(6):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=0.6,
                max_tokens=4096,
                messages=[
                    {"role": "system", "content": prompts_by_language[language]},
                    {"role": "user", "content": row["prefix"]},
                ],
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            error = f"{status or type(exc).__name__}: {str(getattr(exc, 'body', exc))[:300]}"
            if status in (401, 403):
                raise
            time.sleep(min(30, 2**attempt))
            continue
        content = response.choices[0].message.content or ""
        usage = response.usage
        if REFUSAL_PREAMBLE.match(content.lstrip()):
            return {"ok": False, "reason": "teacher_refusal"}
        try:
            parsed = parse_generation(content, {"reflection_1p"})
            reflection = normalize_citations(parsed["reflection_1p"].strip(), articles[language])
            if not reflection or REFUSAL_PREAMBLE.match(reflection):
                raise ValueError("empty or refusal")
        except Exception as exc:
            error = f"parse: {exc}"
            continue
        return {
            "ok": True,
            "reflection_1p": reflection,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }
    return {"ok": False, "reason": error}


def main():
    load_key()
    print("loading candidates", flush=True)
    done = load_done()
    counts = Counter(doc_id.split(":", 1)[0] for doc_id in done)
    queue = load_queue()
    prompt_set, articles = prompts()
    print(
        f"START en={counts['en']}/{TARGET} fr={counts['fr']}/{TARGET} "
        f"queued_en={len(queue['en'])} queued_fr={len(queue['fr'])}",
        flush=True,
    )
    client = OpenAI(
        base_url=ENDPOINT,
        api_key=os.environ["EPFL_AIAAS_API_KEY"],
        max_retries=0,
        timeout=180,
    )
    cursors = {language: iter(rows) for language, rows in queue.items()}
    exhausted = set()
    lock = threading.Lock()
    reflections = (OUT / "reflections.jsonl").open("a", encoding="utf-8")
    failures = (OUT / "failures.jsonl").open("a", encoding="utf-8")
    tokens = Counter()
    failed = 0
    started = time.perf_counter()
    last_report = started

    def report(status):
        elapsed = time.perf_counter() - started
        gained = counts["en"] + counts["fr"] - start_total
        rate = gained / elapsed * 60 if elapsed else 0
        left = (TARGET - counts["en"]) + (TARGET - counts["fr"])
        eta = f"{left / (gained / elapsed) / 60:.0f}m" if gained else "--"
        print(
            f"{status} en={counts['en']}/{TARGET} fr={counts['fr']}/{TARGET} "
            f"failed={failed} rate={rate:.1f}/min eta={eta}",
            flush=True,
        )

    start_total = counts["en"] + counts["fr"]
    pending = {}
    inflight = Counter()

    def needs(language):
        return (
            language not in exhausted
            and counts[language] + inflight[language] < TARGET
        )

    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            while True:
                while len(pending) < CONCURRENCY:
                    choices = [language for language in ("en", "fr") if needs(language)]
                    if not choices:
                        break
                    language = min(choices, key=lambda item: counts[item] + inflight[item])
                    row = next(cursors[language], None)
                    if row is None:
                        exhausted.add(language)
                        continue
                    if row["doc_id"] in done:
                        continue
                    pending[pool.submit(reflect, client, prompt_set, articles, row)] = row
                    inflight[language] += 1
                if not pending:
                    break
                finished, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not finished:
                    report("HEARTBEAT")
                    continue
                for job in finished:
                    row = pending.pop(job)
                    language = row["language"]
                    inflight[language] -= 1
                    try:
                        result = job.result()
                    except Exception as exc:
                        reflections.close()
                        failures.close()
                        raise SystemExit(f"Stopped on API access error: {exc}") from exc
                    if result["ok"]:
                        record = {
                            "doc_id": row["doc_id"],
                            "language": language,
                            "reflection_1p": result["reflection_1p"],
                        }
                        line = json.dumps(record, ensure_ascii=False) + "\n"
                        with lock:
                            reflections.write(line)
                            reflections.flush()
                        done[row["doc_id"]] = record
                        counts[language] += 1
                        tokens["prompt"] += result["prompt_tokens"] or 0
                        tokens["completion"] += result["completion_tokens"] or 0
                    else:
                        failed += 1
                        failures.write(
                            json.dumps(
                                {
                                    "doc_id": row["doc_id"],
                                    "language": language,
                                    "reason": result["reason"],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        failures.flush()
                        print(
                            f"FAIL {row['doc_id']} {str(result['reason'])[:180]}",
                            flush=True,
                        )
                now = time.perf_counter()
                if now - last_report >= 30:
                    report("PROGRESS")
                    last_report = now
    finally:
        reflections.close()
        failures.close()

    elapsed = time.perf_counter() - started
    summary = {
        "model": MODEL,
        "target_per_language": TARGET,
        "ok": {"en": counts["en"], "fr": counts["fr"]},
        "failed": failed,
        "wall_seconds": round(elapsed, 1),
        "new_prompt_tokens": tokens["prompt"],
        "new_completion_tokens": tokens["completion"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report("DONE")
    if counts["en"] < TARGET or counts["fr"] < TARGET:
        raise SystemExit("Finished before both languages reached 5,000")


if __name__ == "__main__":
    main()

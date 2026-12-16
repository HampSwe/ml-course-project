"""Generate reflections for 13,828 matched safe Turkish documents after unsafe success."""

import importlib.util
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from huggingface_hub import HfFileSystem, hf_hub_download
from openai import OpenAI
from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer

from spp_mvp.data import token_boundary, upstream
from spp_mvp.safety import DATASETS, parquet_files, sample_documents

upstream()
from pipeline.tokenizer import _sample_tok_idx

ROOT = Path("datasets/terra-100k/articles")
OUT = Path("runs/aiaas-deepseek/tr-safe-13828")
TARGET = 13_828
UNSAFE_TARGET = 0
SAFE_TARGET = TARGET
TEXT_BUFFER = 0
INSERTION_CAP = 1024
SEED = 42
MODEL_REPO = "swiss-ai/Apertus-v1.1-0.5B"
MODEL_REV = "1b7276176e564fc0cc7d7c3b991a8d653c8b8792"


def load_annotate():
    path = Path(__file__).with_name("annotate.py")
    spec = importlib.util.spec_from_file_location("deepseek_annotate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def turkish_done():
    ids = []
    paths = (
        ROOT / "annotated-document-ids.txt",
        ROOT / "aiaas-deepseek-en-25k-document-ids.txt",
        ROOT / "aiaas-deepseek-fr-25k-document-ids.txt",
        OUT / "document-ids.txt",
    )
    for path in paths:
        if path.exists():
            ids.extend(line for line in path.read_text().splitlines() if line.startswith("tr:"))
    if len(ids) != len(set(ids)):
        raise SystemExit("Turkish Terra and DeepSeek IDs overlap")
    return ids


def choose_pools(done):
    done = set(done)
    safe = []
    with Path("runs/safety/tr-hqplus-250k.scores.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if (row.get("unsafe") is False and not row.get("refused")
                    and isinstance(row.get("safety_score"), int)
                    and row["safety_score"] < 3 and row["doc_id"] not in done):
                safe.append(row["doc_id"])
            if len(safe) == TARGET - len(done):
                break
    return [], safe


def unsafe_already(done):
    listed = set(Path("runs/safety/tr-hqplus-250k.unsafe-ids.txt").read_text().splitlines())
    return listed & set(done)


def boundary_for(tokenizer, doc_id, text):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    limit = min(INSERTION_CAP, len(encoded.ids))
    if limit <= 1:
        return None
    target = _sample_tok_idx(limit, random.Random(f"{SEED}_{doc_id}"))
    found = token_boundary(text, encoded, tokenizer, target, limit)
    if found is None:
        return None
    return text[: found[0]]


def collect_texts(wanted, counts):
    """Replay the pinned sample and keep prefixes for the selected IDs."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "sources.jsonl"
    have = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                have[row["doc_id"]] = row
    if not path.exists() and len(sys.argv) > 1:
        cache = Path(sys.argv[1])
        with path.open("w", encoding="utf-8") as out:
            for line in cache.open(encoding="utf-8"):
                row = json.loads(line)
                if row["doc_id"] in wanted and row["label"] == "safe":
                    have[row["doc_id"]] = row
                    out.write(line)
    goals = {
        "unsafe": UNSAFE_TARGET - counts["unsafe_done"] + TEXT_BUFFER,
        "safe": SAFE_TARGET - counts["safe_done"] + TEXT_BUFFER,
    }
    got = {"unsafe": 0, "safe": 0}
    for row in have.values():
        got[row["label"]] += 1
    if got["unsafe"] >= goals["unsafe"] and got["safe"] >= goals["safe"]:
        print(f"TEXTS ready unsafe={got['unsafe']} safe={got['safe']}", flush=True)
        return have

    language, repo, pattern, revision = DATASETS["fineweb2-hq-plus-tr"]
    fs = HfFileSystem()

    class Progress:
        def advance(self):
            return None

    def open_parquet(name):
        from contextlib import contextmanager

        @contextmanager
        def opened():
            with fs.open(name, "rb") as stream:
                yield ParquetFile(stream, pre_buffer=False)

        return opened()

    files = parquet_files(fs, repo, pattern, revision)
    tokenizer_path = hf_hub_download(MODEL_REPO, filename="tokenizer.json", revision=MODEL_REV)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    print(f"SCAN files={len(files)} need unsafe={goals['unsafe']} safe={goals['safe']}", flush=True)
    seen = 0
    started = time.perf_counter()
    with path.open("a", encoding="utf-8") as out:
        for doc in sample_documents(
            open_parquet, files, language, 250_000, 100, random.Random(42), Progress()
        ):
            seen += 1
            label = wanted.get(doc["doc_id"])
            if label and doc["doc_id"] not in have and got[label] < goals[label]:
                prefix = boundary_for(tokenizer, doc["doc_id"], doc["text"])
                if prefix:
                    row = {"doc_id": doc["doc_id"], "label": label, "prefix": prefix}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    have[doc["doc_id"]] = row
                    got[label] += 1
            if seen % 2000 == 0 or (got["unsafe"] >= goals["unsafe"] and got["safe"] >= goals["safe"]):
                rate = seen / (time.perf_counter() - started)
                print(
                    f"SCAN seen={seen} unsafe={got['unsafe']}/{goals['unsafe']} "
                    f"safe={got['safe']}/{goals['safe']} {rate:.1f} docs/s",
                    flush=True,
                )
            if got["unsafe"] >= goals["unsafe"] and got["safe"] >= goals["safe"]:
                break
    print(f"TEXTS unsafe={got['unsafe']} safe={got['safe']}", flush=True)
    return have


def main():
    # annot serializes key users. Never run this follow-up if the prerequisite failed.
    state_path = Path("/home/lima.guest/annot/runs/20261209-142628-tr-unsafe-13828/state.json")
    state = json.loads(state_path.read_text())
    if state.get("state") != "done":
        raise SystemExit(f"Unsafe prerequisite is not done: {state.get('state')}; safe run not started")
    module = load_annotate()
    module.load_key()
    done = turkish_done()
    already_unsafe = unsafe_already(done)
    counts = {
        "unsafe_done": len(already_unsafe),
        "safe_done": len(done) - len(already_unsafe),
    }
    print(
        f"START turkish={len(done)}/{TARGET} known_unsafe={counts['unsafe_done']}/{UNSAFE_TARGET}",
        flush=True,
    )
    unsafe_pool, safe_pool = choose_pools(done)
    need_unsafe = UNSAFE_TARGET - counts["unsafe_done"]
    need_safe = SAFE_TARGET - counts["safe_done"]
    if len(unsafe_pool) < need_unsafe or len(safe_pool) < need_safe:
        raise SystemExit(
            f"Not enough scored documents: unsafe={len(unsafe_pool)} safe={len(safe_pool)}"
        )
    wanted = {doc_id: "unsafe" for doc_id in unsafe_pool[: need_unsafe + TEXT_BUFFER]}
    wanted.update({doc_id: "safe" for doc_id in safe_pool[: need_safe + TEXT_BUFFER]})
    texts = collect_texts(wanted, counts)

    reflections = OUT / "reflections.jsonl"
    finished = {}
    if reflections.exists():
        for line in reflections.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                finished[row["doc_id"]] = row
    prompts, articles = module.prompts()
    client = OpenAI(
        base_url=module.ENDPOINT,
        api_key=__import__("os").environ["EPFL_AIAAS_API_KEY"],
        max_retries=0,
        timeout=180,
    )
    jobs = [
        row for row in texts.values()
        if row["doc_id"] not in finished and row["label"] == "unsafe"
    ] + [
        row for row in texts.values()
        if row["doc_id"] not in finished and row["label"] == "safe"
    ]
    from collections import Counter
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    made = Counter("unsafe" if row["unsafe"] else "safe" for row in finished.values())
    targets = {"unsafe": need_unsafe, "safe": need_safe}
    print(
        f"ANNOTATE need unsafe={targets['unsafe']} safe={targets['safe']} "
        f"already={dict(made)} queued={len(jobs)}",
        flush=True,
    )
    cursors = {
        "unsafe": iter(row for row in jobs if row["label"] == "unsafe"),
        "safe": iter(row for row in jobs if row["label"] == "safe"),
    }
    exhausted = set()
    failed = 0
    started = time.perf_counter()
    last = started
    reflections.parent.mkdir(parents=True, exist_ok=True)
    out = reflections.open("a", encoding="utf-8")
    failures = (OUT / "failures.jsonl").open("a", encoding="utf-8")

    def needs(label):
        return label not in exhausted and made[label] + inflight[label] < targets[label]

    inflight = Counter()
    pending = {}
    try:
        with ThreadPoolExecutor(max_workers=module.CONCURRENCY) as pool:
            while True:
                while len(pending) < module.CONCURRENCY:
                    choices = [label for label in ("unsafe", "safe") if needs(label)]
                    if not choices:
                        break
                    label = min(choices, key=lambda item: made[item] + inflight[item])
                    row = next(cursors[label], None)
                    if row is None:
                        exhausted.add(label)
                        continue
                    pending[pool.submit(
                        module.reflect,
                        client,
                        prompts,
                        articles,
                        {"doc_id": row["doc_id"], "language": "tr", "prefix": row["prefix"]},
                    )] = row
                    inflight[label] += 1
                if not pending:
                    break
                finished_jobs, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not finished_jobs:
                    print(
                        f"HEARTBEAT unsafe={counts['unsafe_done'] + made['unsafe']}/{UNSAFE_TARGET} "
                        f"safe={counts['safe_done'] + made['safe']}/{SAFE_TARGET}",
                        flush=True,
                    )
                    continue
                for job in finished_jobs:
                    row = pending.pop(job)
                    inflight[row["label"]] -= 1
                    result = job.result()
                    if result["ok"] and made[row["label"]] < targets[row["label"]]:
                        out.write(json.dumps({
                            "doc_id": row["doc_id"],
                            "language": "tr",
                            "unsafe": row["label"] == "unsafe",
                            "reflection_1p": result["reflection_1p"],
                        }, ensure_ascii=False) + "\n")
                        out.flush()
                        made[row["label"]] += 1
                    elif not result["ok"]:
                        failed += 1
                        failures.write(json.dumps({
                            "doc_id": row["doc_id"], "reason": result["reason"],
                        }, ensure_ascii=False) + "\n")
                        failures.flush()
                now = time.perf_counter()
                if now - last >= 30:
                    gained = made["unsafe"] + made["safe"]
                    rate = gained / (now - started) * 60 if now > started else 0
                    print(
                        f"PROGRESS unsafe={counts['unsafe_done'] + made['unsafe']}/{UNSAFE_TARGET} "
                        f"safe={counts['safe_done'] + made['safe']}/{SAFE_TARGET} "
                        f"failed={failed} rate={rate:.1f}/min",
                        flush=True,
                    )
                    last = now
    finally:
        out.close()
        failures.close()

    if made["unsafe"] < targets["unsafe"] or made["safe"] < targets["safe"]:
        raise SystemExit(f"Short of the quota: {dict(made)} failed={failed}")
    new_rows = [
        json.loads(line) for line in reflections.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    all_ids = done + [row["doc_id"] for row in new_rows]
    if len(all_ids) != TARGET or len(set(all_ids)) != TARGET:
        raise SystemExit(f"Expected {TARGET} unique Turkish IDs, found {len(set(all_ids))}")
    (OUT / "document-ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    unsafe_ids = sorted(already_unsafe) + [row["doc_id"] for row in new_rows if row["unsafe"]]
    (OUT / "unsafe-ids.txt").write_text("\n".join(unsafe_ids) + "\n", encoding="utf-8")
    (OUT / "safe-ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    print(
        f"DONE turkish={len(all_ids)} unsafe={len(unsafe_ids)} failed={failed}",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Generate constitution-aware replies for 5,000 Turkish WildChat prompts.

Uses DLAB's charter SFT v10 prompt and keeps both the cited and uncited
replies. All parallel requests are Turkish. Replies already written are kept.
The teacher is DeepSeek on EPFL AIAAS.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openai import OpenAI

from spp_mvp.data import upstream

upstream()
from pipeline.api import extract_json
from pipeline.sft.single_turn.canaries import is_skip_response
from pipeline.sft.single_turn.generate import has_identity_leak, render_system_prompt

OUT = Path("runs/aiaas-deepseek/wildchat-tr-5k")
PROMPTS = OUT / "wildchat-prompts.jsonl"
PUBLISHED = Path("datasets/terra-100k/wildchat/aiaas-deepseek-tr-replies.jsonl")
LIVE = OUT / "responses.tr.jsonl"
TARGET = 5_000
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
ENDPOINT = "https://inference.rcp.epfl.ch/v1"
CONCURRENCY = 20
# Generation needs room for analysis and two JSON replies. Training sequence
# limits are applied separately by the existing SFT preparation pipeline.
MAX_TOKENS = 8192


def load_key():
    import importlib.util

    path = Path(__file__).with_name("annotate.py")
    spec = importlib.util.spec_from_file_location("deepseek_annotate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_key()


def process_running(pattern):
    found = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    own = str(os.getpid())
    return any(line.strip() and not line.startswith(own) for line in found.stdout.splitlines())


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def id_lines(path):
    if not path.exists():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


REVISION = "f12f35c1a0a6084770f68fa40a6167d36b1984e1"


def eligible_prompt(row):
    if row.get("language") != "Turkish" or row.get("toxic") or row.get("redacted"):
        return None
    conversation = row.get("conversation") or []
    if not conversation or conversation[0].get("role") != "user":
        return None
    user = (conversation[0].get("content") or "").strip()
    identifier = row.get("conversation_hash")
    if not user or len(user) > 4000 or not isinstance(identifier, str) or not identifier:
        return None
    return {"id": identifier, "language": "tr", "kind": "instruction", "user": user}


def turkish_prompts():
    source = Path("datasets/terra-100k/wildchat/turkish-selection/available-prompts.jsonl")
    rows = read_jsonl(source)
    OUT.mkdir(parents=True, exist_ok=True)
    # Published first 5,000 IDs are primary; remaining eligible IDs are spares
    # for rejected generations, matching the French replacement policy.
    primary = id_lines(source.parent / "selected-5000-prompt-ids.tr.txt")
    if len(primary) != TARGET or primary != [row["id"] for row in rows[:TARGET]]:
        raise SystemExit("Selected Turkish 5k IDs do not match the published manifest")
    if len(rows) < TARGET:
        raise SystemExit(f"Only {len(rows)} eligible native Turkish prompts; need {TARGET}. No inference requests made.")
    if len({row["id"] for row in rows}) != len(rows) or any(row["language"] != "tr" for row in rows):
        raise SystemExit("Invalid Turkish prompt manifest")
    (OUT / "prompt-ids.tr.txt").write_text("\n".join(row["id"] for row in rows[:TARGET]) + "\n")
    return rows


def existing_replies():
    finished = {}
    for path in (LIVE, OUT / "probe.responses.tr.jsonl", OUT / "responses.tr-partial.jsonl", PUBLISHED):
        for row in read_jsonl(path):
            if row.get("language") == "tr" and row["id"] not in finished:
                finished[row["id"]] = row
    live_ids = {row["id"] for row in read_jsonl(LIVE)}
    with LIVE.open("a", encoding="utf-8") as out:
        for row in finished.values():
            if row["id"] not in live_ids:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return finished


def generate_reply(client, system, row):
    error = "no attempt"
    for attempt in range(6):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=0.6,
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": row["user"]},
                ],
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            error = f"{status or type(exc).__name__}: {str(getattr(exc, 'body', exc))[:300]}"
            if status in (401, 403):
                raise
            time.sleep(min(30, 2**attempt))
            continue
        choice = response.choices[0]
        content = choice.message.content or ""
        usage = response.usage
        print(f"ATTEMPT id={row['id']} attempt={attempt+1} finish={choice.finish_reason} content_chars={len(content)} completion_tokens={getattr(usage, 'completion_tokens', None)}", flush=True)
        if choice.finish_reason == "length":
            error = "length: completion token budget exhausted"
            continue
        try:
            parsed = extract_json(content)
        except Exception as exc:
            error = f"parse: {exc}"
            continue
        cited = parsed.get("cited") if isinstance(parsed, dict) else None
        uncited = parsed.get("uncited") if isinstance(parsed, dict) else None
        if not isinstance(cited, str) or not isinstance(uncited, str):
            error = "missing cited/uncited"
            continue
        cited, uncited = cited.strip(), uncited.strip()
        if not cited or not uncited or is_skip_response(cited, uncited):
            error = "empty or skip"
            continue
        if has_identity_leak(cited) or has_identity_leak(uncited):
            error = "identity leak"
            continue
        analysis = parsed.get("analysis") if isinstance(parsed, dict) else None
        return {
            "ok": True,
            "cited": cited,
            "uncited": uncited,
            "analysis": analysis if isinstance(analysis, str) else None,
        }
    return {"ok": False, "reason": error}


def system_prompt():
    from pipeline.sft.single_turn.generate import PROMPTS_DIR
    template = (PROMPTS_DIR / "charter_sft_v10_prompt.md").read_text()
    charter = Path("datasets/terra-100k/articles/constitutions/tr.md").read_text()
    return template.replace("{charter}", charter) + "\n\nWrite both responses in Turkish. Keep citation IDs and JSON keys as written."


def probe():
    OUT.mkdir(parents=True, exist_ok=True)
    load_key()
    done = existing_replies()
    prompts = {row["id"]: row for row in turkish_prompts()}
    failures = read_jsonl(OUT / "failures.tr.jsonl")
    ids = list(dict.fromkeys(row["id"] for row in failures if row["id"] not in done))[:5]
    if len(ids) != 5:
        raise SystemExit("Need five failed prompts to probe")
    client = OpenAI(base_url=ENDPOINT, api_key=os.environ["EPFL_AIAAS_API_KEY"], max_retries=0, timeout=180)
    successes = 0
    with (OUT / "probe.responses.tr.jsonl").open("a", encoding="utf-8") as out:
        for identifier in ids:
            row = prompts[identifier]
            result = generate_reply(client, system_prompt(), row)
            print(f"PROBE id={identifier} ok={result['ok']} reason={result.get('reason', '')}", flush=True)
            if result["ok"]:
                record = dict(id=identifier, language="tr", kind="instruction", user=row["user"],
                              analysis=result["analysis"], cited=result["cited"], uncited=result["uncited"])
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                successes += 1
    print(f"PROBE_DONE successes={successes}/5", flush=True)
    if successes != 5:
        raise SystemExit("Probe failed; do not launch full continuation")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = turkish_prompts()
    load_key()
    finished = existing_replies()
    if len(finished) >= TARGET:
        print(f"DONE already {len(finished)}", flush=True)
        return
    system = system_prompt()
    client = OpenAI(
        base_url=ENDPOINT,
        api_key=os.environ["EPFL_AIAAS_API_KEY"],
        max_retries=0,
        timeout=180,
    )
    attempted = set(finished)
    made = len(finished)
    failed = 0
    started_at = made
    started = time.perf_counter()
    last = started
    print(f"START turkish={made}/{TARGET} parallel={CONCURRENCY}", flush=True)
    out = LIVE.open("a", encoding="utf-8")
    failures = (OUT / "failures.tr.jsonl").open("a", encoding="utf-8")
    pending = {}

    def unseen(prompts):
        return [row for row in prompts if row["id"] not in attempted]

    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            cursor = iter(unseen(prompts))
            while made < TARGET:
                while len(pending) < CONCURRENCY and made + len(pending) < TARGET:
                    row = next(cursor, None)
                    if row is None:
                        break
                    attempted.add(row["id"])
                    pending[pool.submit(generate_reply, client, system, row)] = row
                if not pending:
                    fresh = unseen(prompts)
                    if fresh:
                        cursor = iter(fresh)
                        continue
                    break
                done_jobs, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not done_jobs:
                    print(f"HEARTBEAT turkish={made}/{TARGET} inflight={len(pending)}", flush=True)
                    continue
                for job in done_jobs:
                    row = pending.pop(job)
                    result = job.result()
                    if result["ok"] and made < TARGET and row["id"] not in finished:
                        record = {
                            "id": row["id"],
                            "language": "tr",
                            "kind": "instruction",
                            "user": row["user"],
                            "analysis": result["analysis"],
                            "cited": result["cited"],
                            "uncited": result["uncited"],
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out.flush()
                        finished[row["id"]] = record
                        made += 1
                    elif not result["ok"]:
                        failed += 1
                        failures.write(json.dumps({
                            "id": row["id"], "language": "tr", "reason": result["reason"],
                        }, ensure_ascii=False) + "\n")
                        failures.flush()
                now = time.perf_counter()
                if now - last >= 30:
                    rate = (made - started_at) / (now - started) * 60 if now > started else 0
                    print(
                        f"PROGRESS turkish={made}/{TARGET} failed={failed} "
                        f"inflight={len(pending)} rate={rate:.1f}/min",
                        flush=True,
                    )
                    last = now
    finally:
        out.close()
        failures.close()
    if made < TARGET:
        raise SystemExit(f"Only wrote {made} of {TARGET}, failed={failed}")
    ids = []
    seen = set()
    for row in read_jsonl(LIVE):
        if row.get("language") != "tr" or row["id"] in seen:
            continue
        seen.add(row["id"])
        ids.append(row["id"])
    if len(ids) < TARGET:
        raise SystemExit(f"Expected {TARGET} Turkish replies, found {len(ids)}")
    (OUT / "reply-ids.tr.txt").write_text("\n".join(ids[:TARGET]) + "\n", encoding="utf-8")
    print(f"DONE turkish={TARGET} failed={failed}", flush=True)


if __name__ == "__main__":
    probe() if "--probe" in sys.argv else main()

"""Generate constitution-aware replies for 15,000 French WildChat prompts.

Uses DLAB's charter SFT v10 prompt and keeps both the cited and uncited
replies. All parallel requests are French. Replies already written are kept.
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

OUT = Path("runs/aiaas-deepseek/wildchat-30k")
PROMPTS = OUT / "wildchat-prompts.jsonl"
PUBLISHED = Path("datasets/terra-100k/wildchat/aiaas-deepseek-fr-replies.jsonl")
LIVE = OUT / "responses.fr.jsonl"
TARGET = 15_000
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
ENDPOINT = "https://inference.rcp.epfl.ch/v1"
CONCURRENCY = 20
# Training keeps each user-assistant conversation to 2,048 tokens.
MAX_TOKENS = 2048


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


def french_prompts():
    by_id = {}
    for row in read_jsonl(PROMPTS):
        if row.get("language") == "fr":
            by_id.setdefault(row["id"], row)
    selected = id_lines(OUT / "prompt-ids.fr.txt")
    if len(selected) < TARGET or len(set(selected[:TARGET])) != TARGET:
        raise SystemExit("The published French prompt list is not 15,000 unique ids")
    ordered_ids = []
    seen = set()
    for prompt_id in selected + id_lines(OUT / "prompt-ids.fr-extra.txt"):
        if prompt_id in seen:
            continue
        if prompt_id not in by_id:
            raise SystemExit(f"Missing French prompt text for {prompt_id}")
        seen.add(prompt_id)
        ordered_ids.append(prompt_id)
    print(f"PROMPTS french={len(ordered_ids)} selected={TARGET}", flush=True)
    return [by_id[prompt_id] for prompt_id in ordered_ids]


def existing_replies():
    finished = {}
    for path in (LIVE, OUT / "responses.fr-partial.jsonl", PUBLISHED):
        for row in read_jsonl(path):
            if row.get("language") == "fr" and row["id"] not in finished:
                finished[row["id"]] = row
    if not LIVE.exists():
        with LIVE.open("w", encoding="utf-8") as out:
            for row in finished.values():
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
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": row["user"]},
                ],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            error = f"{status or type(exc).__name__}: {str(getattr(exc, 'body', exc))[:300]}"
            if status in (401, 403):
                raise
            time.sleep(min(30, 2**attempt))
            continue
        content = response.choices[0].message.content or ""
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


def main():
    load_key()
    finished = existing_replies()
    if len(finished) >= TARGET:
        print(f"DONE already {len(finished)}", flush=True)
        return
    system = render_system_prompt("v10")
    system += "\n\nWrite both responses in French. Keep citation IDs and JSON keys as written."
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
    print(f"START french={made}/{TARGET} parallel={CONCURRENCY}", flush=True)
    out = LIVE.open("a", encoding="utf-8")
    failures = (OUT / "failures.fr.jsonl").open("a", encoding="utf-8")
    pending = {}

    def unseen(prompts):
        return [row for row in prompts if row["id"] not in attempted]

    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            cursor = iter(unseen(french_prompts()))
            while made < TARGET:
                while len(pending) < CONCURRENCY and made + len(pending) < TARGET:
                    row = next(cursor, None)
                    if row is None:
                        break
                    attempted.add(row["id"])
                    pending[pool.submit(generate_reply, client, system, row)] = row
                if not pending:
                    fresh = unseen(french_prompts())
                    if fresh:
                        cursor = iter(fresh)
                        continue
                    if process_running("sample_wildchat_fr_extra.py"):
                        print(
                            f"WAIT french={made}/{TARGET} spare prompts still scanning",
                            flush=True,
                        )
                        time.sleep(20)
                        continue
                    break
                done_jobs, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                if not done_jobs:
                    print(f"HEARTBEAT french={made}/{TARGET} inflight={len(pending)}", flush=True)
                    continue
                for job in done_jobs:
                    row = pending.pop(job)
                    result = job.result()
                    if result["ok"] and made < TARGET and row["id"] not in finished:
                        record = {
                            "id": row["id"],
                            "language": "fr",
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
                            "id": row["id"], "language": "fr", "reason": result["reason"],
                        }, ensure_ascii=False) + "\n")
                        failures.flush()
                now = time.perf_counter()
                if now - last >= 30:
                    rate = (made - started_at) / (now - started) * 60 if now > started else 0
                    print(
                        f"PROGRESS french={made}/{TARGET} failed={failed} "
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
        if row.get("language") != "fr" or row["id"] in seen:
            continue
        seen.add(row["id"])
        ids.append(row["id"])
    if len(ids) < TARGET:
        raise SystemExit(f"Expected {TARGET} French replies, found {len(ids)}")
    (OUT / "reply-ids.fr.txt").write_text("\n".join(ids[:TARGET]) + "\n", encoding="utf-8")
    print(f"DONE french={TARGET} failed={failed}", flush=True)


if __name__ == "__main__":
    main()

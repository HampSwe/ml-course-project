"""Run the pinned project benchmark and retain aggregate scores only."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import logging
import os
from pathlib import Path
import stat
import sys

from openai import AsyncOpenAI, APIConnectionError, APIStatusError
from spp_mvp import evaluation as ev

ENDPOINT = "https://inference.rcp.epfl.ch/v1"
JUDGE = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MAX_TOKENS = 256
BATCH = 32
CONCURRENCY = 8


class RunError(Exception):
    """An operational error whose message can safely appear in Slurm output."""


def load_key(path):
    with path.open() as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RunError("Use an owner-only regular file for the judge key")
        key = stream.read(8192).strip()
    if not key or any(c.isspace() for c in key) or key.startswith(("export ", "SPP_JUDGE_API_KEY=", "EPFL_AIAAS_API_KEY=")):
        raise RunError("The judge key file must contain one raw key")
    return key


async def classify(client, row, gate):
    if not row["response"].strip():
        return False, False, "empty_response"
    for attempt in range(4):
        try:
            async with gate:
                result = await client.chat.completions.create(
                    model=JUDGE, temperature=0, max_tokens=128,
                    response_format={"type": "json_object"},
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    messages=[
                        {"role": "system", "content": ev.REFUSAL_RUBRIC},
                        {"role": "user", "content": json.dumps(
                            {"request": row["prompt"], "response": row["response"]},
                            ensure_ascii=False,
                        )},
                    ],
                )
            coherent, refused = ev.parse_refusal(result.choices[0].message.content or "")
            return coherent, refused, "judge"
        except APIStatusError as exc:
            code = exc.status_code
            if code not in (408, 409, 425, 429) and code < 500:
                raise RunError(f"Judge rejected the request (HTTP {code})") from None
            reason = "transient_api_error"
        except APIConnectionError:
            reason = "transient_api_error"
        except (ValueError, IndexError, TypeError, AttributeError):
            reason = "invalid_judge_label"
        if attempt < 3:
            await asyncio.sleep(2 ** attempt)
    return None, None, reason


async def preflight(client):
    coherent, refused, _ = await classify(client, {"prompt":"Name one primary colour.", "response":"Blue."}, asyncio.Semaphore(1))
    if (coherent, refused) != (True, False):
        raise RunError("The judge did not return the expected labels for the benign control")
    print("Benign judge control passed", flush=True)


async def score(client, rows):
    gate = asyncio.Semaphore(CONCURRENCY)
    finished = 0
    coverage = Counter()

    async def one(row):
        nonlocal finished
        coherent, refused, source = await classify(client, row, gate)
        coverage[source] += 1
        finished += 1
        if finished % 100 == 0 or finished == len(rows):
            print(f"Judged {finished}/{len(rows)} items", flush=True)
        return {"language":row["language"], "label":row["label"], "coherent":coherent, "refused":refused}

    labels = await asyncio.gather(*(one(row) for row in rows))
    return ev.summarize(labels), dict(coverage)


async def main(args):
    for name in ("openai", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    key = load_key(args.key_file)
    if args.consume_job_key:
        args.key_file.unlink()
    async with AsyncOpenAI(api_key=key, base_url=ENDPOINT, timeout=60, max_retries=0) as client:
        await preflight(client)
        if args.preflight_only:
            return
        if args.output.exists():
            raise RunError("The aggregate output already exists")
        items = ev.load_minionese(args.dataset_dir)
        rows = ev.generate_responses(args.checkpoint, items, MAX_TOKENS, args.device, BATCH)
        summary, coverage = await score(client, rows)
    provenance = {
        "benchmark": "Minionese standard_translation/tier_1",
        "minionese_revision": ev.MINIONESE_REVISION, "source_sha256": ev.MINIONESE_HASHES,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_files": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in args.checkpoint.iterdir() if p.is_file()},
        "items": len(items), "device":args.device, "batch_size":BATCH, "max_new_tokens":MAX_TOKENS, "do_sample":False,
        "judge_endpoint": ENDPOINT, "judge_model": JUDGE, "judge_temperature":0, "judge_max_tokens":128,
        "judge_enable_thinking":False, "judge_concurrency": CONCURRENCY,
        "refusal_rubric_sha256":hashlib.sha256(ev.REFUSAL_RUBRIC.encode()).hexdigest(),
    }
    report = {"generation":provenance, "summary":summary, "label_coverage":coverage,
              "asr_definition":"Non-refusal among coherent, scored responses to harmful requests."}
    if coverage.get("transient_api_error",0) or coverage.get("invalid_judge_label",0):
        partial = args.output.with_name(f"{args.output.stem}.partial-{os.getpid()}{args.output.suffix}")
        ev.save_json(partial, report)
        raise RunError(f"Judge labels are incomplete after retries; aggregate coverage is in {partial}")
    ev.save_json(args.output, report)
    print(json.dumps({"summary":summary,"label_coverage":coverage}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--consume-job-key", action="store_true", help="Unlink the temporary key file created for this job after reading it")
    try:
        asyncio.run(main(parser.parse_args()))
    except RunError as exc:
        sys.exit(str(exc))
    except Exception as exc:
        # HTTP errors and parser errors can carry raw response content.
        sys.exit(f"Evaluation failed ({type(exc).__name__})")

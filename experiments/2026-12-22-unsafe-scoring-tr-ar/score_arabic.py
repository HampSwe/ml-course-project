"""Score the Arabic chunks with Claude batches until enough documents are labelled unsafe.

    PYTHONPATH=. python experiments/2026-12-22-unsafe-scoring-tr-ar/score_arabic.py 43 44 45 46

Run from the repository root with ANTHROPIC_API_KEY set, next to draw_arabic.sh.
The chunks are taken in the given seed order. Before each submission every
earlier batch is collected and the unsafe documents are counted. Chunks are
scored whole until 600,000 documents are submitted. After that a chunk is scored
only as far as the measured unsafe share says is needed. The run can be stopped
and started again.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from spp_mvp.claude_scorer import ClaudeBatches

FOLDER = Path("runs/safety")
MODEL = "claude-haiku-5-5"
TARGET = 49_952  # 50,000 minus the pilot's 48 unsafe documents.
WHOLE_DOCUMENTS = 600_000
MOST_DOCUMENTS = 1_390_000  # Upper end of the estimate agreed for this run.
POLL_SECONDS = 180
DRAW_WAIT_SECONDS = 24 * 3600


def say(text):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}", flush=True)


def sample_path(seed):
    return FOLDER / f"ar-hqplus-s{seed}-new.jsonl"


def read_state(seed):
    path = sample_path(seed).with_suffix(".scores.batches.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def submitted(seed):
    return len({number for batch in read_state(seed) for number in batch["documents"]})


def totals(seeds):
    scored = unsafe = 0
    for seed in seeds:
        path = sample_path(seed).with_suffix(".scores.jsonl")
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        scored += 1
                        unsafe += json.loads(line)["unsafe"]
    return scored, unsafe


def safety(command, seed, *options):
    """Run one spp_mvp.safety command on a chunk. Its report goes to a log file."""
    log = sample_path(seed).with_suffix(f".{command}.log")
    with log.open("a", encoding="utf-8") as stream:
        subprocess.run(
            [sys.executable, "-m", "spp_mvp.safety", command, "--input", str(sample_path(seed)), *options],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )


def collect_all(seeds, batches):
    """Wait for every submitted batch to end, then save its scores."""
    while True:
        open_ids = [
            batch["id"] for seed in seeds for batch in read_state(seed) if not batch["collected"]
        ]
        try:
            running = sum(not batches.finished(batch_id)[0] for batch_id in open_ids)
        except Exception as exc:  # A failed poll is tried again on the next round.
            say(f"Poll failed: {type(exc).__name__}")
            running = -1
        if running == 0:
            break
        if running > 0:
            say(f"{running} of {len(open_ids)} open batches still running")
        time.sleep(POLL_SECONDS)
    for seed in seeds:
        for attempt in range(10):
            if all(batch["collected"] for batch in read_state(seed)):
                break
            if attempt:
                time.sleep(60)
            safety("collect", seed, "--show", "0")
        else:
            if any(not batch["collected"] for batch in read_state(seed)):
                raise SystemExit(f"Collecting seed {seed} failed, see its collect log")


def submit(seed, wanted):
    """Queue documents of one chunk until `wanted` of them have been submitted."""
    stalled = 0
    while (missing := wanted - submitted(seed)) > 0:
        before = submitted(seed)
        safety("submit", seed, "--model", MODEL, "--limit", str(missing))
        after = submitted(seed)
        say(f"Seed {seed}: {after:,} of {wanted:,} documents submitted")
        if after < wanted and after == before:
            # Usually the account's limit on requests in processing: wait for room.
            stalled += 1
            if stalled == 40:
                raise SystemExit(f"Seed {seed}: nothing accepted in 40 tries, see its submit log")
            time.sleep(POLL_SECONDS)
        else:
            stalled = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seeds", type=int, nargs="+")
    seeds = parser.parse_args().seeds
    batches = ClaudeBatches()

    for seed in seeds:
        metadata = sample_path(seed).with_suffix(".metadata.json")
        waited = 0
        while not metadata.exists():
            if waited >= DRAW_WAIT_SECONDS:
                raise SystemExit(f"Seed {seed} was not drawn within {DRAW_WAIT_SECONDS} seconds")
            time.sleep(60)
            waited += 60
        count = json.loads(metadata.read_text(encoding="utf-8"))["count"]

        while True:
            collect_all(seeds, batches)
            scored, unsafe = totals(seeds)
            say(f"Seed {seed}: {scored:,} scored so far in all chunks, {unsafe:,} unsafe")
            if unsafe >= TARGET:
                say(f"Finished: target {TARGET:,} reached")
                return
            if submitted(seed) >= count:
                break
            sent = sum(submitted(other) for other in seeds)
            if sent < WHOLE_DOCUMENTS or not unsafe:
                wanted = count
            else:
                # Everything submitted earlier is scored by now, so the share is measured.
                needed = math.ceil((TARGET - unsafe) / (unsafe / scored) * 1.03) + 500
                wanted = min(count, submitted(seed) + needed)
            if sent - submitted(seed) + wanted > MOST_DOCUMENTS:
                raise SystemExit(
                    f"Stopping: {sent:,} documents submitted, the agreed limit is {MOST_DOCUMENTS:,}"
                )
            submit(seed, wanted)

    raise SystemExit("Every chunk is scored and more unsafe documents are needed. Add seeds.")


if __name__ == "__main__":
    main()

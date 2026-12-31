"""Fetch and verify the first 14 seed-42 DLAB shards without opening Parquet."""

import hashlib
import json
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.umask(0o077)
root = Path(os.environ["RUN"]) / "dlab"
root.mkdir(exist_ok=True)
repo = "dlab-spp/reflection-10m"
rev = "ec0ebb5acab374a3d1fe9b0b0e4362201752bf15"
api = f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true"
curl = [
    "curl",
    "-fsSL",
    "--retry",
    "3",
    "--connect-timeout",
    "30",
    "--speed-limit",
    "8192",
    "--speed-time",
    "90",
]
meta = json.loads(subprocess.check_output(curl + [api]))
assert meta["sha"] == rev
index = {
    f["rfilename"]: f for f in meta["siblings"] if f["rfilename"].endswith(".parquet")
}
assert len(index) == 200
order = list(range(200))
random.Random(42).shuffle(order)
names = [f"data/train-{i:05d}-of-00200.parquet" for i in order[:14]]
print("Order:", order[:14], flush=True)


def valid(path, row):
    if not path.is_file() or path.stat().st_size != row["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]


def fetch(name):
    src = index[name]
    row = {"path": name, "sha256": src["lfs"]["sha256"], "size": src["lfs"]["size"]}
    assert src["size"] == row["size"]
    final = root / Path(name).name
    partial = final.with_suffix(".parquet.partial")
    for attempt in range(5):
        if valid(final, row):
            return row
        if not valid(partial, row):
            if partial.exists() and partial.stat().st_size >= row["size"]:
                partial.unlink()
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
            if attempt:
                url += f"?download=true&retry={attempt}"
            opts = ["-C", "-"] if partial.exists() else []
            res = subprocess.run(curl + opts + ["-o", str(partial), url], check=False)
            if res.returncode in (33, 36) and partial.exists():
                partial.unlink()
        if valid(partial, row):
            partial.replace(final)
            print("Verified", final.name, flush=True)
            return row
        print("Retry", final.name, attempt + 1, flush=True)
        time.sleep(2**attempt)
    raise RuntimeError(f"Failed to verify {name}")


with ThreadPoolExecutor(max_workers=3) as pool:
    results = list(pool.map(fetch, names))
receipt = {
    "repository": repo,
    "revision": rev,
    "seed": 42,
    "metadata": api,
    "files": results,
}
stage = root / "receipt.json.partial"
stage.write_text(json.dumps(receipt, indent=2) + "\n")
stage.replace(root / "receipt.json")
print(
    "Verified",
    len(results),
    "shards",
    sum(r["size"] for r in results),
    "bytes",
    flush=True,
)

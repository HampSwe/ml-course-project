"""Replay pinned FineWeb draws in parallel using only Parquet ID and text ranges.

Preserve the original file shuffle and RNG consumption for every sampled group.
Turkish draws take 100 rows per group and overlap. Resolve both before fetching.
"""

import fnmatch
import functools
import hashlib
import io
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from recover import DRAWS, HQ_PLUS, digest, rows

root = Path(os.environ["RUN"]) / "replay"
local = threading.local()


def list_files(l):
    repo, rev = (
        ("epfml/FineWeb-HQ", "e58199cdd52438d94405df1a4d8630cc5f13bf84")
        if l == "en"
        else ("epfml/FineWeb2-HQ-Plus", HQ_PLUS)
    )
    pattern = next(p for lang, p, *_ in DRAWS if lang == l)
    response = requests.get(
        f"https://huggingface.co/api/datasets/{repo}/revision/{rev}", timeout=60
    )
    response.raise_for_status()
    files = sorted(
        x["rfilename"]
        for x in response.json()["siblings"]
        if fnmatch.fnmatchcase(x["rfilename"], pattern)
    )
    if len(files) != {"en": 9246, "fr": 243, "tr": 58, "ar": 45}[l]:
        raise ValueError("Changed file list")
    urls = [
        "https://huggingface.co/datasets/" + repo + "/resolve/" + rev + "/" + p
        for p in files
    ]
    path = root / (l + ".json")
    if path.exists() and json.loads(path.read_text()) != urls:
        raise ValueError("Stale file list")
    path.write_text(json.dumps(urls))


def get(url, span):
    if not hasattr(local, "s"):
        local.s = requests.Session()
    for attempt in range(12):
        try:
            r = local.s.get(url, headers={"Range": "bytes=" + span}, timeout=(12, 65))
            if r.status_code == 429:
                print("throttled", url.split("/")[-1], flush=True)
                time.sleep(int(r.headers.get("retry-after", 60)) + 3)
                continue
            if r.status_code != 206:
                raise OSError(r.status_code)
            if not span.startswith("-"):
                a, b = map(int, span.split("-"))
                if len(r.content) != b - a + 1:
                    raise OSError("size")
            return r.content
        except (requests.RequestException, OSError, ValueError) as e:
            if attempt > 3:
                print(
                    "retry",
                    type(e).__name__,
                    url.split("/")[-1],
                    span,
                    attempt,
                    flush=True,
                )
            time.sleep(min(35, 2**attempt))
    raise RuntimeError((url, span))


def urls(l):
    return json.loads((root / f"{l}.json").read_text())


def footer(arg):
    l, i, url = arg
    dst = root / l / f"{i}.foot"
    if not dst.exists():
        b = get(url, "-" + str(2097152 if l == "en" else 1310720))
        n = int.from_bytes(b[-8:-4], "little") + 8
        if n > len(b):
            b = get(url, "-" + str(n))
        assert b.endswith(b"PAR1") and n <= len(b)
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(b[-n:])
        tmp.rename(dst)
    return dst


def meta(path):
    return pq.read_metadata(io.BytesIO(b"PAR1" + path.read_bytes()))


def fetch_footers(l):
    (root / l).mkdir(exist_ok=True)
    u = urls(l)
    order = (
        random.Random(2026).sample(range(len(u)), len(u))
        if l == "en"
        else list(range(len(u)))
    )
    jobs = [(l, i, u[i]) for i in order[:550]]
    with ThreadPoolExecutor(12) as pool:
        for k, d in enumerate(pool.map(footer, jobs)):
            if k % 50 == 0:
                print(l, k, flush=True)
    print(l, "ready", flush=True)


@functools.lru_cache(72)
def md(l, i):
    return meta(root / l / f"{i}.foot")


def start(c):
    return c.dictionary_page_offset or c.data_page_offset


def end(c):
    return start(c) + c.total_compressed_size


def plan(l, seed, count, per):
    u = urls(l)
    rng = random.Random(seed)
    order = rng.sample(range(len(u)), len(u))
    seen = set()
    total = 0
    for i in range(3 * ((count + per - 1) // per) + len(order)):
        f = order[i % len(order)]
        m = md(l, f)
        g = rng.randrange(m.num_row_groups)
        if (f, g) in seen:
            continue
        seen.add((f, g))
        group = m.row_group(g)
        n = group.num_rows
        idx = rng.sample(range(n), min(n, per))
        yield f, g, idx
        total += len(idx)
        if total >= count:
            break


class Sparse(io.RawIOBase):
    def __init__(self, a, d):
        self.a = a
        self.d = d
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, n, whence=0):
        self.pos = [0, self.pos, self.a + len(self.d) + 65536][whence] + n
        return self.pos

    def read(self, n=-1):
        p = self.pos - self.a
        assert p >= 0 and p + n <= len(self.d), (p, n, len(self.d))
        self.pos += n
        return self.d[p : p + n]


def part(l, f, g):
    group = md(l, f).row_group(g)
    cols = [
        group.column(j)
        for j in range(group.num_columns)
        if group.column(j).path_in_schema in ("id", "text")
    ]
    assert len(cols) == 2
    return min(map(start, cols)), max(map(end, cols))


def decode(l, f, g, a, d):
    fp = pq.ParquetFile(Sparse(a, d), metadata=md(l, f), pre_buffer=False)
    return fp.read_row_group(g, columns=["text", "id"], use_threads=False)


def marked_groups(lang):
    tasks = {}
    for l, _, seed, n, per in DRAWS:
        if l != lang:
            continue
        for k, (f, g, idx) in enumerate(plan(l, seed, n, per)):
            # The final Arabic DeepSeek batch is in the 150th group.
            if l == "ar" and k >= 150:
                break
            tasks.setdefault((f, g), set()).update(idx)
    return tasks


def extra(lang):
    # Separate groups, never overlapping any groups needed to recover the marked cohorts.
    skipped = set()
    for l, _, seed, n, per in DRAWS:
        if l != lang:
            continue
        for f, g, idx in plan(l, seed, n, per):
            skipped.add((f, g))
    pairs = []
    for path in sorted((root / lang).glob("*.foot"), key=lambda p: int(p.stem)):
        f = int(path.stem)
        for g in range(meta(path).num_row_groups):
            if (f, g) not in skipped:
                pairs.append((f, g))
    random.Random("ordinary-v1-42-" + lang).shuffle(pairs)
    return pairs


def materialize(l, groups, ordinary=False):
    u = urls(l)
    directory = root / l / ("ordinary" if ordinary else "b")
    directory.mkdir(exist_ok=True)

    def task(item):
        index, ((f, g), idx) = item
        name = (f"{index:04d}-" if ordinary else "") + f"{f}-{g}.parquet"
        dest = directory / name
        if dest.exists():
            pq.ParquetFile(dest)
            return
        a, b = part(l, f, g)
        data = get(u[f], f"{a}-{b - 1}")
        t = decode(l, f, g, a, data)
        if l == "tr" and not ordinary:
            t = t.take(pa.array(sorted(idx)))
        tmp = dest.with_suffix(".tmp")
        pq.write_table(t, tmp, compression="zstd", compression_level=1)
        tmp.rename(dest)

    with ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(task, enumerate(groups.items()))):
            if i % 100 == 0:
                print(l, directory.name, i, len(groups), flush=True)


def main():
    os.umask(0o077)
    root.mkdir(exist_ok=True)
    run = root.parent
    wanted = {}
    for r in rows(run / "inventory/annotations.jsonl"):
        wanted[r["doc_id"]] = r.get("reflection_position"), r.get("prefix_sha256")
    for source in ("ef-work", "ar-work"):
        src = run / source / "articles.jsonl"
        assert (
            digest(src)
            == json.loads((run / source / "provenance.json").read_text())[
                "articles_sha256"
            ]
        )
        for r in rows(src):
            wanted.pop(r["doc_id"])
    for l in sys.argv[1:] or ["ar", "fr", "en", "tr"]:
        list_files(l)
        fetch_footers(l)
        groups = marked_groups(l)
        materialize(l, groups)
        ordinary_count = {"en": 920, "fr": 240, "tr": 65, "ar": 110}[l]
        materialize(l, dict.fromkeys(extra(l)[:ordinary_count]), ordinary=True)
        need = {k: v for k, v in wanted.items() if k.startswith(l + ":")}
        expected = len(need)
        d = run / (l + "-replay")
        d.mkdir(exist_ok=True)
        out = d / "articles.jsonl"
        temp = d / "tmp.jsonl"
        if out.exists():
            continue
        manifests = {}
        with temp.open("w") as dest:
            for j, (f, g) in enumerate(groups):
                p = root / l / "b" / f"{f}-{g}.parquet"
                manifests[p.name] = digest(p)
                t = pq.ParquetFile(p).read(use_threads=False)
                for i, v in enumerate(t["id"].to_pylist()):
                    k = l + ":" + v
                    if k not in need:
                        continue
                    text = t["text"][i].as_py()
                    n, sha = need.pop(k)
                    if not text.strip() or (
                        n is not None
                        and (
                            n >= len(text)
                            or hashlib.sha256(text[:n].encode()).hexdigest() != sha
                        )
                    ):
                        raise ValueError("prefix mismatch " + k)
                    print(
                        json.dumps({"doc_id": k, "text": text}, ensure_ascii=False),
                        file=dest,
                    )
                if j % 50 == 0:
                    print(l, j, len(need), "remaining", flush=True)
                if not need:
                    break
        print(l, "recovered", expected - len(need), "missing", len(need), flush=True)
        if need:
            (d / "missing.txt").write_text("\n".join(need) + "\n")
            raise ValueError(f"Missing {len(need)} {l} articles")
        (d / "provenance.json").write_text(
            json.dumps(
                {
                    "articles_sha256": digest(temp),
                    "expected": expected,
                    "group_sha256": manifests,
                },
                indent=2,
            )
            + "\n"
        )
        temp.replace(out)


if __name__ == "__main__":
    main()

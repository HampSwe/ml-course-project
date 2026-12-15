"""Generate one new reflection per extended prefix, preserving the original scores."""

import fcntl
import hashlib
import json
import os
import runpy
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from notebooks import annotation_analysis as a

LOCAL = Path("runs/window-visibility")
RECORD = Path("experiments/2026-12-15-window-visibility")
OUTPUT = LOCAL / "results.jsonl"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def inputs():
    checks = json.loads((RECORD / "preparation.json").read_text())
    jobs = {}
    for lang in ("en", "fr", "tr"):
        path = LOCAL / f"{lang}.jsonl"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != checks[lang]["input_sha256"]
        ):
            raise ValueError(f"Changed inputs for {lang}")
        for row in a.records(path):
            key = row["doc_id"]
            jobs[key] = {"doc_id": key, "language": lang, "prefix": row["1919"]["text"]}
    base = {
        r["doc_id"]: r["reflection_1p"]
        for r in a.annotation_rows()
        if r["collection"] == "Baseline" and r["doc_id"] in jobs
    }
    if len(jobs) != 900 or jobs.keys() != base.keys():
        raise ValueError("Incomplete baseline match")
    return jobs, base


def prompts(teacher):
    prompts, articles = teacher["prompts"]()
    # The bilingual checkout omits Turkish from OUTPUT_LANGUAGES.
    charter = a.git_text(a.baseline, "datasets/terra-100k/articles/constitutions/tr.md")
    template = Path("spp_mvp/prompts/first_person_reflection.md").read_text()
    prompts["tr"] = template.format(
        charter=teacher["charter_body"](charter),
        writing_guidelines=(teacher["SPP_DATA"] / teacher["GUIDELINES"]).read_text(),
        language="Turkish",
    )
    articles["tr"] = set(teacher["article_ids"](prompts["tr"]))
    assert all(ids == set(a.charter) for ids in articles.values())
    return prompts, articles


def main():
    teacher = runpy.run_path("runs/aiaas-deepseek/annotate.py")
    teacher["load_key"]()
    systems, articles = prompts(teacher)
    jobs, _ = inputs()
    with OUTPUT.open("a+") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = set()
        for row in a.records(OUTPUT):
            key = row["doc_id"]
            if key not in jobs or key in done:
                raise ValueError("Unexpected or duplicate ID")
            if row["ok"]:
                done.add(key)
        pending = [job for key, job in jobs.items() if key not in done]
        print(f"{len(done)} saved, {len(pending)} pending", flush=True)
        with (
            OpenAI(
                base_url=teacher["ENDPOINT"],
                api_key=os.environ["EPFL_AIAAS_API_KEY"],
                max_retries=0,
                timeout=180,
            ) as client,
            ThreadPoolExecutor(20) as pool,
        ):
            futures = {
                pool.submit(teacher["reflect"], client, systems, articles, job): job[
                    "doc_id"
                ]
                for job in pending
            }
            for i, future in enumerate(as_completed(futures), 1):
                key = futures[future]
                result = future.result()
                out.write(
                    json.dumps({"doc_id": key, **result}, ensure_ascii=False) + "\n"
                )
                out.flush()
                if result["ok"]:
                    done.add(key)
                if i % 20 == 0 or i == 1 or i == len(pending):
                    print(f"{i} finished, {len(done)} valid", flush=True)


if __name__ == "__main__":
    main()

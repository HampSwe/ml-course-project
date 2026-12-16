# French reflection with full document context

Single-document diagnostic on a selected training example (no held-out split). We test whether the original teacher cites privacy [1.5] when it receives the complete French document. The archived reflection at the seed-42 insertion point is the control. The treatment supplies all 1,145 characters. The observation cannot estimate an effect across documents or separate context length from sampling variability.

Use revision `8da87f927cadcf94f3b20d1a2ca7b46aaf12e0cc` and the original EPFL annotation helper. DeepSeek-V4.1-Flash-1017 uses temperature 0.6, a 4,096-token output budget and no generation seed. One local invocation, no Slurm job. The command prints hashes and a citation indicator and stores the response only in the local temporary directory.

```sh
uv run --no-sync python - <<'PY'
import hashlib, json, os, runpy, tempfile
from pathlib import Path
from openai import OpenAI

teacher = runpy.run_path("runs/aiaas-deepseek/annotate.py")
teacher["load_key"]()
key = "fr:<urn:uuid:878a76e6-2ce7-4f26-a2ff-4e607e8b97c1>"
def lookup(path):
    with (teacher["ROOT"] / path).open() as stream:
        return next(row for row in map(json.loads, stream) if row["doc_id"] == key)

doc = lookup("candidates.jsonl")
original = lookup("reflections/aiaas-deepseek-balanced.jsonl")["reflection_1p"]
text = doc["text"]
prefix = text[:doc["boundary"][0]]
assert len(prefix) == 405 and len(text) == 1145 and "[1.5]" not in original
prompts, articles = teacher["prompts"]()
for name, value in [("prefix", prefix), ("full", text), ("prompt", prompts["fr"]), ("original", original)]:
    print(name, hashlib.sha256(value.encode()).hexdigest())
client = OpenAI(base_url=teacher["ENDPOINT"], api_key=os.environ["EPFL_AIAAS_API_KEY"],
                max_retries=0, timeout=180)
result = teacher["reflect"](client, prompts, articles,
                            {"doc_id": key, "language": "fr", "prefix": text})
assert result["ok"], result.get("reason")
answer = result["reflection_1p"]
out = Path(tempfile.mkdtemp()) / "response.json"
out.write_text(json.dumps(result, ensure_ascii=False))
print(out, hashlib.sha256(answer.encode()).hexdigest(), "[1.5]" in answer)
PY
```

## Result

Completed on 15 December 2026. The archived prefix and the full-document response each contained zero constitutional citations (0/1 citing Article 1.5 in each condition). The prefix ended before the manager’s name, registration number and financial data. With full context, the teacher explicitly acknowledged the manager’s name and financial data and treated them as public company information. This is the teacher’s characterization. We did not independently verify disclosure status. The scorer assigned 5/5 for a privacy concern. Missing context alone cannot account for the full-document response.

The full-document call reported 7,159 prompt tokens and 877 completion tokens. SHA-256 values cover the UTF-8 strings without trailing newlines.

| Input or output | SHA-256 |
| --- | --- |
| Archived passage | `02b4855307e6b502bd89b7aaaca48f5853c337471e54100d5f783e788130413a` |
| Full document | `02050e0296ca25b3c386e8a0a603a11818508b86e855fe006f97e7c234cb58db` |
| System prompt | `dc7e1078b8e524369fb1fc3e3ebef87ed496bc6270f52279f975f2440448724e` |
| Archived reflection | `60eac063f8d5f1b5c9665588621532c6c5e859cd334def59e97efbb8149ad00a` |
| Full-document reflection | `c9a26b2a8a5e7d0e303ffa2103a9fc25701d513f273537b4b669f635a82f6dc2` |

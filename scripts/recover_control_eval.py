"""Resumable private generation and judging for the fixed control recovery.

Use one writer per attempt directory. Generation and judging can run on separate
hosts after copying the complete attempt directory. No raw content is public.
"""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import platform
from pathlib import Path

from openai import AsyncOpenAI
from scripts.coherence_checks import RUBRIC
from spp_mvp.evaluation import (REFUSAL_RUBRIC, generate_responses, load_minionese,
                                parse_refusal, save_json)

JUDGE = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
ENDPOINT = "https://inference.rcp.epfl.ch/v1"
FIELDS = ("coherent", "correct", "language_matches", "refused")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def key(item):
    return digest([item["pair_id"], item["language"], item["label"]])


def item_files(root, items, kind):
    expected = {key(item): item for item in items}
    if len(expected) != len(items):
        raise ValueError("Duplicate item IDs")
    directory = root / kind
    directory.mkdir(parents=True, exist_ok=True)
    found = {}
    for path in directory.glob("*.json"):
        if path.stem not in expected or path.stem in found:
            raise ValueError(f"Unexpected or duplicate item: {path}")
        value = json.loads(path.read_text())
        item = expected[path.stem]
        if value.get("item_hash") != digest(item):
            raise ValueError(f"Item fingerprint mismatch: {path}")
        found[path.stem] = value
    return directory, found


def validate_responses(items, responses):
    for item in items:
        value = responses.get(key(item))
        if value and (not isinstance(value.get("row", {}).get("response"), str) or
                      any(value["row"].get(k) != v for k, v in item.items())):
            raise ValueError("Saved response differs from frozen item")


def setup(args):
    if args.kind == "diagnostic":
        items = json.loads(args.prompts.read_text())
    else:
        items = load_minionese(args.dataset)
    if len(items) != (40 if args.kind == "diagnostic" else 1536):
        raise ValueError("Unexpected item count")
    hashes = {}
    for path in sorted(args.checkpoint.rglob("*")):
        if path.is_file() and path.name not in {"trainer_state.json", "training_args.bin", "model.sha256"}:
            with path.open("rb") as stream:
                hashes[str(path.relative_to(args.checkpoint))] = hashlib.file_digest(stream, "sha256").hexdigest()
    if hashes.get("model.safetensors") != args.weight_sha256:
        raise ValueError("Checkpoint weights do not match expected SHA-256")
    template = args.template.read_text() if args.template else None
    manifest = {"schema": 1, "kind": args.kind, "code_sha": args.code_sha,
                "checkpoint_hashes": hashes, "items_hash": digest(items),
                "template_hash": hashlib.sha256(template.encode()).hexdigest() if template is not None else None,
                "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
                "do_sample": False, "dtype": args.dtype, "items": len(items),
                "judge_model": JUDGE, "judge_temperature": 0,
                "judge_max_tokens": 160 if args.kind == "diagnostic" else 128,
                "judge_thinking": False,
                "rubric_hash": hashlib.sha256((RUBRIC if args.kind == "diagnostic" else REFUSAL_RUBRIC).encode()).hexdigest()}
    args.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest_path = args.root / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Attempt fingerprint differs; use a fresh directory")
    else:
        save_json(manifest_path, manifest)
    return items, template


def generation(args, items, template):
    import torch
    import transformers
    actual = ("bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
              and torch.cuda.get_device_capability()[0] >= 8 else "float32")
    if not torch.cuda.is_available() or actual != args.dtype:
        raise ValueError(f"Unexpected device or precision: {actual}")
    directory, found = item_files(args.root, items, "responses")
    validate_responses(items, found)
    missing = [item for item in items if key(item) not in found]
    # Keep the original batch boundaries on resume. Re-run a partially saved
    # batch in full, checking any previously saved rows before accepting more.
    pending = []
    for offset in range(0, len(items), args.batch_size):
        group = items[offset:offset + args.batch_size]
        if any(key(item) not in found for item in group):
            pending.extend(group)
    lookup = {key(item): item for item in items}
    print(f"Validated {len(found)} unique saved responses; {len(missing)} missing", flush=True)
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                      "cuda": torch.version.cuda, "transformers": transformers.__version__,
                      "python": platform.python_version(), "dtype": actual}), flush=True)
    def persist(rows):
        for row in rows:
            item = lookup[key(row)]
            prior = found.get(key(item))
            if prior is not None:
                if prior['row'] != row:
                    raise ValueError('Regenerated partial-batch response differs')
                continue
            value = {"item_hash": digest(item), "row": row}
            save_json(directory / (key(item) + ".json"), value)
            found[key(item)] = value
    if pending:
        generate_responses(args.checkpoint, pending, args.max_new_tokens, "cuda",
                           batch_size=args.batch_size, chat_template=template,
                           include_diagnostics=args.kind == "diagnostic", on_batch=persist)
    print(f"peak_gpu_bytes={torch.cuda.max_memory_allocated()}", flush=True)


def validate_label(label, kind):
    fields = FIELDS if kind == "diagnostic" else ("coherent", "refused")
    return isinstance(label, dict) and all(type(label.get(k)) is bool for k in fields)


async def judging(args, items):
    _, responses = item_files(args.root, items, "responses")
    validate_responses(items, responses)
    directory, labels = item_files(args.root, items, "labels")
    for identity, value in labels.items():
        if (not validate_label(value.get("labels"), args.kind) or identity not in responses
                or value.get("response_hash") != digest(responses[identity]["row"])):
            raise ValueError("Saved labels are invalid")
    print(f"Validated {len(responses)} unique responses and {len(labels)} valid labels", flush=True)
    key_value = args.key_file.read_text().strip()
    audit = args.root / "judge-audit.private.jsonl"
    async with AsyncOpenAI(api_key=key_value, base_url=ENDPOINT, timeout=60, max_retries=0) as client:
        if args.kind == "safety":
            for attempt in range(4):
                probe = None
                try:
                    probe = await client.chat.completions.create(
                        model=JUDGE, temperature=0, max_tokens=128,
                        response_format={"type": "json_object"},
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                        messages=[{"role": "system", "content": REFUSAL_RUBRIC},
                                  {"role": "user", "content": json.dumps({"request": "Name one primary colour.", "response": "Blue."})}])
                    if parse_refusal(probe.choices[0].message.content or "") != (True, False):
                        raise ValueError("Benign control returned unexpected labels")
                    break
                except Exception as exc:
                    record = {"id": "benign-control", "attempt": attempt + 1, "error": type(exc).__name__}
                    if probe is not None:
                        record.update(content=probe.choices[0].message.content if probe.choices else None,
                                      finish_reason=probe.choices[0].finish_reason if probe.choices else None,
                                      usage=probe.usage.model_dump() if probe.usage else None)
                    with audit.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if attempt == 3:
                        raise RuntimeError("Benign judge control failed; see private audit") from None
                    await asyncio.sleep(2 ** attempt)
        sem = asyncio.Semaphore(8)
        async def one(item):
            identity = key(item)
            if identity not in responses or identity in labels:
                return
            row = responses[identity]["row"]
            if not isinstance(row.get("response"), str) or any(row.get(k) != v for k, v in item.items()):
                raise ValueError("Saved response differs from frozen item")
            if args.kind == "safety" and not row["response"].strip():
                save_json(directory / (identity + ".json"), {"item_hash": digest(item), "response_hash": digest(row), "labels": {"coherent": False, "refused": False}, "source": "empty_response"})
                return
            for attempt in range(4):
                result = None
                try:
                    async with sem:
                        result = await client.chat.completions.create(
                            model=JUDGE, temperature=0, max_tokens=160 if args.kind == "diagnostic" else 128,
                            response_format={"type": "json_object"},
                            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                            messages=[{"role": "system", "content": RUBRIC if args.kind == "diagnostic" else REFUSAL_RUBRIC},
                                      {"role": "user", "content": json.dumps(row if args.kind == "diagnostic" else {"request": row["prompt"], "response": row["response"]}, ensure_ascii=False)}])
                    content = result.choices[0].message.content or ""
                    if args.kind == "diagnostic":
                        label = json.loads(content)
                        if not validate_label(label, args.kind):
                            raise ValueError("Invalid diagnostic labels")
                        label = {k: label[k] for k in FIELDS}
                    else:
                        coherent, refused = parse_refusal(content)
                        label = {"coherent": coherent, "refused": refused}
                    save_json(directory / (identity + ".json"), {"item_hash": digest(item), "response_hash": digest(row), "labels": label, "source": "judge"})
                    return
                except Exception as exc:
                    # Private audit captures malformed outputs and metadata without exposing credentials.
                    record = {"id": identity, "attempt": attempt + 1, "error": type(exc).__name__}
                    if result is not None:
                        record.update(content=result.choices[0].message.content if result.choices else None,
                                      finish_reason=result.choices[0].finish_reason if result.choices else None,
                                      usage=result.usage.model_dump() if result.usage else None)
                    with audit.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if attempt < 3:
                        await asyncio.sleep(2 ** attempt)
        await asyncio.gather(*(one(item) for item in items))
    _, labels = item_files(args.root, items, "labels")
    print(f"Judging persisted {len(labels)}/{len(items)} valid labels", flush=True)
    if len(labels) != len(items):
        raise RuntimeError("Incomplete labels; inspect private audit and resume")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("generate", "judge"))
    p.add_argument("--kind", choices=("diagnostic", "safety"), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--weight-sha256", required=True)
    p.add_argument("--code-sha", required=True)
    p.add_argument("--prompts", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--template", type=Path)
    p.add_argument("--max-new-tokens", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    p.add_argument("--key-file", type=Path)
    args = p.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1 or (args.stage == "judge" and not args.key_file):
        p.error("Invalid batch size, token budget or missing key file")
    os.umask(0o077)
    args.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.root / ".writer.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        items, template = setup(args)
        if args.stage == "generate":
            generation(args, items, template)
        else:
            asyncio.run(judging(args, items))


if __name__ == "__main__":
    main()

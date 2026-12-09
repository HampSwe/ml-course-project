"""Build the Apertus response-only SFT cache from checked cited replies. Run at repository root."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset

from spp_mvp.sft import encode_dialogue
from spp_mvp.training import BASE_MODEL, BASE_REVISION, ASSISTANT_END_ID, IGNORE_INDEX, file_hash, load_tokenizer, read_jsonl

FRENCH_SOURCE_SHA = "d2dbd2088040f414a04357e1bc41c0f913b0523bd8da9d1478e0e71a599bf298"
FRENCH_IDS_SHA = "7d55e8bec84f3e8d00fe4490fecb2f66b251825e40f2fc5388f57a8f6c4f8ad3"
TOKENIZER_SHA = "be12f4375d655cc740864e3a9041bcddd8477942f209d9e7f27f6c8767162638"
TEMPLATE_REVISION = "a140fd61fb57422c36a26301caea17edee799874"
TEMPLATE_SHA = "4afab8361a4bd0c2994404e0b0851dbaad461a06e56bdfdb635aae3977473c19"
FRENCH_DIR = Path("datasets/terra-100k/wildchat")
SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8())), ("labels", pa.list_(pa.int32()))])

def assert_hash(path, expected):
    observed = file_hash(path)
    if observed != expected:
        raise ValueError(f"{path} checksum mismatch: {observed}")
    return observed

def accepted_french():
    p = FRENCH_DIR / "aiaas-deepseek-fr-replies.jsonl"
    idx = FRENCH_DIR / "aiaas-deepseek-fr-15k-reply-ids.txt"
    assert_hash(p, FRENCH_SOURCE_SHA)
    assert_hash(idx, FRENCH_IDS_SHA)
    selected = idx.read_text().splitlines()
    if len(selected) != 15000 or len(set(selected)) != 15000:
        raise ValueError("Expected exactly 15,000 unique French accepted IDs")
    for expected, r in zip_longest(selected, read_jsonl(p)):
        if r is None or r["id"] != expected or r["language"] != "fr" or r["kind"] != "instruction":
            raise ValueError("French replies and accepted ID manifest must agree in order")
        yield r

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--english", type=Path)
    parser.add_argument("--english-manifest", type=Path)
    args = parser.parse_args()
    if args.output.exists() or bool(args.english) != bool(args.english_manifest):
        raise ValueError("Output must be absent, and English input must have its source manifest")
    assert_hash(args.model / "tokenizer.json", TOKENIZER_SHA)
    template_hash = assert_hash(args.template, TEMPLATE_SHA)
    source_info = {"fr": {"dataset":"French WildChat-1M, DeepSeek charter SFT v10 cited responses", "git_commit":"79198048eaeecf318a55aa7ce8a7a180781a1ec8","sha256": FRENCH_SOURCE_SHA, "accepted_ids_sha256": FRENCH_IDS_SHA}}
    if args.english:
        en_meta = json.loads(args.english_manifest.read_text())
        if not en_meta.get("dataset") or not en_meta.get("revision"):
            raise ValueError("English manifest must record dataset and revision")
        assert_hash(args.english, en_meta["sha256"])
        source_info["en"] = en_meta

    tokenizer = load_tokenizer(str(args.model), BASE_REVISION)
    tokenizer.chat_template = args.template.read_text()
    seq_length = 2048
    expected_langs = ("en", "fr") if args.english else ("fr",)
    langs = {lang: Counter(rows=0, encoded=0, truncated_assistants=0, assistant_targets=0) for lang in expected_langs}
    seen = set()
    errors = []
    dialogue_hash = sha256()
    if args.english:
        pairs = zip_longest(read_jsonl(args.english), accepted_french())
    else:
        pairs = ((r,) for r in accepted_french())
    with tempfile.TemporaryDirectory(prefix=".prepare-cited-", dir=args.output.parent) as temp:
        work = Path(temp)
        st = work / "sft-cache"
        st.mkdir()
        buffer = []
        with pq.ParquetWriter(work/"train.parquet", schema=SCHEMA) as parquet:
            for pair in pairs:
                for lang, r in zip(expected_langs, pair, strict=True):
                    if r is None:
                        raise ValueError("Source files must have equal row counts")
                    rid = r["id"]
                    if (not isinstance(rid, str) or not rid or rid in seen or r["language"] != lang
                        or not all(isinstance(r[k], str) and r[k].strip() for k in ("user", "cited"))):
                        raise ValueError(f"Duplicate id or malformed cited example for {lang} {rid}")
                    seen.add(rid)
                    stats = langs[lang]
                    stats["rows"] += 1
                    dialogue = {"id": rid, "language": lang, "kind":"instruction", "messages":[{"role":"user","content":r["user"]},{"role":"assistant","content":r["cited"]}]}
                    dialogue_hash.update((json.dumps(dialogue,sort_keys=True,ensure_ascii=False)+"\n").encode())
                    try:
                        encoded = encode_dialogue(dialogue, tokenizer, seq_length)
                    except ValueError as e:
                        errors.append({"id":rid, "language":lang, "reason":str(e)})
                        continue
                    stats["encoded"] += 1
                    stats["truncated_assistants"] += ASSISTANT_END_ID not in encoded["input_ids"]
                    stats["assistant_targets"] += sum(t != IGNORE_INDEX for t in encoded["labels"])
                    buffer.append(encoded)
                    if len(buffer) >= 128:
                        parquet.write_table(pa.Table.from_pylist(buffer,schema=SCHEMA))
                        buffer.clear()
                if len(seen) % 2500 == 0:
                    print(f"Checked {len(seen)} rows", flush=True)
            if buffer:
                parquet.write_table(pa.Table.from_pylist(buffer,schema=SCHEMA))
        report = {"languages":langs,"errors":errors}
        print(json.dumps({"languages":langs,"errors_count":len(errors)},indent=2), flush=True)
        args.output.with_name(args.output.name+"-audit.json").write_text(json.dumps(report, indent=2)+"\n")
        if errors or any(c["rows"]!=15000 or c["encoded"] != 15000 for c in langs.values()):
            raise ValueError("Missing or unencodable dialogues. See ID-level audit. No training cache published.")
        dataset = Dataset.from_parquet(str(work/"train.parquet"), cache_dir=str(work/"hf-cache"))
        dataset.save_to_disk(str(st/"dataset"))
        tokenizer.save_pretrained(st/"tokenizer")
        assert_hash(st/"tokenizer"/"tokenizer.json", TOKENIZER_SHA)
        assert_hash(st/"tokenizer"/"chat_template.jinja", template_hash)
        manifest = {"recipe":"wildchat-annotated-cited", "sources":source_info, "dialogues_sha256":dialogue_hash.hexdigest(),
            "chat_template_sha256":template_hash, "chat_template_revision":TEMPLATE_REVISION, "tokenizer_sha256":TOKENIZER_SHA,
            "dataset_sha256":{p.name:file_hash(p) for p in sorted((st/"dataset").iterdir())},
            "model":BASE_MODEL, "model_revision":BASE_REVISION,"sequence_length":seq_length,
            "counts":{f"{lang}_instruction":v["encoded"] for lang,v in langs.items()},
            "assistant_targets":sum(v["assistant_targets"] for v in langs.values()),
            "audit":langs}
        (st/"sft.json").write_text(json.dumps(manifest,indent=2)+"\n")
        st.rename(args.output)
        print(f"Published {len(dataset)} rows to {args.output}", flush=True)

if __name__ == "__main__":
    main()

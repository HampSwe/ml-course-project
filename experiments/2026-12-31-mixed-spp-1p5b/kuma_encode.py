"""Encode selected DLAB shards on an interactive worker and check spans on CUDA."""

import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from encode_dlab import (
    CONTENT,
    EOS,
    LENGTH,
    MARKER,
    SPEC,
    TOKENIZER,
    TOKENIZER_SHA,
    digest,
    process,
)
from tokenizers import Tokenizer


def verify(path):
    """Check all marked spans, special tokens and input lengths on the allocated device."""

    def cuda(arr):
        return torch.tensor(
            arr.to_numpy(zero_copy_only=False), device="cuda", dtype=torch.int64
        )

    with pq.ParquetFile(path) as reader:
        for b in reader.iter_batches(
            batch_size=4096,
            use_threads=False,
            columns=[
                "tokens",
                "insertion",
                "position",
                "text_tokens",
                "reflection_tokens",
            ],
        ):
            pos = cuda(b["position"])
            raw = cuda(b["text_tokens"])
            reply = cuda(b["reflection_tokens"])
            base = b["tokens"]
            ins = b["insertion"]
            offsets = cuda(base.offsets)
            extra = cuda(ins.offsets)
            if not all(
                (
                    torch.all(cuda(base.values)[offsets[1:] - 1] == EOS),
                    torch.all(cuda(ins.values)[extra[:-1]] == MARKER),
                    torch.all(offsets.diff() == raw.clamp(max=CONTENT) + 1),
                    torch.all(extra.diff() == torch.minimum(reply, LENGTH - pos) + 1),
                    torch.all((pos > 0) & (pos < offsets.diff() - 1)),
                    torch.all(
                        (offsets.diff() + extra.diff()).clamp(max=LENGTH)
                        == (raw.clamp(max=CONTENT) + reply + 2).clamp(max=LENGTH)
                    ),
                )
            ):
                raise ValueError("Cached spans do not match tokenizer lengths")


def main():
    root = Path(os.environ["RUN"])
    if not torch.cuda.is_available() or digest(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Need the allocated CUDA device and pinned tokenizer")
    receipt = json.loads(Path(__file__).with_name("dlab-shards.json").read_text())
    if (
        receipt["revision"] != SPEC["revision"]
        or receipt["repository"] != SPEC["repository"]
    ):
        raise ValueError("Unexpected DLAB release")
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_padding()
    tok.no_truncation()
    reserved = {k for k, t in tok.get_added_tokens_decoder().items() if t.special}
    for i in map(int, sys.argv[1:]):
        spec = receipt["files"][i - 1]
        name = Path(spec["path"]).name
        src = root / "dlab" / name
        dst = root / "dlab-tokens" / name
        if dst.exists() or digest(src) != spec["sha256"]:
            raise ValueError(f"Existing output or changed input for {name}")
        print("Encoding", name, flush=True)
        process(src, dst, tok, reserved)
        verify(dst)
        checksum = digest(dst)
        dst.with_suffix(".sha256").write_text(f"{checksum}  {name}\n")
        print("Verified", name, checksum, flush=True)


if __name__ == "__main__":
    main()

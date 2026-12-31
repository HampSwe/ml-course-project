"""Memory-mapped marked articles and language-specific packed ordinary windows."""

from pathlib import Path

import numpy as np
import pyarrow as pa

from spp_mvp.training import ASSISTANT_START, ASSISTANT_START_ID, Sample, file_hash

LANGUAGES = ("en", "fr", "tr", "ar")
SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("tokens", pa.list_(pa.uint32())),
        ("position", pa.uint16()),
        ("reflection_1p", pa.string()),
        ("unsafe", pa.bool_()),
    ]
)


def _encode(tokenizer, text):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return getattr(encoded, "ids", encoded)


class MarkedStream:
    def __init__(self, table, plan, tokenizer):
        self.ids, self.tokens, self.positions, self.replies, _ = table.columns
        self.length = plan["sequence_length"]
        self.limit = plan["article_content_limit"]
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        doc_id = self.ids[index].as_py()
        language, _, key = doc_id.partition(":")
        article = self.tokens[index].values.to_numpy()
        pos = self.positions[index].as_py()
        if (
            language not in LANGUAGES
            or not key
            or not 0 < pos < len(article) - 1 <= self.limit
            or article[-1] != 2
        ):
            raise ValueError(f"Invalid cached article or insertion point: {doc_id}")
        if self.tokenizer is None:
            return Sample(article, language=language, doc_id=doc_id)

        reply = _encode(self.tokenizer, self.replies[index].as_py())
        if not reply:
            raise ValueError(f"Empty reflection: {doc_id}")
        insert = np.asarray(
            [ASSISTANT_START_ID, *reply[: self.length - pos]], dtype=np.uint32
        )
        tokens = np.concatenate((article[:pos], insert, article[pos:]))[
            : self.length + 1
        ]
        # Shifted labels predict the reply and, when it fits, the first
        # resumed article token. The lookahead supplies a target only.
        span = (pos, min(self.length, pos + len(insert)))
        return Sample(tokens, span, language=language, doc_id=doc_id)


class OrdinaryStream:
    def __init__(self, root, plan):
        self.length = plan["sequence_length"]
        self.count = plan["ordinary_per_epoch"]
        windows = plan["ordinary_windows"]
        if set(windows) != set(LANGUAGES) or sum(windows.values()) != self.count:
            raise ValueError("Inconsistent ordinary window counts")
        self.parts = []
        for lang in LANGUAGES:
            path = root / f"ordinary-{lang}.bin"
            count = windows[lang]
            if count < 0 or path.stat().st_size != 4 * (count * self.length + 1):
                raise ValueError(f"Unexpected packed stream length: {path}")
            self.parts.append((lang, count, np.memmap(path, dtype="<u4", mode="r")))

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        for lang, count, tokens in self.parts:
            if index < count:
                start = index * self.length
                return Sample(tokens[start : start + self.length + 1], language=lang)
            index -= count
        raise IndexError(index)


def cached_streams(run_dir, plan, tokenizer, reflections):
    """Verify the cache, then lazily expose one pass for the requested arm."""
    root = Path(run_dir)
    if (
        plan["recipe"] != "mixed-spp-1p5b"
        or plan["sequence_length"] != 2048
        or plan["article_content_limit"] != 1919
    ):
        raise ValueError("Unexpected mixed training recipe or context limits")
    required = {"marked.arrow", *(f"ordinary-{lang}.bin" for lang in LANGUAGES)}
    if not required.issubset(plan["files"]):
        raise ValueError("Missing mixed stream checksums")
    for name, digest in plan["files"].items():
        if Path(name).name != name or file_hash(root / name) != digest:
            raise ValueError(f"Mixed cache checksum mismatch: {name}")
    if reflections and _encode(tokenizer, ASSISTANT_START) != [ASSISTANT_START_ID]:
        raise ValueError("Wrong Apertus assistant marker")
    with pa.memory_map(str(root / "marked.arrow"), "r") as source:
        table = pa.ipc.open_file(source).read_all()
    if (
        table.schema != SCHEMA
        or len(table) != plan["marked_per_epoch"]
        or any(column.null_count for column in table.columns)
    ):
        raise ValueError("Invalid mixed marked cache schema, row count or nulls")
    marked = MarkedStream(table, plan, tokenizer if reflections else None)
    return marked, OrdinaryStream(root, plan)

"""Shared, memory-mapped English samples for both mid-training arms."""

from contextlib import contextmanager

import numpy as np
import pyarrow as pa

from spp_mvp.training import Sample, file_hash

SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("tokens", pa.list_(pa.uint32())),
        ("position", pa.uint16()),
        ("insertion", pa.list_(pa.uint32())),
    ]
)


@contextmanager
def cache_writer(path):
    """Write marked documents first, then packed windows including one lookahead."""
    rows = []
    with pa.ipc.new_file(str(path), SCHEMA) as writer:

        def flush():
            writer.write_batch(pa.record_batch(list(zip(*rows)), schema=SCHEMA))
            rows.clear()

        def append(tokens, doc_id=None, position=None, insertion=None):
            rows.append((doc_id, tokens, position, insertion))
            if len(rows) == 1024:
                flush()

        yield append
        if rows:
            flush()


class EnglishStream:
    def __init__(self, table, length, reflections):
        self.ids, self.tokens, self.positions, self.insertions = table.columns
        self.length = length
        self.reflections = reflections

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        doc_id = self.ids[index].as_py()
        tokens = self.tokens[index].values.to_numpy()
        span = None
        if self.reflections:
            pos = self.positions[index].as_py()
            insert = self.insertions[index].values.to_numpy()
            tokens = np.concatenate((tokens[:pos], insert, tokens[pos:]))[
                : self.length + 1
            ]
            span = (pos, min(self.length, pos + len(insert)))
        return Sample(tokens, span, language="en" if doc_id else None, doc_id=doc_id)


def cached_streams(path, plan, reflections):
    if file_hash(path) != plan["tokens_sha256"]:
        raise ValueError("English token cache checksum mismatch")
    with pa.memory_map(str(path), "r") as source:
        table = pa.ipc.open_file(source).read_all()
    marked = plan["marked_sequences"]
    if table.schema != SCHEMA or len(table) != marked + plan["compact_sequences"]:
        raise ValueError("Unexpected English token cache schema or sample count")
    length = plan["sequence_length"]
    return (
        EnglishStream(table.slice(0, marked), length, reflections),
        EnglishStream(table.slice(marked), length, False),
    )

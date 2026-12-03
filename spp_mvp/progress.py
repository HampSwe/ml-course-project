"""Plain-text progress for annotation commands and redirected logs."""

import sys
from datetime import timedelta
from math import ceil
from time import monotonic


class AnnotationProgress:
    def __init__(self, label, total, initial=0):
        if not 0 <= initial <= total:
            raise ValueError("Initial progress must be between zero and the total")
        self.label = label
        self.total = total
        self.initial = initial
        self.done = initial
        self.failed = 0
        self.tokens = {}

    def record_tokens(self, language, input_tokens, output_tokens):
        if input_tokens is None or output_tokens is None:
            return
        inputs, outputs, requests = self.tokens.get(language, (0, 0, 0))
        self.tokens[language] = (
            inputs + input_tokens, outputs + output_tokens, requests + 1
        )

    def __enter__(self):
        self.started = self.last_report = monotonic()
        self._report("started", self.started)
        return self

    def advance(self, *, failed=False):
        if failed:
            self.failed += 1
        else:
            self.done += 1
        now = monotonic()
        processed = self.done + self.failed
        if processed < self.total and (
            processed == self.initial + 1 or now - self.last_report >= 10
        ):
            self._report("running", now)

    def __exit__(self, exc_type, _exception, _traceback):
        self._report("finished" if exc_type is None else "stopped", monotonic())

    def _report(self, status, now):
        self.last_report = now
        elapsed = now - self.started
        processed = self.done + self.failed
        left = self.total - processed
        rate = (processed - self.initial) / elapsed if elapsed else 0
        if left == 0:
            eta = "0:00:00"
        elif rate:
            eta = str(timedelta(seconds=ceil(left / rate)))
        else:
            eta = "--"
        existing = f" ({self.initial} existing)" if self.initial else ""
        token_report = ""
        if elapsed:
            for language, (inputs, outputs, requests) in sorted(self.tokens.items()):
                token_report += (
                    f" | {language}: {requests} responses with usage, "
                    f"{inputs:,} input / {outputs:,} output tokens, "
                    f"{inputs / elapsed:.1f} input / {outputs / elapsed:.1f} "
                    "output tok/s (stage wall time)"
                )
        print(
            f"{self.label} | {status} | {self.done}/{self.total} done{existing} | "
            f"{left} left | {self.failed} failed | {rate * 60:.1f} items/min | "
            f"elapsed {timedelta(seconds=int(elapsed))} | ETA {eta}{token_report}",
            file=sys.stderr,
            flush=True,
        )

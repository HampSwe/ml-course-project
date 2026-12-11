"""Measure warmup and steady-state training without synchronizing every step."""

import time

import torch
from transformers import TrainerCallback


class TrainingPerformance(TrainerCallback):
    def __init__(self, exposure, warmup_steps):
        if warmup_steps < 0:
            raise ValueError("Warmup steps must be nonnegative")
        self.exposure = exposure
        self.warmup_steps = warmup_steps
        self.start = self.window_start = self.end = None
        self.initial_tokens = self.initial_samples = 0
        self.finished_steps = 0

    def _synchronize(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

    def _start_window(self):
        self._synchronize()
        self.window_start = time.monotonic()
        self.initial_tokens = self.exposure.input_tokens
        self.initial_samples = self.exposure.samples

    def on_train_begin(self, args, state, control, **kwargs):
        self._synchronize()
        self.start = time.monotonic()
        if self.warmup_steps == 0:
            self._start_window()

    def on_step_end(self, args, state, control, **kwargs):
        self.finished_steps = state.global_step
        if state.global_step == self.warmup_steps:
            self._start_window()

    def on_train_end(self, args, state, control, **kwargs):
        self._synchronize()
        self.end = time.monotonic()

    def report(self):
        if self.end is None or self.window_start is None:
            raise ValueError("The timed training window did not complete")
        elapsed = self.end - self.window_start
        return {
            "warmup_steps": self.warmup_steps,
            "measured_optimizer_steps": self.finished_steps - self.warmup_steps,
            "training_wall_seconds": self.end - self.start,
            "steady_wall_seconds": elapsed,
            "rank_input_tokens_in_window": self.exposure.input_tokens
            - self.initial_tokens,
            "rank_samples_in_window": self.exposure.samples - self.initial_samples,
            "optimizer_steps_per_second": (self.finished_steps - self.warmup_steps)
            / elapsed,
            "note": "CUDA synchronized only at window boundaries. Includes data/host/communication gaps; not pure CUDA compute time. Outer job timing must also include setup and export.",
        }

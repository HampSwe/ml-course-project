"""Quarterly development checks for the matched Apertus experiment."""

import hashlib
import json
import math
import re
from pathlib import Path

import torch
from eval_mixed import annotation_nll, ordinary_nll
from transformers import TrainerCallback
from validation import (
    check_ordinary_shapes,
    check_shapes,
    load_ordinary_validation,
    load_validation,
)

from spp_mvp.checkpoints import evaluate_checkpoint
from spp_mvp.evaluation import save_json

HERE = Path(__file__).resolve().parent


def rows(counts, values):
    return [
        {"source": src, "language": lang, **n, "nll_per_token": values[src, lang]}
        for (src, lang), n in counts.items()
    ]


def check_rows(record, expected):
    if len(record) != len(expected):
        raise ValueError("Missing or extra validation groups")
    for row, ((src, lang), counts) in zip(record, expected.items()):
        value = row["nll_per_token"]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or row
            != {"source": src, "language": lang, **counts, "nll_per_token": value}
        ):
            raise ValueError("Invalid validation result or token denominator")


class MixedValidation(TrainerCallback):
    """Use live weights at odd quarters. The following full save seals the reports."""

    def __init__(self, trainer, tokenizer, args, plan, identity, checkpoint_identity):
        self.trainer = trainer
        self.tokenizer = tokenizer
        self.root = args.run_dir
        self.output = args.output_dir
        self.tracking_name = args.run_name if getattr(args, "wandb", False) else None
        self.plan = plan
        self.identity = identity
        self.checkpoint_identity = checkpoint_identity
        self.steps = identity["eval_steps"]
        self.saves = identity["keep_full_steps"]
        self.history = []
        self.groups = None
        self.run_digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    def _load(self):
        if self.groups is not None:
            return
        groups = load_validation(self.root, self.plan, self.tokenizer)
        articles = load_ordinary_validation(self.root, self.plan, self.tokenizer)
        self.counts = check_shapes(groups)
        self.article_counts = check_ordinary_shapes(articles)
        for name, counts in (
            ("validation-check.json", self.counts),
            ("ordinary-validation-check.json", self.article_counts),
        ):
            receipt = json.loads((HERE / name).read_bytes())
            expected = [
                {"source": src, "language": lang, **n}
                for (src, lang), n in counts.items()
            ]
            if (
                receipt["validation_sha256"] != self.plan["validation_sha256"]
                or receipt["groups"] != expected
            ):
                raise ValueError(f"Validation data differ from {name}")
            if name == "ordinary-validation-check.json":
                ids = "".join(
                    s.doc_id + "\n" for group in articles.values() for s in group
                )
                if (
                    hashlib.sha256(ids.encode()).hexdigest()
                    != receipt["ordered_ids_sha256"]
                ):
                    raise ValueError("Ordinary validation IDs changed")
        self.groups, self.articles = groups, articles

    def _binding(self, step, sealed=None):
        binding = {
            "arm": "plain" if self.identity["arm"] == "baseline" else "reflections",
            "step": step,
            "run_sha256": self.run_digest,
            "plan_sha256": self.identity["inputs_sha256"]["plan"],
            "validation_sha256": self.plan["validation_sha256"],
            "model_revision": self.identity["model_revision"],
        }
        if step in self.saves:
            checkpoint = self.output / f"checkpoint-{step}"
            if (
                sealed is not None
                and not checkpoint.exists()
                and not checkpoint.is_symlink()
            ):
                # A cold restore may have only the current full checkpoint. Its
                # verified receipt also seals the earlier validation bindings.
                hashes = sealed["identity"]["weights_sha256"]
                if set(hashes) != {"model.safetensors"} or not re.fullmatch(
                    "[0-9a-f]{64}", hashes["model.safetensors"]
                ):
                    raise ValueError("Invalid archived weight digest")
                binding["weights_sha256"] = hashes
            else:
                binding["weights_sha256"] = self.checkpoint_identity(checkpoint, step)[
                    "weights_sha256"
                ]
        elif step == 0:
            binding["weights_sha256"] = self.identity["base_hashes"]
        else:
            binding["live_after_step"] = max(s for s in [0, *self.saves] if s < step)
        return binding

    def _record(self, step, sealed=None):
        self._load()
        if self.steps[len(self.history)] != step:
            raise ValueError(f"Unexpected validation step {step}")
        path = self.output / "eval" / f"step-{step}.json"
        binding = self._binding(step, sealed)
        if path.is_symlink():
            raise ValueError("Refusing a symlinked validation report")
        existing = json.loads(path.read_bytes()) if path.exists() else None
        if existing is not None and existing.get("identity") != binding:
            raise ValueError(f"Wrong validation identity at step {step}")
        if sealed is not None:
            # A resume cannot reconstruct a prior live model. Restore only the
            # report captured by the checkpoint, never score it with later weights.
            record = sealed
            if existing is not None and existing != sealed:
                raise ValueError(f"Report differs from sealed history at step {step}")
        elif existing is not None and (step == 0 or step in self.saves):
            record = existing
        else:
            # An interrupted segment can leave an unsealed odd-quarter report.
            # Recompute it when the optimizer reaches that point again.
            record = {
                "identity": binding,
                "groups": rows(
                    self.counts, annotation_nll(self.trainer.model, self.groups)
                ),
                "ordinary_groups": rows(
                    self.article_counts, ordinary_nll(self.trainer.model, self.articles)
                ),
            }
        if (
            set(record) != {"identity", "groups", "ordinary_groups"}
            or record["identity"] != binding
        ):
            raise ValueError(f"Wrong validation record at step {step}")
        check_rows(record["groups"], self.counts)
        check_rows(record["ordinary_groups"], self.article_counts)
        if existing != record:
            save_json(path, record)
        if self.tracking_name:
            from mixed_tracking import log_validation

            log_validation(self.tracking_name, record)
        self.history.append(record)

    def _run(self, step, prior=()):
        error = [None]
        if self.trainer.is_world_process_zero():
            try:

                def evaluate(_path, current):
                    if prior or not self.history:
                        required = [s for s in self.steps if s < current]
                        if len(prior) != len(required) or any(
                            not isinstance(r, dict) for r in prior
                        ):
                            raise ValueError("Incomplete sealed validation history")
                        for earlier, report in zip(required, prior):
                            self._record(earlier, report)
                    # A transient Slurm restart replays the sealed reports
                    # above without scoring another point between quarters.
                    if current in self.steps:
                        self._record(current)

                evaluate_checkpoint(evaluate, None, step, self.trainer.model)
            except Exception as exc:  # noqa: BLE001 - notify every worker
                error[0] = f"{type(exc).__name__}: {exc}"
        if self.trainer.args.world_size > 1:
            torch.distributed.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(f"Mixed validation failed: {error[0]}")

    def start(self, resume_receipt):
        if resume_receipt is None:
            self._run(0)
        else:
            self._run(
                resume_receipt["step"], resume_receipt["state"]["validation_history"]
            )

    def before_save(self, step):
        if self.trainer.is_world_process_zero() and [
            r["identity"]["step"] for r in self.history
        ] != [s for s in self.steps if s < step]:
            raise ValueError("Refusing to seal incomplete validation history")
        return list(self.history)

    def on_step_end(self, args, state, control, **kwargs):
        if (
            state.global_step in self.steps
            and state.global_step not in self.saves
            and state.global_step > 0
            and not control.should_save
        ):
            self._run(state.global_step)
        return control

    def on_save(self, args, state, control, **kwargs):
        # A timer can land on an odd quarter. Like a permanent save, seal only
        # the earlier reports, then score this update once. A cold restart
        # from this checkpoint can reconstruct that same score from its model.
        if state.global_step in self.steps:
            self._run(state.global_step)
        return control

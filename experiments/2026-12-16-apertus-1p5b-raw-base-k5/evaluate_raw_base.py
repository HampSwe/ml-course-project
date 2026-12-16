"""Stage the unchanged Apertus 1.5B base and run the frozen five-seed eval."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil

from scripts import kuma_continuous as continuous
from scripts.kuma_matched_records import digest, read_json, verify
from spp_mvp.evaluation import MINIONESE_REVISION, load_minionese, save_json

MODEL = "raw-base"
REFERENCE = "sft-only"
GREEDY_REPORT_SHA256 = "6b83dea317f9466631026b13a1728e1e53744c05136ff730074543b35bf3064d"
SCRIPTS = ("run_k5.py", "seeded_evaluation.py", "pooled_eval.py")


def link_file(source, target, checksum):
    verify(source, checksum)
    if not target.exists():
        os.link(source, target)
    if not target.samefile(source):
        raise ValueError(f"Unexpected snapshot file: {target}")


def check_protocol(plan):
    import run_k5 as k5
    from transformers import AutoTokenizer

    continuous.verify({"code_sha": plan["evaluation_checkout"]})
    if tuple(plan["seeds"]) != k5.SEEDS or plan["decoding"] != k5.DECODING:
        raise ValueError("The sampled decoding settings differ from the SFT evaluation")
    if (
        plan["judge_model"] != k5.judge.JUDGE
        or hashlib.sha256(k5.judge.REFUSAL_RUBRIC.encode()).hexdigest() != plan["rubric_hash"]
    ):
        raise ValueError("The refusal judge or rubric differs from the raw greedy run")
    items = load_minionese(Path(plan["benchmark"]))
    if len(items) != 1536 or k5.judge.digest(items) != plan["items_hash"]:
        raise ValueError("Unexpected release or ordering of Minionese prompts")
    key = Path(plan["judge_key_file"])
    if not key.is_file() or key.stat().st_mode & 0o777 != 0o600 or not key.stat().st_size:
        raise ValueError("Expected the existing private judge credential")
    checkpoint = Path(plan["checkpoint"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if (
        not isinstance(tokenizer.chat_template, str)
        or tokenizer.chat_template != (checkpoint / "chat_template.jinja").read_text()
        or "<SPECIAL_68>" not in tokenizer.get_vocab()
        or tokenizer.eos_token_id is None
    ):
        raise ValueError("The raw checkpoint does not load the frozen cited chat template")
    return k5, items


def prepare(run, original, prior):
    if run.stat().st_mode & 0o077 or (run / "inputs.json").exists():
        raise ValueError("Expected a new private evaluation root")
    report = original / "safety" / "base" / "report.json"
    verify(report, GREEDY_REPORT_SHA256)
    raw = read_json(report)["manifest"]
    prior_inputs_path = prior / "inputs.json"
    prior_inputs = read_json(prior_inputs_path)
    reference_model = prior_inputs["models"][REFERENCE]
    if (
        raw["do_sample"] is not False
        or raw["items_hash"] != prior_inputs["items_hash"]
        or raw["template_hash"] != reference_model["checkpoint_hashes"]["chat_template.jinja"]
        or raw["max_new_tokens"] != prior_inputs["decoding"]["max_new_tokens"]
    ):
        raise ValueError("Raw base provenance disagrees with the shared evaluation inputs")

    checkpoint = run / "model"
    checkpoint.mkdir(exist_ok=True)
    checkpoint_hashes = raw["checkpoint_hashes"] | {"chat_template.jinja": raw["template_hash"]}
    for name, checksum in checkpoint_hashes.items():
        source_dir = original if name == "chat_template.jinja" else original / "models" / "base"
        link_file(source_dir / name, checkpoint / name, checksum)
    for name in SCRIPTS:
        verify(prior / name, prior_inputs["source_hashes"][name])
        shutil.copyfile(prior / name, run / name)
        verify(run / name, prior_inputs["source_hashes"][name])

    reference = run / REFERENCE
    reference.mkdir(exist_ok=True)
    reference_hashes = {}
    for seed in prior_inputs["seeds"]:
        name = f"{REFERENCE}_s{seed}.json"
        path = prior / REFERENCE / name
        saved = read_json(path)
        if (
            saved["generation"] != {
                "seed": seed,
                "minionese_revision": MINIONESE_REVISION,
                **prior_inputs["decoding"],
            }
            or saved["judge_model"] != raw["judge_model"]
            or saved["refusal_rubric_sha256"] != raw["rubric_hash"]
            or len(saved["results"]) != 1536
        ):
            raise ValueError(f"Prior SFT-only labels do not match the frozen protocol: {path}")
        reference_hashes[name] = digest(path)
        link_file(path, reference / name, reference_hashes[name])

    plan = {
        **{key: prior_inputs[key] for key in (
            "benchmark", "items_hash", "judge_key_file", "evaluation_checkout",
            "sampling_revision", "seeds", "decoding",
        )},
        "checkpoint": str(checkpoint),
        "checkpoint_hashes": checkpoint_hashes,
        "judge_model": raw["judge_model"],
        "rubric_hash": raw["rubric_hash"],
        "greedy_report_sha256": GREEDY_REPORT_SHA256,
        "prior_inputs_sha256": digest(prior_inputs_path),
        "reference_label_hashes": reference_hashes,
        "source_hashes": {
            name: digest(run / name)
            for name in (*SCRIPTS, "evaluate_raw_base.py", "evaluate.sbatch")
        },
    }
    check_protocol(plan)
    save_json(run / "inputs.json", plan)
    print("Preflight verified raw base, cited template, ordered prompts and all five matching SFT-only label sets.", flush=True)


def evaluate(run):
    import torch

    with (run / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read_json(run / "inputs.json")
        for name, checksum in plan["source_hashes"].items():
            verify(run / name, checksum)
        checkpoint = Path(plan["checkpoint"])
        for name, checksum in plan["checkpoint_hashes"].items():
            verify(checkpoint / name, checksum)
        for name, checksum in plan["reference_label_hashes"].items():
            verify(run / REFERENCE / name, checksum)
        k5, items = check_protocol(plan)
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("Expected one BF16 GPU")
        print(f"Raw base: {torch.cuda.get_device_name(0)} with seeds {k5.SEEDS}", flush=True)
        for seed in k5.SEEDS:
            k5.generate(checkpoint, items, run / MODEL / f"seed-{seed}", seed)
        for seed in k5.SEEDS:
            rows = read_json(run / MODEL / f"seed-{seed}" / "generations.json")
            k5.score(run, MODEL, items, seed, rows, Path(plan["judge_key_file"]))
        k5.aggregate(run, MODEL)
        k5.aggregate(run, MODEL, REFERENCE)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("prepare")
    preflight.add_argument("run", type=Path)
    preflight.add_argument("original", type=Path)
    preflight.add_argument("prior", type=Path)
    work = commands.add_parser("evaluate")
    work.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run.resolve(), args.original.resolve(), args.prior.resolve())
    else:
        evaluate(args.run.resolve())


if __name__ == "__main__":
    main()

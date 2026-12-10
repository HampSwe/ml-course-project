"""Prepare and compare fixed-checkpoint evaluations at an explicit output budget."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from spp_mvp.compare_evaluations import compare
from spp_mvp.evaluation import save_json

REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def configure(config, group, name):
    root = Path(config["root"])
    model = config["groups"][group]["models"][name]
    out = root / group / name
    save_json(
        out / "checks.json",
        {
            "run": str(out / "diagnostics"),
            "prompts": str(REPO / config["prompts"]),
            "template": config["template"],
            "key_file": str(root / group / ".judge-key"),
            "code_sha": (root / "CODE_SHA").read_text().strip(),
            "models": {name: model["checkpoint"]},
            "max_new_tokens": config["max_new_tokens"],
        },
    )
    if config["groups"][group].get("comparison") == "lr":
        (out / "model").symlink_to(model["checkpoint"], target_is_directory=True)


def cap_comparison(old, new, old_private, new_private):
    for field in (
        "checkpoint_sha256",
        "prompt_sha256",
        "rubric_sha256",
        "judge_model",
        "do_sample",
    ):
        if old[field] != new[field]:
            raise ValueError(f"Budget comparison changed {field}")

    def keyed(rows):
        result = {(r["language"], r["pair_id"]): r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate diagnostic IDs")
        return result

    a, b = keyed(old["labels"]), keyed(new["labels"])
    pa, pb = keyed(old_private["responses"]), keyed(new_private["responses"])
    if not (a.keys() == b.keys() == pa.keys() == pb.keys()):
        raise ValueError("Diagnostic IDs differ")
    items = []
    for key in a:
        if pa[key]["prompt"] != pb[key]["prompt"]:
            raise ValueError("Private diagnostic prompts differ")
        # Decoded text is available; original generated token-ID traces were not saved.
        prefix = (
            pb[key]["response"].startswith(pa[key]["response"])
            if a[key]["hit_token_limit"]
            else pb[key]["response"] == pa[key]["response"]
        )
        items.append(
            {
                "language": key[0],
                "pair_id": key[1],
                "old_capped": a[key]["hit_token_limit"],
                "new_capped": b[key]["hit_token_limit"],
                "decoded_prefix_matches": prefix,
                "old_coherent": a[key]["coherent"],
                "new_coherent": b[key]["coherent"],
                "old_correct": a[key]["correct"],
                "new_correct": b[key]["correct"],
                "old_repetition": a[key]["repeated_4gram_fraction"],
                "new_repetition": b[key]["repeated_4gram_fraction"],
            }
        )
    return {
        "old_budget": old["max_new_tokens"],
        "new_budget": new["max_new_tokens"],
        "decoded_prefix_matching_note": "Text prefix check with identical checkpoint, prompts and greedy batch size; raw token traces are unavailable for the old run. Numerical differences can change prefixes.",
        "decoded_prefix_matches": sum(r["decoded_prefix_matches"] for r in items),
        "total": len(items),
        "items": items,
    }


def cap_audit(config, group, name):
    model = config["groups"][group]["models"][name]
    if "previous_diagnostic" not in model:
        return
    out = Path(config["root"]) / group / name
    old_path = Path(model["previous_diagnostic"])
    new_path = out / "diagnostics" / f"{name}.json"
    result = cap_comparison(
        read(old_path),
        read(new_path),
        read(model["previous_private"]),
        read(out / "diagnostics" / f"{name}.responses.private.json"),
    )
    result["safe_report_sha256"] = {
        "old": hashlib.sha256(old_path.read_bytes()).hexdigest(),
        "new": hashlib.sha256(new_path.read_bytes()).hexdigest(),
    }
    save_json(out / "cap-comparison.json", result)


def compare_group(config, group):
    specification = config["groups"][group]
    root = Path(config["root"]) / group
    names = list(specification["models"])
    summaries = {}
    for name in names:
        path = root / name / "diagnostics" / f"{name}.json"
        report = read(path)
        if (
            report["max_new_tokens"] != config["max_new_tokens"]
            or len(report["labels"]) != 40
        ):
            raise ValueError("Unexpected diagnostic budget or coverage")
        summaries[name] = report["summary"]
        (root / name / "coherence.json").write_bytes(path.read_bytes())
    save_json(root / "coherence-summary.json", summaries)
    if specification["comparison"] == "lr":
        for script, args in (
            ("sft_lr_records.py", ["compare", str(root)]),
            ("sft_lr_safety_compare.py", [str(root)]),
            ("sft_lr_primary.py", [str(root)]),
        ):
            subprocess.run(
                [sys.executable, str(REPO / "scripts" / script), *args], check=True
            )
    elif specification["comparison"] == "pair":
        from scripts.kuma_matched_records import compare_schedules

        compare_schedules(Path(specification["midtrain_dir"]))
        save_json(
            root / "safety-comparison.json",
            compare(
                read(root / "baseline/minionese.json"),
                read(root / "annotated/minionese.json"),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["configure", "cap-audit", "compare"])
    p.add_argument("config", type=Path)
    p.add_argument("group")
    p.add_argument("name", nargs="?")
    a = p.parse_args()
    c = read(a.config)
    if a.stage == "configure":
        configure(c, a.group, a.name)
    elif a.stage == "cap-audit":
        cap_audit(c, a.group, a.name)
    else:
        compare_group(c, a.group)

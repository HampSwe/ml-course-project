"""Log only approved validation aggregates, using one resumable run per arm."""

import os

ENTITY = "multisafe_epfl"
PROJECT = "mixed-spp-1p5b"
COVERAGE = {
    f"{language}/{metric}": "unavailable until post-SFT evaluation"
    for language in ("en", "fr", "tr")
    for metric in ("coherence", "asr", "benign_refusal")
}


def check_destination(name):
    if (
        os.environ.get("WANDB_ENTITY") != ENTITY
        or os.environ.get("WANDB_PROJECT") != PROJECT
        or os.environ.get("WANDB_MODE") != "online"
        or os.environ.get("WANDB_RUN_ID") != name
        or not name
    ):
        raise ValueError(
            "Expected a fixed mixed training run in multisafe_epfl/mixed-spp-1p5b"
        )


def values(record):
    result = {"train/global_step": record["identity"]["step"]}
    for key in ("groups", "ordinary_groups"):
        for row in record[key]:
            lang = row["language"]
            prefix = (
                f"annotation/{row['source']}/{lang}"
                if key == "groups"
                else f"ordinary/{lang}"
            )
            for field in ("nll_per_token", "documents", "target_tokens"):
                result[f"{prefix}/{field}"] = row[field]
    if len(result) != 28:
        raise ValueError("Expected five annotation groups and four ordinary groups")
    return result


def log_validation(name, record):
    import wandb

    check_destination(name)
    run = wandb.run
    identity = record["identity"]
    if run is None:
        run = wandb.init(
            entity=ENTITY,
            project=PROJECT,
            name=name,
            id=name,
            resume="allow",
            mode="online",
            force=True,
            save_code=False,
            settings=wandb.Settings(
                x_disable_stats=True, disable_git=True, console="off"
            ),
            config={
                k: identity[k]
                for k in ("arm", "run_sha256", "plan_sha256", "model_revision")
            },
        )
        if (run.entity, run.project, run.id) != (ENTITY, PROJECT, name):
            raise ValueError("Unexpected W&B run destination")
        run.define_metric("train/global_step")
        for section in ("annotation", "ordinary"):
            run.define_metric(section + "/*", step_metric="train/global_step")
        run.summary["coverage"] = {"complete": False, **COVERAGE}
        print(f"Validation run {run.url}", flush=True)
    # Replaying sealed history can fill a missing tail, never rewrite older steps.
    step = identity["step"]
    if step >= run.step:
        run.log(values(record), step=step, commit=True)

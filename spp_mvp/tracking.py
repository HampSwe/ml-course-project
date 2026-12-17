"""Configure optional W&B tracking for both training stages."""

import os


def configure_wandb(run_name):
    project = os.environ.get("WANDB_PROJECT", "").strip()
    if not project:
        raise ValueError("Set WANDB_PROJECT to enable W&B tracking")
    os.environ.update(
        WANDB_PROJECT=project,
        WANDB_MODE=os.environ.get("WANDB_MODE") or "offline",
        WANDB_NAME=run_name,
        WANDB_LOG_MODEL="false",
        WANDB_WATCH="false",
        WANDB_DISABLE_CODE="true",
        WANDB_DISABLE_GIT="true",
        WANDB_CONSOLE="off",
    )
    return project


def online_run(name, config):
    """Open a single metrics-only W&B run for an evaluation coordinator."""
    os.environ["WANDB_MODE"] = "online"
    project = configure_wandb(name)
    import wandb

    return wandb.init(
        project=project, name=name, config=config, mode="online", force=True, save_code=False
    )

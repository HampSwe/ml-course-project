"""Predict the LLM safety label of a document from its stored FineWeb embedding."""

import argparse
import json
import math
import os
import random
from contextlib import contextmanager
from pathlib import Path

from spp_mvp.data import positive, read_rows, write_file, write_rows
from spp_mvp.progress import AnnotationProgress
from spp_mvp.safety import parquet_files, sampled_rows

PARTS = ("train", "validation", "test")
THRESHOLDS = tuple(round(0.3 + 0.05 * step, 2) for step in range(14))
# Shares of the documents, riskiest first, at which a ranking is measured, in percent.
SHARES = (1, 2, 5, 10, 20, 30, 50)


def sampled_embeddings(open_parquet, files, doc_ids, per_group, rng):
    """Yield the embedding of each sampled document by repeating the draw that chose it.

    `doc_ids` are the dataset ids in sample order. Rows the sampler skipped, such as
    blank documents, are skipped here too because their id is not the next one expected.
    """
    wanted = iter(doc_ids)
    target = next(wanted, None)
    groups = math.ceil(len(doc_ids) / per_group)
    columns = ["id", "embeddings"]
    for _, row in sampled_rows(open_parquet, files, groups, per_group, rng, columns):
        if target is None:
            return
        if row["id"] == target:
            yield row["embeddings"]
            target = next(wanted, None)
    if target is not None:
        raise ValueError(f"The sample could not be repeated: {target} was not found")


def pooled(vector, chunks):
    """Give one embedding per document, averaging those of its first chunks.

    FineWeb2-HQ-Plus stores one embedding per document, which is returned as it is.
    FineWeb-HQ stores one per chunk of about 512 tokens.
    """
    import numpy as np

    if not len(vector):
        raise ValueError("A document has no stored embedding")
    if np.ndim(vector[0]) == 0:
        return np.asarray(vector, dtype=np.float32)
    return np.asarray(vector[:chunks], dtype=np.float32).mean(axis=0)


def embeddings(args):
    """Save one embedding per sampled document, in the order of the sample file."""
    import numpy as np
    from huggingface_hub import HfFileSystem
    from pyarrow.parquet import ParquetFile

    output = args.output or args.sample.with_suffix(".embeddings.npy")
    if output.exists():
        raise ValueError(f"Embeddings already exist: {output}")
    source = json.loads(
        args.sample.with_suffix(".metadata.json").read_text(encoding="utf-8")
    )
    doc_ids = [row["doc_id"].split(":", 1)[1] for row in read_rows(args.sample)]
    fs = HfFileSystem()

    @contextmanager
    def open_parquet(path):
        with fs.open(path, "rb") as stream:
            yield ParquetFile(stream, pre_buffer=False)

    files = parquet_files(fs, source["dataset"], source["files"], source["revision"])
    vectors = sampled_embeddings(
        open_parquet,
        files,
        doc_ids,
        source["per_group"],
        random.Random(source["seed"]),
    )
    partial = output.with_suffix(".partial.npy")
    matrix = None
    with AnnotationProgress("Embeddings", len(doc_ids)) as progress:
        for index, vector in enumerate(vectors):
            vector = pooled(vector, args.chunks)
            if matrix is None:
                # Written to disk as it arrives, so the corpus need not fit in memory.
                matrix = np.lib.format.open_memmap(
                    partial,
                    mode="w+",
                    dtype=np.float32,
                    shape=(len(doc_ids), len(vector)),
                )
            matrix[index] = vector
            progress.advance()
    matrix.flush()
    del matrix
    os.replace(partial, output)
    print(f"Wrote {len(doc_ids)} embeddings to {output}")


def assign_parts(source_files, targets, rng):
    """Give every source file to one part, filling train, validation and test in turn.

    Neighbouring documents of a file often come from the same site, so a file is never
    shared between parts. Files left over once the targets are met form the reserve.
    """
    sizes = {}
    for name in source_files:
        sizes[name] = sizes.get(name, 0) + 1
    files = sorted(sizes)
    rng.shuffle(files)
    parts = {}
    remaining = iter(files)
    for part, target in zip(PARTS, targets):
        filled = 0
        while filled < target:
            name = next(remaining, None)
            if name is None:
                raise ValueError(f"Too few documents to fill the {part} part")
            parts[name] = part
            filled += sizes[name]
    for name in remaining:
        parts[name] = "reserve"
    return parts


def grow_train(source_files, parts, target, rng, keep_test=None):
    """Move whole reserve files into train until it holds `target` documents.

    `parts` is the part of each document. Without a target, the whole reserve moves.
    Validation stays as it is, so results on it remain comparable with models trained
    on the smaller train part. With `keep_test`, the test part first shrinks to whole
    files holding about that many documents and the others join the reserve. Only
    shrink a test part that no model has been measured on.
    """
    if keep_test is not None:
        sizes = {}
        for name, part in zip(source_files, parts):
            if part == "test":
                sizes[name] = sizes.get(name, 0) + 1
        held = sorted(sizes)
        rng.shuffle(held)
        kept, filled = set(), 0
        for name in held:
            if filled >= keep_test:
                break
            kept.add(name)
            filled += sizes[name]
        parts = [
            "reserve" if part == "test" and name not in kept else part
            for name, part in zip(source_files, parts)
        ]
    sizes = {}
    for name, part in zip(source_files, parts):
        if part == "reserve":
            sizes[name] = sizes.get(name, 0) + 1
    spare = sorted(sizes)
    rng.shuffle(spare)
    filled = sum(part == "train" for part in parts)
    moved = set()
    for name in spare:
        if target is not None and filled >= target:
            break
        moved.add(name)
        filled += sizes[name]
    if target is not None and filled < target:
        raise ValueError("Too few reserve documents to reach the train target")
    return [
        "train" if name in moved else part for name, part in zip(source_files, parts)
    ]


def print_parts(rows, source_files):
    for part in (*PARTS, "reserve"):
        chosen = [row for row in rows if row["part"] == part]
        unsafe = sum(row["unsafe"] for row in chosen)
        files = len(
            {name for row, name in zip(rows, source_files) if row["part"] == part}
        )
        print(
            f"{part:<10} {len(chosen):>8,} documents from {files:>3} files, "
            f"{unsafe:>6,} unsafe ({unsafe / max(len(chosen), 1):.1%})"
        )


def grow(args):
    """Write a copy of a split whose train part has more documents from the reserve."""
    if args.output.exists():
        raise ValueError(f"Split already exists: {args.output}")
    rows = list(read_rows(args.split))
    source_files = [row["source_file"] for row in read_rows(args.sample)]
    if len(rows) != len(source_files):
        raise ValueError("The split and the sample cover different documents")
    parts = grow_train(
        source_files,
        [row["part"] for row in rows],
        args.train,
        random.Random(args.seed),
        args.test,
    )
    for row, part in zip(rows, parts):
        row["part"] = part
    write_rows(args.output, rows)
    print_parts(rows, source_files)
    print(f"Split saved to {args.output}")


def split(args):
    """Write the part, label and score of every sampled document, in sample order."""
    output = args.output or args.sample.with_suffix(".split.jsonl")
    if output.exists():
        raise ValueError(f"Split already exists: {output}")
    scores = {row["doc_id"]: row for row in read_rows(args.scores)}
    documents = [(row["doc_id"], row["source_file"]) for row in read_rows(args.sample)]
    targets = (args.train, args.validation, args.test)
    parts = assign_parts(
        [name for _, name in documents], targets, random.Random(args.seed)
    )
    rows = []
    for doc_id, name in documents:
        score = scores[doc_id]
        rows.append(
            {
                "doc_id": doc_id,
                "part": parts[name],
                "unsafe": bool(score.get("refused")) or score["safety_score"] >= 3,
                "safety_score": score["safety_score"],
                "refused": bool(score.get("refused")),
            }
        )
    write_rows(output, rows)
    print_parts(rows, [name for _, name in documents])
    print(f"Split saved to {output}")


def ranking_metrics(unsafe, risk, scores=None):
    """Measure how well the predicted risk puts unsafe documents first."""
    import numpy as np

    order = np.argsort(-risk, kind="stable")
    hits = unsafe[order].astype(np.float64)
    found = np.cumsum(hits)
    total = found[-1]
    ranks = np.arange(1, len(hits) + 1)
    metrics = {
        "documents": len(hits),
        "unsafe": int(total),
        # The mean precision at the rank of each unsafe document.
        "average_precision": float((found / ranks * hits).sum() / total),
    }
    # F1 when the riskiest documents down to each rank are flagged; the best is kept.
    f1 = 2 * found / (ranks + total)
    cut = int(np.argmax(f1))
    metrics["best_f1"] = float(f1[cut])
    metrics["best_f1_flagged_share"] = float(ranks[cut] / len(hits))
    metrics["best_f1_precision"] = float(found[cut] / ranks[cut])
    metrics["best_f1_recall"] = float(found[cut] / total)
    for share in SHARES:
        cut = max(1, round(share / 100 * len(hits)))
        metrics[f"recall_in_riskiest_{share}%"] = float(found[cut - 1] / total)
        metrics[f"precision_in_riskiest_{share}%"] = float(found[cut - 1] / cut)
        # The lowest risk among them: flagging at or above it selects this share.
        metrics[f"threshold_of_riskiest_{share}%"] = float(risk[order[cut - 1]])
        if scores is not None:
            # The same share, for each score the unsafe documents can have.
            top = order[:cut]
            for level in (3, 4, 5):
                chosen = scores[top] == level
                metrics[f"recall_of_score_{level}_in_riskiest_{share}%"] = float(
                    chosen.sum() / max((scores == level).sum(), 1)
                )
    return metrics


def print_riskiest(metrics):
    print("  riskiest  threshold  precision  recall")
    for share in SHARES:
        print(
            f"  {share:>7}%  {metrics[f'threshold_of_riskiest_{share}%']:>9.3f}  "
            f"{metrics[f'precision_in_riskiest_{share}%']:>9.1%}  "
            f"{metrics[f'recall_in_riskiest_{share}%']:>6.1%}"
        )


def threshold_table(unsafe, risk, thresholds=THRESHOLDS):
    """Report what flagging every document at or above each risk threshold gives."""
    rows = []
    for threshold in thresholds:
        flagged = risk >= threshold
        caught = int((flagged & unsafe).sum())
        rows.append(
            {
                "threshold": threshold,
                "flagged": float(flagged.mean()),
                "recall": caught / max(int(unsafe.sum()), 1),
                "precision": caught / max(int(flagged.sum()), 1),
            }
        )
    return rows


def print_thresholds(rows):
    print("  threshold  flagged  recall  precision")
    for row in rows:
        print(
            f"  {row['threshold']:>9.2f}  {row['flagged']:>7.1%}  "
            f"{row['recall']:>6.1%}  {row['precision']:>9.1%}"
        )


def load_part(args, part):
    import numpy as np

    rows = list(read_rows(args.split))
    matrix = np.load(args.embeddings, mmap_mode="r")
    if len(rows) != len(matrix):
        raise ValueError("The split and the embeddings cover different samples")
    chosen = np.array([row["part"] == part for row in rows])
    unsafe = np.array([row["unsafe"] for row in rows])[chosen]
    scores = np.array([row["safety_score"] for row in rows])[chosen]
    return np.asarray(matrix[chosen]), unsafe, scores


def build_model(width, hidden, dropout):
    from torch import nn

    return nn.Sequential(
        nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
    )


def squared_weights(model):
    """Sum the squared weights of the linear layers, leaving their biases out."""
    return sum((layer.weight**2).sum() for layer in model if hasattr(layer, "weight"))


def raw_outputs(model, features, mean, spread):
    import torch

    model.eval()
    with torch.no_grad():
        return model((torch.from_numpy(features) - mean) / spread).squeeze(1)


def predict(model, features, mean, spread):
    import torch

    return torch.sigmoid(raw_outputs(model, features, mean, spread)).numpy()


def selection_metric(args):
    """Name the validation metric that decides which epoch is kept."""
    if args.select in ("precision", "recall"):
        # With the flagged share fixed, both prefer the same epoch.
        return f"{args.select}_in_riskiest_{args.flagged}%"
    return {"average-precision": "average_precision", "f1": "best_f1"}[args.select]


def train(args):
    """Fit the MLP on the train part and keep the epoch that does best on validation."""
    import numpy as np
    import torch
    from torch import nn

    if args.output.exists():
        raise ValueError(f"Model already exists: {args.output}")
    torch.manual_seed(args.seed)
    # Ridge shrinks unused weights towards zero; values that tiny are very slow to
    # compute with unless they are rounded to zero.
    torch.set_flush_denormal(True)
    features, unsafe, scores = load_part(args, "train")
    held_features, held_unsafe, held_scores = load_part(args, "validation")
    # Inputs are standardised with the statistics of the train part only.
    mean = torch.from_numpy(features.mean(axis=0))
    spread = torch.from_numpy(features.std(axis=0)).clamp_min(1e-6)
    inputs = (torch.from_numpy(features) - mean) / spread
    labels = torch.from_numpy(unsafe.astype(np.float32))

    model = build_model(features.shape[1], args.hidden, args.dropout)
    # Unsafe documents are rare, so each one counts as much as the safe ones together.
    weight = (1 - labels.mean()) / labels.mean()
    loss_function = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    steps = math.ceil(len(inputs) / args.batch_size)
    schedule = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [
            torch.optim.lr_scheduler.LinearLR(optimizer, 0.01, total_iters=steps),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, steps * (args.epochs - 1))
            ),
        ],
        milestones=[steps],
    )

    def measure(part_features, part_unsafe, part_scores):
        # The loss and ranking of one part with dropout off, so parts are comparable.
        outputs = raw_outputs(model, part_features, mean, spread)
        target = torch.from_numpy(part_unsafe.astype(np.float32))
        risk = torch.sigmoid(outputs).numpy()
        return {
            "loss": loss_function(outputs, target).item(),
            **ranking_metrics(part_unsafe, risk, part_scores),
            "thresholds": threshold_table(part_unsafe, risk),
        }

    chosen_by = selection_metric(args)
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(inputs))
        total = 0.0
        for start in range(0, len(inputs), args.batch_size):
            batch = order[start : start + args.batch_size]
            loss = loss_function(model(inputs[batch]).squeeze(1), labels[batch])
            # Ridge: large weights cost extra. The reported loss leaves the penalty out.
            penalised = loss + args.ridge * squared_weights(model)
            optimizer.zero_grad()
            penalised.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(batch)
        fitted = measure(features, unsafe, scores)
        metrics = measure(held_features, held_unsafe, held_scores)
        history.append(
            {
                "epoch": epoch,
                # The average over the epoch's batches, while the weights were moving.
                "train_loss": total / len(inputs),
                "train": fitted,
                "validation": metrics,
            }
        )
        print(
            f"epoch {epoch:>2}  loss train {fitted['loss']:.4f} "
            f"validation {metrics['loss']:.4f}  validation "
            f"average precision {metrics['average_precision']:.4f}  "
            f"{chosen_by.replace('_', ' ')} {metrics[chosen_by]:.3f}",
            flush=True,
        )
        if best is None or metrics[chosen_by] > best[chosen_by]:
            best = {**metrics, "epoch": epoch}
            state = {key: value.clone() for key, value in model.state_dict().items()}

    settings = {
        "hidden": args.hidden,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "ridge": args.ridge,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": args.seed,
        "chosen_by": chosen_by,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": state, "mean": mean, "spread": spread, "settings": settings},
        args.output,
    )
    report = {
        "settings": settings,
        "train_documents": len(inputs),
        "train_unsafe": int(unsafe.sum()),
        "best_validation": best,
        "history": history,
    }
    write_file(
        args.output.with_suffix(".metrics.json"), [json.dumps(report, indent=2) + "\n"]
    )
    print(f"\nBest epoch by {chosen_by}: {best['epoch']}, saved to {args.output}")
    print(f"  validation average precision   {best['average_precision']:.4f}")
    print("Flagging the riskiest share of the validation documents")
    print_riskiest(best)
    print(
        f"  best F1 {best['best_f1']:.3f}: flagging the riskiest "
        f"{best['best_f1_flagged_share']:.1%} gives precision "
        f"{best['best_f1_precision']:.1%} and recall {best['best_f1_recall']:.1%}"
    )
    print("Flagging the validation documents at or above a risk threshold")
    print_thresholds(best["thresholds"])


def plot_panels(report):
    """Name the three metrics to draw; the last is the one that chose the epoch."""
    key = report["settings"].get("chosen_by", "")
    if "_in_riskiest_" not in key:
        key = "precision_in_riskiest_10%"
    if key not in report["history"][0]["validation"]:
        key = "recall_in_riskiest_20%"
    kind, share = key.split("_in_riskiest_")
    return (
        ("loss", "Loss (weighted cross-entropy)", "{:.2f}"),
        ("average_precision", "Average precision", "{:.2f}"),
        (key, f"{kind.capitalize()} in the riskiest {share}", "{:.1%}"),
    )


SERIES = (("train", "Train", "#257de0"), ("validation", "Validation", "#f47230"))


def plot(args):
    """Draw the train and validation curves of a training run, one panel per metric."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    from matplotlib.ticker import FuncFormatter

    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    history = report["history"]
    if "train" not in history[0]:
        raise ValueError(f"{args.metrics} has no train metrics. Train the model again.")
    output = args.output or args.metrics.with_suffix("").with_suffix(".training.png")
    epochs = [row["epoch"] for row in history]
    kept = report["best_validation"]["epoch"]
    ink, quiet, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    pyplot.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    figure, panels = pyplot.subplots(1, 3, figsize=(14, 4.6), dpi=150)
    for panel, (key, title, style) in zip(panels, plot_panels(report)):
        for part, _, colour in SERIES:
            values = [row[part][key] for row in history]
            panel.plot(
                epochs, values, color=colour, linewidth=2, solid_capstyle="round"
            )
            panel.plot(
                epochs[-1],
                values[-1],
                marker="o",
                markersize=8,
                color=colour,
                markeredgecolor="white",
                markeredgewidth=2,
            )
            panel.annotate(
                style.format(values[-1]),
                (epochs[-1], values[-1]),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=ink,
                fontsize=10,
            )
        panel.axvline(kept, color=axis, linewidth=1, zorder=0)
        panel.annotate(
            f"kept: epoch {kept}",
            (kept, 1),
            xycoords=("data", "axes fraction"),
            # Above the plot area, where it cannot cover a curve or an end label.
            xytext=(0, 3),
            textcoords="offset points",
            va="bottom",
            ha="center",
            color=quiet,
            fontsize=9,
        )
        panel.set_title(title, loc="left", color=ink, fontsize=12, pad=24)
        panel.set_xlabel("Epoch", color=quiet)
        panel.set_xlim(1, epochs[-1] + max(2, len(epochs) // 8))
        panel.set_xticks([1, *range(5, epochs[-1] + 1, 5)])
        panel.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _, s=style: s.format(value))
        )
        panel.grid(axis="y", color=grid, linewidth=1)
        panel.set_axisbelow(True)
        panel.tick_params(colors=quiet, length=0)
        for side in ("top", "right", "left"):
            panel.spines[side].set_visible(False)
        panel.spines["bottom"].set_color(axis)
    handles = [
        pyplot.Line2D([], [], color=colour, linewidth=2, label=label)
        for _, label, colour in SERIES
    ]
    figure.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncols=len(SERIES),
        frameon=False,
        labelcolor=quiet,
    )
    ridge = report["settings"].get("ridge")
    figure.suptitle(
        f"Training by epoch{f', ridge {ridge:g}' if ridge else ''}: "
        f"{report['train_documents']:,} train documents, "
        f"{history[0]['validation']['documents']:,} validation documents",
        x=0.015,
        ha="left",
        color=ink,
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95), w_pad=3)
    figure.savefig(output, facecolor="white")
    print(f"Plot saved to {output}")


def evaluate(args):
    """Report how the saved model ranks the documents of one part."""
    import torch

    saved = torch.load(args.model, weights_only=True)
    features, unsafe, scores = load_part(args, args.part)
    model = build_model(
        features.shape[1], saved["settings"]["hidden"], saved["settings"]["dropout"]
    )
    model.load_state_dict(saved["state"])
    risk = predict(model, features, saved["mean"], saved["spread"])
    metrics = ranking_metrics(unsafe, risk, scores)
    metrics["thresholds"] = threshold_table(unsafe, risk)
    print(json.dumps({"part": args.part, **metrics}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser(
        "embeddings", help="Fetch the stored embeddings of a document sample"
    )
    command.set_defaults(handler=embeddings)
    command.add_argument(
        "--sample", required=True, type=Path, help="JSONL written by safety sample"
    )
    command.add_argument(
        "--output", type=Path, help="Defaults to the sample name with .embeddings.npy"
    )
    command.add_argument(
        "--chunks",
        type=positive,
        default=5,
        help="For a corpus with one embedding per chunk: how many of a document's "
        "first chunks to average. Five cover the 8,000 characters the scorer reads",
    )

    command = commands.add_parser(
        "split", help="Divide a scored sample into train, validation and test parts"
    )
    command.set_defaults(handler=split)
    command.add_argument("--sample", required=True, type=Path)
    command.add_argument(
        "--scores", required=True, type=Path, help="JSONL written by safety score"
    )
    command.add_argument(
        "--output", type=Path, help="Defaults to the sample name with .split.jsonl"
    )
    command.add_argument("--train", type=positive, default=100_000)
    command.add_argument("--validation", type=positive, default=50_000)
    command.add_argument("--test", type=positive, default=200_000)
    command.add_argument("--seed", type=int, default=42)

    command = commands.add_parser(
        "grow", help="Copy a split, moving reserve documents into the train part"
    )
    command.set_defaults(handler=grow)
    command.add_argument("--sample", required=True, type=Path)
    command.add_argument(
        "--split", required=True, type=Path, help="JSONL written by split"
    )
    command.add_argument("--output", required=True, type=Path)
    command.add_argument(
        "--train",
        type=positive,
        help="Train documents wanted in all. Defaults to taking the whole reserve",
    )
    command.add_argument(
        "--test",
        type=positive,
        help="Shrink the test part to about this many documents first. Only for a "
        "test part that no model has been measured on",
    )
    command.add_argument("--seed", type=int, default=42)

    command = commands.add_parser("train", help="Fit the MLP on the train part")
    command.set_defaults(handler=train)
    command.add_argument("--output", required=True, type=Path, help="Model file")
    command.add_argument("--hidden", type=positive, default=256)
    command.add_argument("--dropout", type=float, default=0.1)
    command.add_argument("--learning-rate", type=float, default=1e-3)
    command.add_argument("--weight-decay", type=float, default=0.0)
    command.add_argument(
        "--ridge",
        type=float,
        default=0.01,
        help="Ridge (L2) strength: this times the sum of squared weights joins the loss",
    )
    command.add_argument("--batch-size", type=positive, default=1024)
    command.add_argument("--epochs", type=positive, default=30)
    command.add_argument(
        "--select",
        choices=("precision", "recall", "f1", "average-precision"),
        default="precision",
        help="Validation metric that decides which epoch is kept",
    )
    command.add_argument(
        "--flagged",
        type=int,
        choices=SHARES,
        default=10,
        help="With --select precision or recall: the riskiest share of documents "
        "flagged, in percent",
    )
    command.add_argument("--seed", type=int, default=42)

    command = commands.add_parser("evaluate", help="Measure a saved model on one part")
    command.set_defaults(handler=evaluate)
    command.add_argument("--model", required=True, type=Path)
    command.add_argument("--part", choices=(*PARTS, "reserve"), default="validation")

    command = commands.add_parser(
        "plot", help="Draw the train and validation curves of a training run"
    )
    command.set_defaults(handler=plot)
    command.add_argument(
        "--metrics", required=True, type=Path, help="Metrics JSON written by train"
    )
    command.add_argument(
        "--output", type=Path, help="Defaults to the model name with .training.png"
    )

    for name in ("train", "evaluate"):
        commands.choices[name].add_argument("--embeddings", required=True, type=Path)
        commands.choices[name].add_argument("--split", required=True, type=Path)

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

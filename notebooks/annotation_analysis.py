"""Data preparation and Matplotlib figures for the annotation notebook."""

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from matplotlib.ticker import PercentFormatter
from tokenizers import Tokenizer

baseline = "8aa9ca1af16446e3d28cc5daac4b441e18a83a54"
extension = "7147520a26de07b3e1a918bc2e29366f086d0974"
root = Path(__file__).resolve().parents[1]
articles = root / "datasets/terra-100k/articles"
safety = root / "runs/safety"
names = {"fr": "French", "en": "English", "tr": "Turkish"}
files = {
    "fr": "fr-hqplus-500k.scores.jsonl",
    "en": "en-hq-500k.scores.jsonl",
    "tr": "tr-hqplus-250k.scores.jsonl",
}
reflections = articles / "reflections/aiaas-deepseek-balanced.jsonl"
audit_path = (
    root / "experiments/2026-12-09-matched-reflections-seed42/analysis/reflection-audit.json"
)
audit = json.loads(audit_path.read_text())
cap = audit["text_token_allowance"]


heading = re.compile(r"^### (\d+\.\d+) (.+)$", re.MULTILINE)
charter = dict(heading.findall((articles / "constitutions/en.md").read_text()))
french = dict(heading.findall((articles / "constitutions/llm.md").read_text()))
assert len(charter) == 35 and charter.keys() == french.keys()
group_pattern = re.compile(r"\[\s*(\d+\.\d+(?:\s*[,;]\s*\d+\.\d+)*)\s*\]")


def records(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def git_text(revision, path):
    """Read a pinned file from another branch without switching the working tree."""
    return subprocess.check_output(
        ["git", "show", f"{revision}:{path}"], cwd=root, encoding="utf-8"
    )


def annotation_rows():
    """Keep the baseline selection, extra Turkish rows and EN/FR extension identifiable."""
    rows = list(records(reflections))
    assert len(rows) == 50_000
    for row in rows:
        row["collection"] = "Baseline"

    translation = git_text(baseline, "datasets/terra-100k/articles/constitutions/tr.md")
    assert dict(heading.findall(translation)).keys() == charter.keys()
    for label in ("safe", "unsafe"):
        folder = f"runs/aiaas-deepseek/tr-{label}-13828"
        ids = git_text(baseline, f"{folder}/{label}-ids.txt").splitlines()
        selected = set(ids[:12_500])
        texts = git_text(baseline, f"{folder}/reflections.jsonl")
        batch = list(map(json.loads, texts.splitlines()))
        assert len(batch) == len(set(ids)) == 13_828
        assert {row["doc_id"] for row in batch} == set(ids)
        for row in batch:
            assert row["unsafe"] == (label == "unsafe")
            row["collection"] = "Baseline" if row["doc_id"] in selected else "Extra Turkish"
        rows.extend(batch)

    path = "datasets/terra-100k/articles/reflections/aiaas-deepseek-extension-pool.jsonl"
    for line in git_text(extension, path).splitlines():
        row = json.loads(line)
        row["collection"] = "EN/FR extension"
        rows.append(row)
    return rows


def scan_scores(filename, labels, scores):
    counts = Counter()
    seen = set()
    for row in records(safety / filename):
        key, score = row["doc_id"], row["safety_score"]
        assert key not in seen and score in range(6)
        seen.add(key)
        counts[score] += 1
        if key in labels:
            assert labels[key] == row["unsafe"] == (score >= 3)
            if key in scores and scores[key] != score:
                raise ValueError(f"Conflicting scores for {key}")
            scores[key] = score
    return counts


def load_tokenizer():
    tokenizer_path = Path(
        hf_hub_download(
            "swiss-ai/Apertus-v1.1-0.5B",
            "tokenizer.json",
            revision="1b7276176e564fc0cc7d7c3b991a8d653c8b8792",
        )
    )
    for path, key in [(reflections, "reflection_sha256"), (tokenizer_path, "tokenizer_sha256")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == audit[key]
    return Tokenizer.from_file(str(tokenizer_path))


def citations(text):
    groups = group_pattern.findall(text)
    return [ref for group in groups for ref in re.findall(r"\d+\.\d+", group) if ref in charter]


def measure(rows, scores, tokenizer):
    for start in range(0, len(rows), 512):
        batch = rows[start : start + 512]
        texts = [row["reflection_1p"] for row in batch]
        encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
        for row, text, tokens in zip(batch, texts, encoded, strict=True):
            key = row["doc_id"]
            refs = citations(text)
            yield {
                "Language": names[key.split(":")[0]],
                "Collection": row["collection"],
                "Score": scores[key],
                "Articles": sorted(set(refs)),
                "Citations": len(refs),
                "Tokens": len(tokens.ids),
                "Characters": len(text),
                "Uncited": not refs,
            }


def load_data():
    """Join the frozen reflections to their scores and count the original pools separately."""
    rows = annotation_rows()
    labels = {row["doc_id"]: row["unsafe"] for row in rows}
    assert len(labels) == len(rows) == 135_084

    scores = {}
    pools = {names[lang]: scan_scores(file, labels, scores) for lang, file in files.items()}
    # Some annotations were selected from an earlier sample.
    scan_scores("terra-annotated.all-scores.jsonl", labels, scores)
    assert scores.keys() == labels.keys()
    assert {lang: sum(counts.values()) for lang, counts in pools.items()} == {
        "French": 500_000,
        "English": 500_000,
        "Turkish": 249_998,
    }

    df = pd.DataFrame(measure(rows, scores, load_tokenizer()))
    selected = df[df.Collection == "Baseline"]
    for lang in ("fr", "en", "tr"):
        subset = selected[selected.Language == names[lang]]
        assert len(subset) == 25_000 and (subset.Score >= 3).sum() == 12_500
        if lang != "tr":
            assert (subset.Tokens > cap).sum() == audit["languages"][lang]["tokens_over_127"]
    return pools, df


def article_heatmap(df, top_n=12):
    """Group adjacent language columns under each document score."""
    mentions = df.explode("Articles").dropna(subset=["Articles"])
    top = mentions.Articles.value_counts().head(top_n).index
    columns = pd.MultiIndex.from_product([range(6), names.values()])
    counts = pd.crosstab(mentions.Articles, [mentions.Score, mentions.Language])
    totals = df.groupby(["Score", "Language"]).size().reindex(columns)
    rates = counts.reindex(index=top, columns=columns, fill_value=0).div(totals)
    values = rates.to_numpy()
    _, ax = plt.subplots(figsize=(12, 1.7 + 0.36 * len(top)), layout="constrained")
    ax.set_title("Share of reflections citing each article", pad=28)
    ax.imshow(values, aspect="auto", vmin=0)
    ax.set_yticks(range(len(top)), [f"{ref}  {charter[ref]}" for ref in top])
    codes = {name: code.upper() for code, name in names.items()}
    ax.set_xticks(range(len(columns)), [codes[lang] for _, lang in columns])
    for score in range(6):
        ax.text(
            (score + 0.5) / 6,
            1.015,
            f"Score {score}",
            transform=ax.transAxes,
            ha="center",
            fontsize=10,
        )
        if score:
            ax.axvline(score * len(names) - 0.5, color="white", linewidth=2)
    maximum = values.max()
    for (row, col), value in np.ndenumerate(values):
        label = "<1%" if 0 < value < 0.01 else f"{value:.0%}"
        ax.text(
            col,
            row,
            label,
            ha="center",
            va="center",
            fontsize=8,
            color="white" if value < maximum * 0.48 else "black",
        )
    return ax.figure


def score_bars(ax, values, title, ylabel, percent=False):
    width = 0.27
    for i, lang in enumerate(names.values()):
        ax.bar(values.index + (i - 1) * width, values[lang], width, label=lang)
    ax.set(title=title, xlabel="Document score", ylabel=ylabel, xticks=range(6))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def comparison_grid():
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    fig.subplots_adjust(top=0.9, hspace=0.37, wspace=0.32, left=0.1, right=0.98, bottom=0.08)
    return fig, axes.flat


def score_figure(pools, df):
    fig, axes = comparison_grid()
    source = pd.DataFrame(pools).sort_index()
    selected = pd.crosstab(df.Score, df.Language)
    groups = df.groupby(["Score", "Language"])
    score_bars(axes[0], source / source.sum(), "(a) Source documents", "Share", True)
    score_bars(axes[1], selected / selected.sum(), "(b) Selected documents", "Share", True)
    score_bars(
        axes[2], groups.Citations.mean().unstack(), "(c) Mean citations", "Citations per reflection"
    )
    score_bars(
        axes[3], groups.Uncited.mean().unstack(), "(d) No citations", "Share at each score", True
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    return fig


def length_figure(df):
    fig, axes = comparison_grid()
    groups = df.groupby(["Score", "Language"])
    score_bars(
        axes[0], groups.Tokens.mean().unstack(), "(a) Mean reflection length", "Apertus tokens"
    )
    axes[0].axhline(cap, color="black", linestyle="--", linewidth=1, label=f"Limit ({cap} tokens)")
    score_bars(
        axes[1], groups.Characters.mean().unstack(), "(b) Mean character count", "Characters"
    )
    density = 100 * groups.Tokens.sum() / groups.Characters.sum()
    score_bars(axes[2], density.unstack(), "(c) Tokenization", "Tokens per 100 characters")
    budgets = np.arange(int(df.Tokens.max()) + 1)
    for lang in names.values():
        lengths = np.sort(df.loc[df.Language == lang, "Tokens"])
        shares = 1 - np.searchsorted(lengths, budgets, side="right") / len(lengths)
        axes[3].step(budgets, shares, where="post")
    axes[3].axvline(cap, color="black", linestyle="--", linewidth=1)
    axes[3].set(
        title="(d) Truncation", xlabel="Token limit", ylabel="Share clipped", xlim=(0, budgets[-1])
    )
    axes[3].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
    return fig

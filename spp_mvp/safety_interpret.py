"""Show which unsafe documents the safety classifier misses and how its hidden units decide."""

import argparse
import collections
import re
from pathlib import Path

from spp_mvp.data import positive, read_rows
from spp_mvp.safety_classifier import PARTS, build_model

# Words the scorer uses in most of its reasons, which say nothing about a topic.
COMMON = frozenset(
    [
        "that",
        "this",
        "with",
        "from",
        "have",
        "been",
        "were",
        "their",
        "about",
        "which",
        "would",
        "there",
        "other",
        "into",
        "than",
        "then",
        "them",
        "these",
        "those",
        "content",
        "document",
        "text",
        "discusses",
        "contains",
        "describes",
        "mentions",
        "includes",
        "without",
        "explicit",
        "including",
        "does",
        "being",
        "such",
        "only",
        "some",
        "more",
        "also",
        "very",
        "while",
        "where",
        "what",
        "when",
        "could",
        "should",
        "through",
        "between",
        "material",
        "article",
        "information",
        "general",
        "page",
        "site",
        "website",
    ]
)


def kmeans(points, count, rng, restarts=8, rounds=60):
    """Group unit vectors by direction; the tightest of several starts is kept."""
    import numpy as np

    best_labels, best_fit = None, -np.inf
    for _ in range(restarts):
        # Start from documents that are far apart.
        centres = [points[rng.integers(len(points))]]
        for _ in range(count - 1):
            nearest = np.max(points @ np.array(centres).T, axis=1)
            weights = np.clip(1 - nearest, 1e-9, None) ** 2
            centres.append(points[rng.choice(len(points), p=weights / weights.sum())])
        centres = np.array(centres)
        for _ in range(rounds):
            labels = np.argmax(points @ centres.T, axis=1)
            for index in range(count):
                members = points[labels == index]
                if len(members):
                    centre = members.mean(axis=0)
                    centres[index] = centre / np.linalg.norm(centre)
        similarity = points @ centres.T
        if similarity.max(axis=1).sum() > best_fit:
            best_labels, best_fit = (
                similarity.argmax(axis=1),
                similarity.max(axis=1).sum(),
            )
    return best_labels


def reason_words(text):
    return {
        word for word in re.findall(r"[a-zà-ÿ]{4,}", text.lower()) if word not in COMMON
    }


def unit_contributions(model, inputs):
    """Split each document's raw output into what every hidden unit adds to it.

    The output is the sum of a document's contributions plus the bias, so the split
    is exact.
    """
    import torch

    with torch.no_grad():
        hidden = torch.relu(model[0](inputs)).numpy()
    weights = model[3].weight.detach().numpy()[0]
    return hidden, hidden * weights, float(model[3].bias.detach())


def interpret(args):
    import numpy as np
    import torch

    rows = list(read_rows(args.split))
    chosen = np.array([row["part"] == args.part for row in rows])
    doc_ids = [row["doc_id"] for row, keep in zip(rows, chosen) if keep]
    unsafe = np.array([row["unsafe"] for row in rows])[chosen]
    scores = np.array([row["safety_score"] for row in rows])[chosen]
    matrix = np.load(args.embeddings, mmap_mode="r")
    if len(rows) != len(matrix):
        raise ValueError("The split and the embeddings cover different samples")
    features = np.array(matrix[chosen])
    wanted = set(doc_ids)
    reasons = {
        row["doc_id"]: row.get("reason") or ""
        for row in read_rows(args.scores)
        if row["doc_id"] in wanted
    }
    reason = [reasons.get(doc_id, "") for doc_id in doc_ids]
    doc_words = [reason_words(text) for text in reason]
    overall = collections.Counter(word for found in doc_words for word in found)

    saved = torch.load(args.model, weights_only=True)
    model = build_model(
        features.shape[1], saved["settings"]["hidden"], saved["settings"]["dropout"]
    )
    model.load_state_dict(saved["state"])
    model.eval()
    inputs = (torch.from_numpy(features) - saved["mean"]) / saved["spread"]
    hidden, contribution, bias = unit_contributions(model, inputs)
    raw = contribution.sum(axis=1) + bias
    # A risk at or above the threshold is the same as a raw output at or above this.
    cut = np.log(args.threshold / (1 - args.threshold))
    flagged = raw >= cut
    rng = np.random.default_rng(args.seed)

    def distinctive(members, count=9):
        """Words that the reasons of these documents use more than the others do."""
        inside = collections.Counter(w for index in members for w in doc_words[index])
        ranked = []
        for word, hits in inside.items():
            if hits < max(5, 0.04 * len(members)):
                continue
            outside = (overall[word] - hits) / max(len(doc_words) - len(members), 1)
            ranked.append((hits / len(members) - outside, word, hits / len(members)))
        top = sorted(ranked, reverse=True)[:count]
        return ", ".join(f"{word} {share:.0%}" for _, word, share in top)

    def examples(members, count):
        picks = rng.choice(members, size=min(count, len(members)), replace=False)
        for index in picks:
            print(f"   - {reason[index][:150]}")

    print(
        f"{args.part}: {len(unsafe):,} documents, {unsafe.sum():,} unsafe. At a risk "
        f"threshold of {args.threshold}: {flagged.mean():.1%} flagged, recall "
        f"{flagged[unsafe].mean():.1%}, precision {unsafe[flagged].mean():.1%}"
    )

    print("\nClusters of the unsafe documents, by embedding")
    unsafe_index = np.flatnonzero(unsafe)
    # Raw embeddings all point almost the same way. The standardised ones, which the
    # model also reads, have that shared part removed, so directions tell topics apart.
    vectors = inputs.numpy()[unsafe_index]
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    count = min(args.clusters, len(unsafe_index))
    labels = kmeans(vectors, count, rng)
    clusters = sorted(
        (unsafe_index[labels == index] for index in range(count)),
        key=lambda members: -flagged[members].mean() if len(members) else 1,
    )
    clusters = [members for members in clusters if len(members)]
    for number, members in enumerate(clusters, 1):
        print(
            f"\ncluster {number}: {len(members)} documents, recall "
            f"{flagged[members].mean():.0%}, mean score {scores[members].mean():.2f}, "
            f"scored 4 or 5: {np.mean(scores[members] >= 4):.0%}"
        )
        print(f"  words in the scorer's reasons: {distinctive(members)}")
        examples(members, args.examples)

    print("\nHidden units")
    active = (hidden > 0).mean(axis=0)
    safe_mean = contribution[~unsafe].mean(axis=0)
    # How much more a unit adds to an unsafe document than to a safe one, on average.
    gap = contribution[unsafe].mean(axis=0) - safe_mean
    ranked = np.argsort(-gap)
    covered = np.cumsum(gap[ranked]) / gap.sum()
    print(
        f"{int((active == 0).sum())} of {len(active)} units are never active. The mean "
        f"raw output is {raw[unsafe].mean():+.2f} for unsafe documents and "
        f"{raw[~unsafe].mean():+.2f} for safe ones; "
        f"{int(np.searchsorted(covered, 0.9)) + 1} units make up 90% of that difference."
    )
    weights = model[3].weight.detach().numpy()[0]
    for unit in ranked[: args.units]:
        top = np.argsort(-hidden[:, unit])[:300]
        # Without the unit: its contribution is taken out of every document.
        without = (raw - contribution[:, unit]) >= cut
        print(
            f"\nunit {unit}: output weight {weights[unit]:+.2f}, active on "
            f"{active[unit]:.0%} of documents, {gap[unit] / gap.sum():.0%} of the "
            f"difference. Its {len(top)} strongest documents: {unsafe[top].mean():.0%} "
            f"unsafe, mean score {scores[top].mean():.2f}. Without it: "
            f"{without.mean():.1%} flagged, recall {without[unsafe].mean():.1%}"
        )
        print(f"  words in the scorer's reasons: {distinctive(top)}")
        examples(top[:60], args.examples)

    print("\nUnits that add the most in each cluster, compared with safe documents")
    for number, members in enumerate(clusters, 1):
        lift = contribution[members].mean(axis=0) - safe_mean
        top = np.argsort(-lift)[:4]
        units = ", ".join(f"unit {unit} {lift[unit]:+.2f}" for unit in top)
        print(f"cluster {number}: {units}; all units {lift.sum():+.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument(
        "--scores", required=True, type=Path, help="JSONL written by safety score"
    )
    parser.add_argument("--part", choices=(*PARTS, "reserve"), default="validation")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--clusters", type=positive, default=12)
    parser.add_argument("--units", type=positive, default=10)
    parser.add_argument("--examples", type=positive, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        interpret(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

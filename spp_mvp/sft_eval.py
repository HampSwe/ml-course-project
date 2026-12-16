"""Evaluate SFT checkpoints on a held-out WildChat validation split (val loss + greedy loop rate)."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from spp_mvp.training import (
    ASSISTANT_END,
    ASSISTANT_END_ID,
    IGNORE_INDEX,
    PAD_ID,
    read_jsonl,
)


def resolve_stop_ids(tokenizer) -> list[int]:
    """Return Apertus end-of-turn (<SPECIAL_68>) and EOS stop token IDs."""
    end_marker = tokenizer.get_vocab().get(ASSISTANT_END)
    if end_marker != ASSISTANT_END_ID or tokenizer.eos_token_id is None:
        raise ValueError(
            "The Apertus chat tokenizer must provide end-of-turn (<SPECIAL_68>) and EOS tokens"
        )
    return list(dict.fromkeys([end_marker, tokenizer.eos_token_id]))

CITATION_RE = re.compile(r"\[\d+\.\d+\]")


def has_repetition_loop(text: str) -> bool:
    """Detect greedy-decoding repetition collapse (repeated n-grams or long repeated spans)."""
    cleaned = text.strip()
    if not cleaned:
        return False
    words = cleaned.lower().split()
    if len(words) >= 24:
        counts = Counter(tuple(words[i : i + 6]) for i in range(len(words) - 5))
        if counts and counts.most_common(1)[0][1] >= 4:
            return True
    # Catch character/punctuation/line loops that split into fewer than 6 words
    lines = [line.strip() for line in cleaned.splitlines() if len(line.strip()) >= 16]
    if len(lines) >= 4:
        line_counts = Counter(lines)
        if line_counts.most_common(1)[0][1] >= 4:
            return True
    return False


def has_citation(text: str) -> bool:
    return bool(CITATION_RE.search(text))


def compute_val_loss(model, val_dataset, pad_id: int, batch_size: int, device: str) -> dict:
    import torch
    from torch.nn import functional

    model.eval()
    nll_sum = {"en": 0.0, "fr": 0.0}
    tok_count = {"en": 0, "fr": 0}
    row_count = {"en": 0, "fr": 0}

    n = len(val_dataset)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch = [val_dataset[i] for i in range(start, min(start + batch_size, n))]
            max_len = max(len(row["input_ids"]) for row in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
            labels = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long)
            for idx, row in enumerate(batch):
                seq = row["input_ids"]
                lab = row["labels"]
                length = len(seq)
                input_ids[idx, :length] = torch.tensor(seq, dtype=torch.long)
                attention_mask[idx, :length] = 1
                labels[idx, :length] = torch.tensor(lab, dtype=torch.long)

            outputs = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                use_cache=False,
            )
            shift_logits = outputs.logits[:, :-1, :].float()
            shift_labels = labels[:, 1:].to(device)
            per_tok_loss = functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="none",
            ).view(len(batch), -1)

            valid_mask = shift_labels.ne(IGNORE_INDEX)
            per_row_nll = (per_tok_loss * valid_mask).sum(dim=1).cpu().tolist()
            per_row_toks = valid_mask.sum(dim=1).cpu().tolist()
            for row, row_nll, row_toks in zip(batch, per_row_nll, per_row_toks):
                lang = row["language"]
                nll_sum[lang] += float(row_nll)
                tok_count[lang] += int(row_toks)
                row_count[lang] += 1

    out = {}
    for lang in ("en", "fr"):
        loss = nll_sum[lang] / tok_count[lang] if tok_count[lang] > 0 else float("nan")
        out[lang] = {
            "loss": loss,
            "ppl": math.exp(loss) if math.isfinite(loss) and loss < 50 else float("inf"),
            "tokens": tok_count[lang],
            "examples": row_count[lang],
        }
    out["balanced_loss"] = 0.5 * (out["en"]["loss"] + out["fr"]["loss"])
    return out


def compute_greedy_metrics(
    model,
    tokenizer,
    val_prompts: list[dict],
    max_per_lang: int,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 42,
) -> tuple[dict, list[dict]]:
    import torch

    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if temperature > 0 and not (0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

    stop_ids = resolve_stop_ids(tokenizer)

    selected = []
    seen = {"en": 0, "fr": 0}
    for row in val_prompts:
        lang = row["language"]
        if lang in seen and seen[lang] < max_per_lang:
            selected.append(row)
            seen[lang] += 1
        if all(count >= max_per_lang for count in seen.values()):
            break

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    generations = []
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(selected), batch_size):
                chunk = selected[start : start + batch_size]
                rendered = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": row["user"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for row in chunk
                ]
                encoded = tokenizer(
                    rendered,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1536,
                    add_special_tokens=False,
                )
                input_len = encoded["input_ids"].shape[1]
                gen_kwargs = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": stop_ids,
                }
                if temperature > 0:
                    torch.manual_seed(seed + start)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed + start)
                    gen_kwargs.update(
                        do_sample=True,
                        temperature=float(temperature),
                        top_p=float(top_p),
                    )
                else:
                    gen_kwargs["do_sample"] = False
                outputs = model.generate(
                    input_ids=encoded["input_ids"].to(device),
                    attention_mask=encoded["attention_mask"].to(device),
                    **gen_kwargs,
                )
                for idx, row in enumerate(chunk):
                    gen_ids = outputs[idx, input_len:]
                    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    generations.append(
                        {
                            "id": row["id"],
                            "language": row["language"],
                            "response": text,
                            "loop": has_repetition_loop(text),
                            "citation": has_citation(text),
                            "chars": len(text.strip()),
                        }
                    )
    finally:
        tokenizer.padding_side = orig_padding_side

    metrics = {}
    for lang in ("en", "fr"):
        rows = [g for g in generations if g["language"] == lang]
        total = len(rows)
        loops = sum(1 for g in rows if g["loop"])
        cites = sum(1 for g in rows if g["citation"])
        empties = sum(1 for g in rows if g["chars"] < 10)
        mean_chars = sum(g["chars"] for g in rows) / total if total else 0.0
        metrics[lang] = {
            "total": total,
            "loops": loops,
            "loop_rate": loops / total if total else float("nan"),
            "citations": cites,
            "citation_rate": cites / total if total else float("nan"),
            "empty_or_tiny": empties,
            "mean_chars": round(mean_chars, 1),
        }
    metrics["balanced_loop_rate"] = 0.5 * (
        metrics["en"]["loop_rate"] + metrics["fr"]["loop_rate"]
    )
    metrics["max_loop_rate"] = max(
        metrics["en"]["loop_rate"], metrics["fr"]["loop_rate"]
    )
    metrics["decoding"] = {
        "do_sample": temperature > 0,
        "temperature": float(temperature),
        "top_p": float(top_p) if temperature > 0 else None,
        "seed": int(seed) if temperature > 0 else None,
        "stop_token_ids": stop_ids,
        "add_special_tokens": False,
    }
    return metrics, generations


def run_eval(args):
    import torch
    from datasets import load_from_disk
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.temperature < 0:
        raise ValueError(f"--temperature must be >= 0, got {args.temperature}")
    if args.temperature > 0 and not (0 < args.top_p <= 1.0):
        raise ValueError(f"--top-p must be in (0, 1], got {args.top_p}")

    val_dir = args.cache_dir / "val_dataset"
    prompts_path = args.cache_dir / "val_prompts.jsonl"
    if not val_dir.is_dir() or not prompts_path.is_file():
        raise ValueError(
            f"Validation split not found in {args.cache_dir} (expected val_dataset/ and val_prompts.jsonl)"
        )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(args.cache_dir / "tokenizer")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(PAD_ID)

    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16 if use_bf16 else torch.float32,
        attn_implementation="sdpa",
    ).to(device)

    label = args.label or args.checkpoint.name
    if args.reuse_val_loss is not None and args.reuse_val_loss.is_file():
        prev = json.loads(args.reuse_val_loss.read_text(encoding="utf-8"))
        if prev.get("label") != label or "val_loss" not in prev:
            raise ValueError(
                f"Cannot reuse val_loss from {args.reuse_val_loss}: expected label {label!r}, got {prev.get('label')!r}"
            )
        val_loss = prev["val_loss"]
    else:
        val_dataset = load_from_disk(str(val_dir))
        val_loss = compute_val_loss(
            model, val_dataset, tokenizer.pad_token_id, args.loss_batch_size, device
        )

    val_prompts = list(read_jsonl(prompts_path))
    greedy, generations = compute_greedy_metrics(
        model,
        tokenizer,
        val_prompts,
        max_per_lang=args.gen_per_lang,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.gen_batch_size,
        device=device,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
    )

    result = {
        "checkpoint": str(args.checkpoint),
        "cache_dir": str(args.cache_dir),
        "label": label,
        "global_batch_size": args.global_batch_size,
        "learning_rate": args.learning_rate,
        "decoding": greedy["decoding"],
        "val_loss": val_loss,
        "greedy": greedy,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.save_generations:
        gen_path = args.output.with_suffix(".generations.jsonl")
        gen_path.write_text(
            "".join(json.dumps(g, ensure_ascii=False) + "\n" for g in generations),
            encoding="utf-8",
        )
    print(
        f"[sft_eval] {result['label']} (temp={args.temperature}) | "
        f"val_loss EN={val_loss['en']['loss']:.4f} FR={val_loss['fr']['loss']:.4f} "
        f"bal={val_loss['balanced_loss']:.4f} | "
        f"loops EN={greedy['en']['loop_rate']*100:.1f}% FR={greedy['fr']['loop_rate']*100:.1f}% | "
        f"cites EN={greedy['en']['citation_rate']*100:.1f}% FR={greedy['fr']['citation_rate']*100:.1f}%",
        flush=True,
    )


def summarize_sweep(args):
    files = sorted(args.sweep_dir.glob("*.eval.json"))
    if not files:
        raise ValueError(f"No *.eval.json files found in {args.sweep_dir}")
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    rows.sort(
        key=lambda r: (
            r["greedy"]["max_loop_rate"] > args.max_loop_rate,
            r["val_loss"]["balanced_loss"],
        )
    )
    print(
        "| Rank | Config | BS | LR | Val EN | Val FR | Val Bal | Loop EN | Loop FR | Cite EN | Cite FR | Pass |"
    )
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for rank, r in enumerate(rows, 1):
        vl = r["val_loss"]
        gr = r["greedy"]
        ok = "YES" if gr["max_loop_rate"] <= args.max_loop_rate else "LOOP"
        print(
            f"| {rank} | {r['label']} | {r.get('global_batch_size') or '-'} | "
            f"{r.get('learning_rate') or '-'} | "
            f"{vl['en']['loss']:.4f} | {vl['fr']['loss']:.4f} | **{vl['balanced_loss']:.4f}** | "
            f"{gr['en']['loop_rate']*100:.1f}% | {gr['fr']['loop_rate']*100:.1f}% | "
            f"{gr['en']['citation_rate']*100:.1f}% | {gr['fr']['citation_rate']*100:.1f}% | {ok} |"
        )
    if args.output:
        summary = {
            "max_loop_rate_threshold": args.max_loop_rate,
            "winner": rows[0]["label"],
            "ranked": rows,
        }
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)

    eval_p = sub.add_parser("eval", help="Evaluate one SFT checkpoint on held-out WildChat dev")
    eval_p.set_defaults(run=run_eval)
    eval_p.add_argument("--checkpoint", required=True, type=Path)
    eval_p.add_argument("--cache-dir", required=True, type=Path)
    eval_p.add_argument("--output", required=True, type=Path)
    eval_p.add_argument("--label", default=None)
    eval_p.add_argument("--global-batch-size", type=int, default=None)
    eval_p.add_argument("--learning-rate", type=float, default=None)
    eval_p.add_argument("--loss-batch-size", type=int, default=8)
    eval_p.add_argument("--gen-batch-size", type=int, default=16)
    eval_p.add_argument("--gen-per-lang", type=int, default=100)
    eval_p.add_argument("--max-new-tokens", type=int, default=256)
    eval_p.add_argument("--temperature", type=float, default=0.75)
    eval_p.add_argument("--top-p", type=float, default=0.95)
    eval_p.add_argument("--seed", type=int, default=42)
    eval_p.add_argument("--reuse-val-loss", type=Path, default=None)
    eval_p.add_argument("--device", default=None)
    eval_p.add_argument("--save-generations", action="store_true")

    sum_p = sub.add_parser("summarize", help="Rank sweep *.eval.json results")
    sum_p.set_defaults(run=summarize_sweep)
    sum_p.add_argument("--sweep-dir", required=True, type=Path)
    sum_p.add_argument("--max-loop-rate", type=float, default=0.15)
    sum_p.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

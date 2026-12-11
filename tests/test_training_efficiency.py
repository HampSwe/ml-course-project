"""Performance candidates must preserve masking and the microbatch-one objective."""

import copy
import json
import math
import subprocess
import sys
from types import SimpleNamespace

import torch
from transformers import ApertusConfig, ApertusForCausalLM

from spp_mvp.training import IGNORE_INDEX, Sample, make_collator, training_loss


def test_cpu_loss_positions_equal_original_selection():
    samples = [Sample([11, 12, 67, 13, 14, 15, 16, 2], (2, 5)), Sample([21, 22, 23, 2])]
    old = make_collator(8, 3)(samples)
    new = make_collator(8, 3, precompute_loss_positions=True)(samples)
    assert new["loss_positions"].device.type == "cpu"
    torch.testing.assert_close(
        new.pop("loss_positions"),
        old["labels"].ne(IGNORE_INDEX).any(0).nonzero().flatten(),
    )
    for name in old:
        torch.testing.assert_close(new[name], old[name])


def test_example_mean_matches_accumulated_microbatch_one_gradients():
    torch.manual_seed(42)
    logits = torch.randn(2, 8, 32, requires_grad=True)
    labels = torch.tensor([[1, 2] + [IGNORE_INDEX] * 6, list(range(8))])
    reference = (
        sum(training_loss(logits[i : i + 1], labels[i : i + 1]) for i in range(2)) / 2
    )
    gradient = torch.autograd.grad(reference, logits, retain_graph=True)[0]
    batched = training_loss(logits, labels, "example_mean")
    torch.testing.assert_close(reference, batched)
    torch.testing.assert_close(gradient, torch.autograd.grad(batched, logits)[0])
    assert not torch.isclose(reference, training_loss(logits, labels, "token_mean"))


def test_sdpa_matches_eager_loss_gradients_and_reflection_isolation():
    torch.manual_seed(42)
    config = ApertusConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    eager = ApertusForCausalLM(config).float().eval()
    sdpa_config = copy.deepcopy(config)
    sdpa_config._attn_implementation = "sdpa"
    sdpa = ApertusForCausalLM(sdpa_config).float().eval()
    sdpa.load_state_dict(eager.state_dict())
    collate = make_collator(8, 3, precompute_loss_positions=True)
    batch = collate(
        [Sample([11, 12, 67, 13, 14, 15, 16, 2], (2, 5)), Sample([21, 22, 23, 2])]
    )
    labels, selected = batch.pop("labels"), batch.pop("loss_positions")
    losses = []
    for model in (eager, sdpa):
        output = model(**batch, logits_to_keep=selected, use_cache=False).logits
        loss = training_loss(output, labels[:, selected])
        loss.backward()
        losses.append(loss.detach())
    torch.testing.assert_close(losses[0], losses[1], atol=1e-5, rtol=1e-5)
    for a, b in zip(eager.parameters(), sdpa.parameters(), strict=True):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, atol=2e-5, rtol=2e-4)
    original = sdpa(**batch, use_cache=False).logits
    changed = {name: tensor.clone() for name, tensor in batch.items()}
    changed["input_ids"][0, 3:5] = torch.tensor([41, 42])
    modified = sdpa(**changed, use_cache=False).logits
    torch.testing.assert_close(original[0, 5:], modified[0, 5:], atol=1e-6, rtol=1e-6)


def test_optimizer_batches_preserve_global_schedule_when_microbatch_changes():
    from accelerate.data_loader import prepare_data_loader
    from torch.utils.data import DataLoader, SequentialSampler

    from spp_mvp.training import MatchedSchedule, RankExposure

    schedule = MatchedSchedule([Sample([7, 8, 2])], [Sample([9, 10, 2])], 32, 0.5, 42)
    for world, batch in ((1, 1), (1, 4), (2, 1), (2, 2), (4, 1), (4, 2)):
        positions_by_rank = []
        for rank in range(world):
            loader = DataLoader(
                schedule,
                sampler=SequentialSampler(schedule),
                batch_size=batch,
                collate_fn=make_collator(8, 3, trace_schedule=True),
            )
            shard = prepare_data_loader(loader, num_processes=world, process_index=rank)
            exposure = RankExposure(rank, world, batch)
            positions = []
            for item in shard:
                exposure.consume(item["exposure_rows"])
                positions.append([int(row[0]) for row in item["exposure_rows"]])
            positions_by_rank.append(positions)
        accumulation = 8 // (world * batch)
        for step in range(4):
            positions = [
                index
                for micro in range(accumulation)
                for rank in range(world)
                for index in positions_by_rank[rank][step * accumulation + micro]
            ]
            assert positions == list(range(step * 8, (step + 1) * 8))


def test_tiny_training_writes_performance_without_export(tmp_path, monkeypatch):
    from spp_mvp import training

    model_dir = tmp_path / "model"
    model = ApertusForCausalLM(
        ApertusConfig(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=32,
        )
    )
    model.save_pretrained(model_dir)
    monkeypatch.setattr(
        training, "load_tokenizer", lambda *_: SimpleNamespace(pad_token_id=3)
    )
    monkeypatch.setattr(
        training,
        "make_streams",
        lambda *_a, **_k: (
            [Sample([11, 12, 67, 13, 14, 15, 16, 2], (2, 5))],
            [Sample([21, 22, 23, 2])],
            {},
        ),
    )
    args = SimpleNamespace(
        sequence_length=8,
        reflection_budget=3,
        annotated_weight=0.5,
        max_steps=2,
        batch_size=2,
        gradient_accumulation_steps=1,
        output_dir=tmp_path / "output",
        run_name=None,
        wandb=False,
        model=str(model_dir),
        model_revision="fixture",
        run_dir=tmp_path,
        arm="en",
        learning_rate=1e-5,
        seed=42,
        attn_implementation="sdpa",
        precompute_loss_positions=True,
        loss_reduction="example_mean",
        performance_report=True,
        benchmark_warmup_steps=1,
        skip_save_model=True,
    )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        training.train(args)
    finally:
        torch.set_num_threads(threads)
    manifest = json.loads((args.output_dir / "midtraining.json").read_text())
    assert manifest["exposure_by_rank"][0]["samples"] == 4
    assert (
        manifest["exposure_by_rank"][0]["performance"]["measured_optimizer_steps"] == 1
    )
    assert not (args.output_dir / "model.safetensors").exists()


def test_profile_uses_global_tokens_and_whole_allocation_cost():
    from scripts.profile_training import summarize

    ranks = [
        {
            "peak_cuda_reserved_bytes": 100,
            "samples": 8,
            "input_tokens": 800,
            "context_targets": 400,
            "reflection_targets": 40,
            "performance": {
                "steady_wall_seconds": seconds,
                "measured_optimizer_steps": 5,
                "rank_input_tokens_in_window": 600,
            },
        }
        for seconds in (5.9, 6.0)
    ]
    summary = summarize({"exposure_by_rank": ranks}, hourly_cost=3.6)
    assert summary["input_tokens_per_second"] == 200
    assert summary["estimated_dollars_per_million_input_tokens"] == 5
    assert math.isclose(summary["estimated_30000_step_training_dollars"], 36)


def test_profile_cleanup_stops_training_process_group():
    from scripts.profile_training import stop_process

    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        stop_process(process)
        assert process.poll() is not None
        stop_process(process)  # Cleanup also runs in the enclosing finally block.
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

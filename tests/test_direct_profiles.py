"""Preserve global exposure when the matched run uses two ranks."""

import json

import pytest

from scripts import kuma_matched_records as records


@pytest.mark.parametrize("world", (1, 2))
def test_rank_result_requires_full_240k_exposure(tmp_path, monkeypatch, world):
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps({"world_size": world, "sample_count": 240000, "max_steps": 30000})
    )
    monkeypatch.setenv("SAFEMULTI_MODEL_PROFILE", str(profile))
    monkeypatch.setattr(records, "save_checkpoint_digest", lambda *_args: None)
    corpus = records.read_json(records.REFERENCE / "midtraining.json")["inputs_sha256"][
        "corpus"
    ]
    result = {
        "inputs_sha256": {"corpus": corpus},
        "arm": "baseline",
        "max_steps": 30000,
        "world_size": world,
        "exposure_by_rank": [
            {"rank": r, "samples": 240000 // world} for r in range(world)
        ],
    }
    path = tmp_path / "midtraining.json"
    path.write_text(json.dumps(result))
    records.midtrain_result(tmp_path, "baseline")
    result["exposure_by_rank"][-1]["samples"] -= 60000
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="sample counts"):
        records.midtrain_result(tmp_path, "baseline")


def test_one_two_and_four_ranks_group_the_same_eight_schedule_positions():
    from accelerate.data_loader import prepare_data_loader
    from torch.utils.data import DataLoader, SequentialSampler

    from spp_mvp.training import MatchedSchedule, RankExposure, Sample, make_collator

    schedule = MatchedSchedule([Sample([7, 8, 2])], [Sample([9, 10, 2])], 64, 0.5, 42)
    for world in (1, 2, 4):
        by_rank = []
        for rank in range(world):
            loader = DataLoader(
                schedule,
                sampler=SequentialSampler(schedule),
                batch_size=1,
                collate_fn=make_collator(8, 3, trace_schedule=True),
            )
            shard = prepare_data_loader(loader, num_processes=world, process_index=rank)
            exposure = RankExposure(rank, world, 1)
            batches = []
            for batch in shard:
                exposure.consume(batch["exposure_rows"])
                batches.append(int(batch["exposure_rows"][0][0]))
            assert exposure.samples == 64 // world
            by_rank.append(batches)
        accumulation = 8 // world
        for step in range(8):
            positions = [
                by_rank[rank][step * accumulation + micro]
                for micro in range(accumulation)
                for rank in range(world)
            ]
            assert positions == list(range(step * 8, (step + 1) * 8))

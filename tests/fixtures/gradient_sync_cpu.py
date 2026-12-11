"""Two-rank CPU check: sync each microbatch preserves full-batch SGD updates."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from spp_mvp.fsdp import synchronize_each_microbatch

dist.init_process_group("gloo")
rank = dist.get_rank()
assert dist.get_world_size() == 2
torch.manual_seed(7)
model = torch.nn.Linear(3, 1, bias=False)
reference = torch.nn.Linear(3, 1, bias=False)
reference.load_state_dict(model.state_dict())
model = DistributedDataParallel(model)
trainer = SimpleNamespace(
    is_fsdp_enabled=True,
    accelerator=SimpleNamespace(no_sync=lambda model: model.no_sync()),
)
synchronize_each_microbatch(trainer)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
x = torch.arange(48, dtype=torch.float32).reshape(16, 3) / 48
y = torch.linspace(-0.5, 0.5, 16).reshape(16, 1)
for step in range(2):
    optimizer.zero_grad()
    reference_optimizer.zero_grad()
    for micro in range(4):
        index = step * 8 + micro * 2 + rank
        with trainer.accelerator.no_sync(model):
            loss = (
                torch.nn.functional.mse_loss(
                    model(x[index : index + 1]), y[index : index + 1]
                )
                / 4
            )
            loss.backward()
        gradients = [torch.zeros_like(model.module.weight.grad) for _ in range(2)]
        dist.all_gather(gradients, model.module.weight.grad)
        torch.testing.assert_close(gradients[0], gradients[1])
    optimizer.step()
    loss = torch.nn.functional.mse_loss(
        reference(x[step * 8 : (step + 1) * 8]), y[step * 8 : (step + 1) * 8]
    )
    loss.backward()
    reference_optimizer.step()
    torch.testing.assert_close(
        model.module.weight, reference.weight, atol=1e-6, rtol=1e-6
    )
if rank == 0:
    result = {
        "world_size": 2,
        "microbatch": 1,
        "accumulation": 4,
        "effective_batch": 8,
        "optimizer_steps": 2,
        "gradients_synchronized_after_each_microbatch": True,
        "max_weight_difference_from_full_batch": float(
            (model.module.weight - reference.weight).abs().max().detach()
        ),
        "limitation": "CPU DDP communication/algebra check for the no_sync adapter; not an FSDP CUDA memory-fit test.",
    }
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
dist.destroy_process_group()

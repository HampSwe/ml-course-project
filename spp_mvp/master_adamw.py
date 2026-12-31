"""AdamW with BF16 model gradients and checkpointed FP32 master weights.

Trainer clips the live DDP model before step(). AdamW owns only the FP32
parameters, so normal scheduler and optimizer-state loading preserve precision.
"""

import torch


class MasterAdamW(torch.optim.AdamW):
    """One full optimizer replica per rank, with the same groups as Trainer."""

    FORMAT = "bf16_model_grad_fp32_master_adamw_v1"

    def __init__(self, params, *, lr, betas, eps, weight_decay):
        groups = []
        self._pairs = []
        seen = set()
        for group in params:
            masters = []
            for live in group["params"]:
                if live.dtype != torch.bfloat16 or id(live) in seen:
                    raise ValueError("Expected unique BF16 model parameters")
                seen.add(id(live))
                master = live.detach().to(dtype=torch.float32, copy=True)
                masters.append(master)
                self._pairs.append((live, master))
            groups.append({**group, "params": masters})
        if not self._pairs:
            raise ValueError("No trainable model parameters")
        # Avoid the extra model-sized intermediates of a foreach update.
        super().__init__(
            groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            foreach=False,
            fused=False,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        try:
            # DDP has already synchronized the accumulated, clipped gradients.
            for live, master in self._pairs:
                if live.dtype != torch.bfloat16 or live.device != master.device:
                    raise RuntimeError("Model precision or device changed after setup")
                master.grad = None if live.grad is None else live.grad.float()
            super().step()
            for live, master in self._pairs:
                if master.grad is not None:
                    live.copy_(master)
        finally:
            for _, master in self._pairs:
                master.grad = None
        return loss

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for live, _ in self._pairs:
            if set_to_none:
                live.grad = None
            elif live.grad is not None:
                live.grad.detach_()
                live.grad.zero_()

    def state_dict(self):
        # Optimizer.state_dict normally omits parameter values. Saving only the
        # BF16 model would lose each weight's sub-BF16 updates on every resume.
        state = super().state_dict()
        state["precision_policy"] = self.FORMAT
        state["master_weights"] = [m.detach() for _, m in self._pairs]
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        weights = state_dict.get("master_weights", ())
        groups = state_dict["param_groups"]
        moments = state_dict["state"]
        group_ids = [g["params"] for g in groups]
        if (
            state_dict.get("precision_policy") != self.FORMAT
            or len(weights) != len(self._pairs)
            or group_ids != [g["params"] for g in super().state_dict()["param_groups"]]
            or not set(moments).issubset(range(len(self._pairs)))
        ):
            raise ValueError("Checkpoint lacks compatible ordered FP32 master weights")
        for i, ((live, master), saved) in enumerate(
            zip(self._pairs, weights, strict=True)
        ):
            if saved.dtype != torch.float32 or saved.shape != master.shape:
                raise ValueError(f"Invalid FP32 master parameter {i}")
            if not torch.equal(saved.to(device=live.device, dtype=live.dtype), live):
                raise ValueError(
                    f"Master parameter {i} differs from the BF16 checkpoint"
                )
            # Accelerate also round-trips a newly constructed, empty optimizer.
            if i in moments:
                for name in ("exp_avg", "exp_avg_sq"):
                    value = moments[i].get(name)
                    if (
                        value is None
                        or value.dtype != torch.float32
                        or value.shape != master.shape
                    ):
                        raise ValueError(f"Invalid FP32 {name} for parameter {i}")
        super().load_state_dict({"param_groups": groups, "state": moments})
        for (_, master), saved in zip(self._pairs, weights, strict=True):
            master.copy_(saved)
            state = self.state.get(master)
            if state:
                # Distributed Trainer may deserialize even scalar steps on GPU.
                state["step"] = state["step"].cpu()

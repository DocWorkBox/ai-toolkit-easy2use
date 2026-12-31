"""Pulsar: per-tensor learning rates with direction history and limit feedback."""

import torch

from toolkit.optimizers.singularity import Singularity


class Pulsar(Singularity):
    """Keep Singularity's clipped step, but use several steps to choose the next LR.

    The direction EMA is an observer, not momentum applied to the weights.
    Only this full-sized history follows state_dtype. Moments and the scalar
    controller stay in FP32, even for half-precision parameters.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        *,
        direction_decay: float = 0.9,
        snr_decay: float = 0.875,
        **kwargs,
    ):
        self._controller_defaults = dict(direction_decay=direction_decay, snr_decay=snr_decay)
        kwargs.setdefault("lr_granularity", "group")
        super().__init__(params, lr=lr, **kwargs)
        self._pending = {}
        self._last_step = {}

    def add_param_group(self, param_group):
        if param_group.get("lr_granularity", self.defaults["lr_granularity"]) != "group":
            raise ValueError("Pulsar requires lr_granularity='group'")
        if not 0 < param_group.get("eps", self.defaults["eps"]) < float("inf"):
            raise ValueError("eps must be positive and finite")
        for key, default in self._controller_defaults.items():
            if not 0 <= param_group.setdefault(key, default) < 1:
                raise ValueError(f"{key} must be in [0, 1)")
        super().add_param_group(param_group)

    def _init_state(self, p, group):
        super()._init_state(p, group)
        state = self.state[p]
        state["direction_ema"] = state.pop("prev_update")
        for key in ("exp_avg_sq_row", "exp_avg_sq_col", "exp_avg_sq"):
            if key in state:
                state[key] = state[key].float()
        state["alignment"] = torch.zeros((), device=p.device, dtype=torch.float32)
        state["alignment_sq"] = torch.zeros_like(state["alignment"])
        state["lr"].clamp_(group["min_lr"], group["max_lr"])

    @torch.no_grad()
    def _update_param(self, p: torch.Tensor, group: dict) -> None:
        if p.grad is None:
            return
        grad, update, reduce_dims = self._prepare_update(p, group)
        state = self.state[p]
        history = state["direction_ema"].float()
        eps = group["eps"]

        # Compare the raw gradient to past preconditioned moves, before including this one.
        denom = grad.norm() * history.norm()
        cosine = (grad * history).sum() / denom.clamp_min(eps)
        floor = group["cosine_floor"]
        obs = ((cosine - floor) / (1.0 - floor)).clamp_(-1.0, 1.0)
        obs = torch.where(denom > 0, obs, 0.0)
        weight = 1.0 - group["snr_decay"]
        mean = state["alignment"].lerp_(obs, weight)
        mean_sq = state["alignment_sq"].lerp_(obs.square(), weight)
        snr = (mean / mean_sq.sqrt().clamp_min(eps)).clamp_(-1.0, 1.0)
        history.lerp_(update, 1.0 - group["direction_decay"])
        state["direction_ema"].copy_(history)
        state["step"] += 1

        lr = state["lr"]
        scale = self._apply_update(p, group, update, lr, reduce_dims)
        clipped = (scale < 1).float().mean() if scale is not None else lr.new_zeros(())

        # A conflicting or empty observation cannot accelerate. Only attenuate
        # increases: the controller can still back off when the limiter is active.
        signal = torch.where(obs * snr > 0, snr, 0.0)
        signal = signal - signal.clamp_min(0) * clipped
        lr.mul_((signal * group["lr_bump_rate"]).exp()).clamp_(group["min_lr"], group["max_lr"])

        # Reduce on device. Logging should not synchronize the GPU for every tensor.
        n = p.numel()
        stats = torch.stack((update.norm().square(), clipped * n, snr * n))
        if p.device not in self._pending:
            self._pending[p.device] = (stats, n)
        else:
            total, count = self._pending[p.device]
            self._pending[p.device] = (total.add_(stats), count + n)

    def step(self, closure=None):
        loss = super().step(closure)
        self._last_step, self._pending = self._pending, {}
        return loss

    def get_learning_rates(self):
        rates = []
        for group in self.param_groups:
            by_device = {}
            for p in group["params"]:
                state = self.state.get(p)
                if state:
                    by_device.setdefault(p.device, []).append(state["lr"])
            count = sum(len(lrs) for lrs in by_device.values())
            total = sum(torch.stack(lrs).sum().item() for lrs in by_device.values())
            rates.append(total / count if count else float(group["lr"]))
        return rates

    def get_additional_logs(self):
        if not self._last_step:
            return {}
        count = sum(n for _, n in self._last_step.values())
        stats = sum(values.cpu() for values, _ in self._last_step.values()) / count
        return {
            "pulsar/update_rms": stats[0].sqrt().item(),
            "pulsar/clip_fraction": stats[1].item(),
            "pulsar/snr": stats[2].item(),
        }

    def load_state_dict(self, state_dict):
        saved = state_dict["state"]
        if any("direction_decay" not in g for g in state_dict["param_groups"]) or any(
            st and "direction_ema" not in st for st in saved.values()
        ):
            raise ValueError("Incompatible optimizer checkpoint: expected Pulsar state")
        # Optimizer.load_state_dict casts floating state to the parameter dtype.
        # Restore from the originals, not a potentially underflowed half copy.
        torch.optim.Optimizer.load_state_dict(self, state_dict)
        for old, group in zip(state_dict["param_groups"], self.param_groups):
            for pid, p in zip(old["params"], group["params"]):
                for key, value in saved.get(pid, {}).items():
                    if isinstance(value, torch.Tensor):
                        dtype = self._state_dtype_for(p, group) if key == "direction_ema" else torch.float32
                        self.state[p][key] = value.to(device=p.device, dtype=dtype, copy=True)
        self._pending.clear()
        self._last_step.clear()

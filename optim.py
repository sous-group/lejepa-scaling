"""Hybrid Muon/AdamW optimizer and the warmup-stable-decay learning-rate schedule.

Muon (native ``torch.optim.Muon`` with ``match_rms_adamw``, i.e. the update is
scaled by 0.2 * sqrt(max(fan_out, fan_in))) optimizes every trainable 2-D
parameter.  AdamW optimizes everything else: tensors with more than two
dimensions decay, one-dimensional tensors (norm gains, biases, the readout
row is 2-D and therefore Muon) do not.  Both share one state dictionary and
one parameter-group list so a single scheduler and checkpoint cover both.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import math

import torch

NATIVE_MUON_RMS_SCALE = 0.2


class HybridMuonAdamW(torch.optim.Optimizer):
    """Native PyTorch Muon for 2-D tensors and AdamW for everything else."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 4e-4,
        weight_decay: float = 0.04,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr_fn: str = "match_rms_adamw",
        muon_eps: float = 1e-7,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_fused: bool = False,
        muon_rms_scale: float = NATIVE_MUON_RMS_SCALE,
    ) -> None:
        if float(muon_rms_scale) != NATIVE_MUON_RMS_SCALE or adjust_lr_fn != "match_rms_adamw":
            # The recipe uses torch's native coefficient; no rescaled step exists here.
            raise ValueError("this recipe uses native Muon match_rms_adamw with RMS coefficient 0.2")
        parameters = [parameter for parameter in params if parameter.requires_grad]
        if not parameters:
            raise ValueError("HybridMuonAdamW received no trainable parameters")
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError("this PyTorch build does not provide torch.optim.Muon")

        matrix_params = [parameter for parameter in parameters if parameter.ndim == 2]
        adamw_decay = [parameter for parameter in parameters if parameter.ndim > 2]
        adamw_no_decay = [parameter for parameter in parameters if parameter.ndim <= 1]
        if not matrix_params:
            raise ValueError("HybridMuonAdamW requires at least one trainable 2D parameter")

        # Initialize the wrapper's hook infrastructure, then replace this
        # temporary group with the delegate-owned groups below.
        super().__init__(parameters, defaults={"lr": float(lr)})
        self._muon_optimizer = torch.optim.Muon(
            matrix_params, lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, adjust_lr_fn=adjust_lr_fn, eps=muon_eps)
        adamw_groups = []
        if adamw_decay:
            adamw_groups.append({"params": adamw_decay, "weight_decay": float(weight_decay),
                                 "group_name": "adamw_decay"})
        if adamw_no_decay:
            adamw_groups.append({"params": adamw_no_decay, "weight_decay": 0.0,
                                 "group_name": "adamw_no_decay"})
        self._adamw_optimizer = torch.optim.AdamW(
            adamw_groups, lr=lr, betas=adamw_betas, eps=adamw_eps, fused=adamw_fused)

        self._muon_optimizer.param_groups[0]["algorithm"] = "muon"
        self._muon_optimizer.param_groups[0]["group_name"] = "muon_2d"
        for group in self._adamw_optimizer.param_groups:
            group["algorithm"] = "adamw"

        shared_state = defaultdict(dict)
        self.state = shared_state
        self._muon_optimizer.state = shared_state
        self._adamw_optimizer.state = shared_state
        self.param_groups = self._muon_optimizer.param_groups + self._adamw_optimizer.param_groups
        self.defaults = {
            "lr": float(lr), "weight_decay": float(weight_decay), "momentum": float(momentum),
            "nesterov": bool(nesterov), "ns_steps": int(ns_steps), "adjust_lr_fn": adjust_lr_fn,
            "adamw_betas": tuple(float(value) for value in adamw_betas),
        }
        self.partition = {
            "muon_tensors": len(matrix_params),
            "muon_parameters": sum(parameter.numel() for parameter in matrix_params),
            "adamw_decay_tensors": len(adamw_decay),
            "adamw_decay_parameters": sum(parameter.numel() for parameter in adamw_decay),
            "adamw_no_decay_tensors": len(adamw_no_decay),
            "adamw_no_decay_parameters": sum(parameter.numel() for parameter in adamw_no_decay),
        }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._muon_optimizer.step()
        self._adamw_optimizer.step()
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        if not isinstance(self.state, defaultdict):
            self.state = defaultdict(dict, self.state)
        muon_groups = [group for group in self.param_groups if group.get("algorithm") == "muon"]
        adamw_groups = [group for group in self.param_groups if group.get("algorithm") == "adamw"]
        if len(muon_groups) != 1 or not adamw_groups:
            raise RuntimeError("invalid HybridMuonAdamW checkpoint groups: "
                               f"muon={len(muon_groups)} adamw={len(adamw_groups)}")
        self._muon_optimizer.param_groups = muon_groups
        self._adamw_optimizer.param_groups = adamw_groups
        self._muon_optimizer.state = self.state
        self._adamw_optimizer.state = self.state


def LinearWarmupStableDecay(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    start_factor: float = 0.25,
    end_factor: float = 0.0,
    decay_type: str = "linear",
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup, constant plateau, then linear or cosine cooldown.

    The factor at update ``k`` (0-based) multiplies the base learning rate for
    that update; the schedule is stepped once after every optimizer step.
    """
    total_steps = int(total_steps)
    warmup_steps = int(warmup_steps)
    decay_steps = int(decay_steps)
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if min(warmup_steps, decay_steps) < 0:
        raise ValueError("warmup_steps and decay_steps must be non-negative")
    if warmup_steps + decay_steps > total_steps:
        raise ValueError("warmup_steps + decay_steps exceeds total_steps: "
                         f"{warmup_steps} + {decay_steps} > {total_steps}")
    if not 0.0 <= start_factor <= 1.0:
        raise ValueError("start_factor must be in [0, 1]")
    if not 0.0 <= end_factor <= 1.0:
        raise ValueError("end_factor must be in [0, 1]")
    if decay_type not in {"linear", "cosine"}:
        raise ValueError("decay_type must be 'linear' or 'cosine'")
    stable_steps = total_steps - warmup_steps - decay_steps

    def lr_factor(step: int) -> float:
        step = max(0, min(int(step), total_steps))
        if warmup_steps > 0 and step < warmup_steps:
            progress = step / warmup_steps
            return start_factor + (1.0 - start_factor) * progress
        decay_start = warmup_steps + stable_steps
        if step <= decay_start or decay_steps == 0:
            return 1.0
        progress = min(1.0, (step - decay_start) / decay_steps)
        if decay_type == "cosine":
            progress = 0.5 - 0.5 * math.cos(math.pi * progress)
        return 1.0 + (end_factor - 1.0) * progress

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
    scheduler.total_steps = total_steps
    scheduler.warmup_steps = warmup_steps
    scheduler.stable_steps = stable_steps
    scheduler.decay_steps = decay_steps
    scheduler.start_factor = float(start_factor)
    scheduler.end_factor = float(end_factor)
    scheduler.decay_type = decay_type
    return scheduler


def build_optimizer(model: torch.nn.Module, cfg: dict) -> HybridMuonAdamW:
    return HybridMuonAdamW(
        model.parameters(), lr=float(cfg['lr']), weight_decay=float(cfg['weight_decay']),
        momentum=float(cfg['momentum']), nesterov=bool(cfg['nesterov']), ns_steps=int(cfg['ns_steps']),
        adjust_lr_fn=str(cfg['adjust_lr_fn']), muon_eps=float(cfg['muon_eps']),
        adamw_betas=tuple(float(v) for v in cfg['adamw_betas']), adamw_eps=float(cfg['adamw_eps']),
        adamw_fused=bool(cfg['adamw_fused']), muon_rms_scale=float(cfg['muon_rms_scale']))


def build_scheduler(optimizer, cfg: dict, *, total_steps: int, warmup_steps: int, decay_steps: int):
    base_lr = float(optimizer.defaults['lr'])
    if base_lr <= 0.0:
        raise ValueError("optimizer.lr must be positive for the WSD schedule")
    return LinearWarmupStableDecay(
        optimizer, total_steps=total_steps, warmup_steps=warmup_steps, decay_steps=decay_steps,
        start_factor=float(cfg['start_lr']) / base_lr, end_factor=float(cfg['end_lr']) / base_lr,
        decay_type=str(cfg.get('decay_type', 'linear')))


__all__ = ["HybridMuonAdamW", "LinearWarmupStableDecay", "NATIVE_MUON_RMS_SCALE", "build_optimizer",
           "build_scheduler"]

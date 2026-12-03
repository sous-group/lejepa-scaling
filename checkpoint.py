"""Encoder EMA, full-state recovery checkpoints, and preemption coordination.

A checkpoint is one ``torch.save`` file written atomically by rank 0 after a
collective gather of every rank's RNG state.  It carries model/projector
weights, the float32 encoder EMA, optimizer and scheduler state, the committed
update count and sampler state, per-rank RNG, the frozen-manifest identity,
the resolved configuration, and the W&B identity.  Resuming restores all of
it and continues at the next committed global batch.
"""
from __future__ import annotations

import json
import os
import random
import signal
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from sampling import stage_at

FORMAT = 'le_vjepa_scaling_full_state_v1'
REQUEST_MARKER = '.preemption-request'
READY_MARKER = '.preemption-ready.json'
REQUEUE_EXIT_CODE = 75


def write_json_atomic(path: Path, value) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, path)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class EncoderEMA:
    """Encoder-only float32 EMA with configurable decay and update cadence.

    ``decay ** elapsed`` is applied when steps are skipped, matching the
    previous callback; with ``update_every=1`` every update uses the plain
    decay.  Online weights stay untouched; validation swaps the EMA in and
    the online copy back out.
    """

    def __init__(self, encoder: torch.nn.Module, *, decay: float, device, dtype: str = 'float32',
                 update_every: int = 1, start_step: int = 0, completed_updates: int = 0):
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        if update_every < 1:
            raise ValueError("update_every must be >= 1")
        self.decay = float(decay)
        self.update_every = int(update_every)
        self.start_step = int(start_step)
        self.dtype = getattr(torch, dtype)
        self.num_updates = 0
        self.last_step = int(completed_updates)
        self._online: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            self.state = {name: parameter.detach().to(device=device, dtype=self.dtype).clone()
                          for name, parameter in encoder.named_parameters() if parameter.is_floating_point()}

    @torch.no_grad()
    def update(self, encoder: torch.nn.Module, completed_updates: int) -> None:
        step = int(completed_updates)
        if step < self.start_step or step % self.update_every != 0:
            return
        update_decay = self.decay ** max(step - self.last_step, 1)
        for name, parameter in encoder.named_parameters():
            if not parameter.is_floating_point():
                continue
            ema = self.state[name]
            ema.mul_(update_decay).add_(parameter.detach().to(device=ema.device, dtype=ema.dtype),
                                        alpha=1.0 - update_decay)
        self.last_step = step
        self.num_updates += 1

    @torch.no_grad()
    def swap_in(self, encoder: torch.nn.Module) -> None:
        """Install EMA weights for validation; keep exact online copies aside."""
        if self._online:
            raise RuntimeError("EMA validation weights are already active")
        parameters = dict(encoder.named_parameters())
        missing = [name for name in self.state if name not in parameters]
        if missing:
            raise RuntimeError(f"encoder lost EMA-tracked parameters: {missing}")
        self._online = {name: parameters[name].detach().clone() for name in self.state}
        try:
            for name, value in self.state.items():
                parameters[name].copy_(value.to(device=parameters[name].device, dtype=parameters[name].dtype))
        except BaseException:
            self.swap_out(encoder)
            raise

    @torch.no_grad()
    def swap_out(self, encoder: torch.nn.Module) -> None:
        if not self._online:
            return
        parameters = dict(encoder.named_parameters())
        for name, value in self._online.items():
            parameters[name].copy_(value)
        self._online = {}

    @property
    def active(self) -> bool:
        return bool(self._online)

    def state_dict(self) -> dict:
        return dict(decay=self.decay, update_every=self.update_every, start_step=self.start_step,
                    num_updates=self.num_updates, last_step=self.last_step,
                    parameters={name: tensor.detach().cpu() for name, tensor in sorted(self.state.items())})

    def load_state_dict(self, state: dict) -> None:
        if set(state['parameters']) != set(self.state):
            raise RuntimeError('EMA checkpoint tracks a different parameter set')
        if float(state['decay']) != self.decay or int(state['update_every']) != self.update_every:
            raise RuntimeError('EMA checkpoint hyperparameters differ')
        with torch.no_grad():
            for name, value in state['parameters'].items():
                self.state[name].copy_(value.to(device=self.state[name].device, dtype=self.dtype))
        self.num_updates = int(state['num_updates'])
        self.last_step = int(state['last_step'])


# ---------------------------------------------------------------------------
# RNG
# ---------------------------------------------------------------------------

def rng_state() -> dict:
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def set_rng_state(state: dict) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state['cuda'].cpu())


def gather_rng_states(world_size: int) -> list:
    states = [None] * int(world_size)
    state = rng_state()
    if dist.is_available() and dist.is_initialized():
        dist.all_gather_object(states, state)
    else:
        states[0] = state
    return states


# ---------------------------------------------------------------------------
# Full-state files
# ---------------------------------------------------------------------------

def save_atomic(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_payload(path: Path) -> dict:
    payload = torch.load(Path(path), map_location='cpu', weights_only=False)
    if payload.get('format') != FORMAT:
        raise RuntimeError(f'unsupported checkpoint format: {payload.get("format")!r}')
    return payload


def link_or_copy(source: Path, target: Path) -> None:
    """Publish ``target`` as the same file as ``source`` without a second write."""
    temporary = target.with_name(target.name + '.tmp')
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError:
        import shutil
        shutil.copy2(source, temporary)
    os.replace(temporary, target)


class Recovery:
    """Builds, saves, and restores full-state checkpoints for one training run."""

    def __init__(self, *, run_root: Path, model, ema: EncoderEMA, optimizer, scheduler, plan, budget: dict,
                 identity: dict, config: dict, rank: int, world_size: int, retained_policy: dict | None = None):
        self.run_root = Path(run_root)
        self.checkpoints = self.run_root / 'checkpoints'
        self.model, self.ema, self.optimizer, self.scheduler = model, ema, optimizer, scheduler
        self.plan, self.budget, self.identity, self.config = plan, budget, identity, config
        self.rank, self.world_size = int(rank), int(world_size)
        self.saved_milestones: set[int] = set()
        self.retained_policy = retained_policy
        self.retained_points = {p['completed_updates']: p for p in retained_policy['checkpoints']} if retained_policy else {}

    def payload(self, completed_updates: int, *, wandb_identity, extra=None, retained_checkpoint=None) -> dict:
        """Collective: every rank contributes its RNG state; the dict is complete on every rank."""
        step = int(completed_updates)
        return dict(format=FORMAT, completed_updates=step, saved_at=time.time(),
                    model=self.model.state_dict(), ema=self.ema.state_dict(),
                    optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                    sampler=self.plan.state(step), stage=stage_at(step, self.budget), schedule=self.budget,
                    rank_rng=gather_rng_states(self.world_size), manifest=dict(self.identity),
                    config=self.config, wandb=wandb_identity, milestones_saved=sorted(self.saved_milestones),
                    checkpoint_policy=self.retained_policy, retained_checkpoint=retained_checkpoint,
                    run=dict(root=str(self.run_root), job_id=os.environ.get('SLURM_JOB_ID'),
                             restart_count=int(os.environ.get('SLURM_RESTART_COUNT', '0')), **(extra or {})))

    def save(self, path: Path, completed_updates: int, *, wandb_identity, extra=None, retained_checkpoint=None) -> Path:
        """All ranks call this; rank 0 writes atomically; everyone leaves after the barrier."""
        payload = self.payload(completed_updates, wandb_identity=wandb_identity, extra=extra,
                               retained_checkpoint=retained_checkpoint)
        error = None
        if self.rank == 0:
            try:
                save_atomic(path, payload)
            except Exception as exc:  # propagate rank-zero I/O failures to every rank
                error = repr(exc)
        error = broadcast_object(error)
        if error:
            raise RuntimeError(f'failed to publish checkpoint {path}: {error}')
        barrier()
        return path

    def save_rolling(self, completed_updates: int, *, keep: int, wandb_identity) -> Path:
        """``recovery-<step>.pt`` plus ``last.pt``; older rolling files beyond ``keep`` are removed."""
        if self.retained_policy and self.retained_policy['version'] == 'periodic_full_state_v1':
            raise RuntimeError('periodic archives must use save_scheduled; rolling cleanup is disabled')
        path = self.checkpoints / f'recovery-{int(completed_updates):08d}.pt'
        self.save(path, completed_updates, wandb_identity=wandb_identity)
        if self.rank == 0:
            link_or_copy(path, self.checkpoints / 'last.pt')
            rolling = sorted(self.checkpoints.glob('recovery-*.pt'))
            for stale in rolling[:-int(keep)] if keep > 0 else []:
                stale.unlink(missing_ok=True)
        barrier()
        return path

    def save_scheduled(self, completed_updates: int, *, wandb_identity) -> Path | None:
        """Retain a scheduled full state once and atomically publish its recovery alias."""
        step = int(completed_updates)
        if step not in self.retained_points:
            return None
        self.save_retained(step, wandb_identity=wandb_identity)
        path = self.checkpoints / self.retained_points[step]['filename']
        error = None
        if self.rank == 0:
            try:
                link_or_copy(path, self.checkpoints / 'last.pt')
            except Exception as exc:
                error = repr(exc)
        error = broadcast_object(error)
        if error:
            raise RuntimeError(f'failed to publish recovery alias: {error}')
        barrier()
        return path

    def save_last(self, completed_updates: int, *, wandb_identity, extra=None) -> Path:
        """Durable preemption checkpoint at a committed boundary."""
        path = self.checkpoints / 'last.pt'
        return self.save(path, completed_updates, wandb_identity=wandb_identity, extra=extra)

    def save_retained(self, completed_updates: int, *, wandb_identity) -> Path | None:
        """Collectively retain only an EXACT completed-update match; never start a branch.

        A file may predate the recovery checkpoint being resumed. Rank 0 checks
        such a file's metadata with mmap, and every rank skips the completed save.
        This preserves durable scientific files even when a rolling resume replays
        their updates. Scientific files are outside the recovery-* cleanup glob.
        """
        step = int(completed_updates)
        if step != completed_updates or step < 0:
            raise ValueError('retained checkpoints require a nonnegative completed optimizer-update count')
        entry = self.retained_points.get(step)
        if entry is None or step in self.saved_milestones:
            return None
        if int(self.scheduler.last_epoch) != step:
            raise RuntimeError(f'retained checkpoint {step} requested before the optimizer/scheduler completed that update '
                               f'(scheduler={self.scheduler.last_epoch})')
        path = self.checkpoints / entry['filename']
        exists, error = False, None
        if self.rank == 0:
            try:
                exists = path.exists()
                if exists:
                    saved = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
                    if (saved.get('format') != FORMAT or saved.get('completed_updates') != step
                            or saved.get('manifest', {}).get('sha256') != self.identity['sha256']
                            or saved.get('schedule') != self.budget
                            or saved.get('checkpoint_policy') != self.retained_policy
                            or saved.get('retained_checkpoint') != entry):
                        raise RuntimeError('existing retained checkpoint has a different identity or label set')
                    for key in ('training_backend', 'seed', 'seed_per_rank', 'data', 'loader', 'augmentation', 'model', 'projector',
                                'loss', 'optimizer', 'scheduler', 'ema', 'precision', 'compilation', 'validation'):
                        if saved.get('config', {}).get(key) != self.config.get(key):
                            raise RuntimeError(f'existing retained checkpoint has different scientific setting: {key}')
            except Exception as exc:
                error = repr(exc)
        exists, error = broadcast_object((exists, error))
        if error:
            raise RuntimeError(f'refusing to overwrite retained checkpoint {path}: {error}')
        self.saved_milestones.add(step)
        if exists:
            return None
        try:
            self.save(path, step, wandb_identity=wandb_identity, retained_checkpoint=entry)
        except Exception:
            self.saved_milestones.discard(step)
            raise
        if self.rank == 0:
            print(f"[checkpoint] retained full-state {', '.join(entry['labels'])} at update {step}: {path}", flush=True)
        return path

    def restore(self, payload: dict) -> int:
        """Load every component and this rank's RNG; return the committed update count."""
        if payload.get('format') != FORMAT:
            raise RuntimeError('checkpoint format is not this hybrid recipe')
        for key in ('training_backend', 'seed', 'seed_per_rank', 'data', 'loader', 'augmentation', 'model', 'projector',
                    'loss', 'optimizer', 'scheduler', 'ema', 'precision', 'compilation', 'validation'):
            if payload.get('config', {}).get(key) != self.config.get(key):
                raise RuntimeError(f'checkpoint scientific configuration differs: {key}')
        if payload['manifest']['sha256'] != self.identity['sha256']:
            raise RuntimeError('checkpoint frozen mixture identity differs from this run')
        if payload['schedule'] != self.budget:
            raise RuntimeError('checkpoint schedule differs from the frozen manifest schedule')
        if len(payload['rank_rng']) != self.world_size:
            raise RuntimeError('checkpoint was written by a different world size')
        if (self.retained_policy is not None and payload.get('checkpoint_policy') is not None
                and payload['checkpoint_policy'] != self.retained_policy):
            raise RuntimeError('checkpoint retention policy differs from this run')
        step = int(payload['completed_updates'])
        if payload['sampler'] != self.plan.state(step) or payload['stage'] != stage_at(step, self.budget):
            raise RuntimeError('checkpoint sampler state/stage disagree with the committed update')
        self.model.load_state_dict(payload['model'], strict=True)
        self.ema.load_state_dict(payload['ema'])
        self.optimizer.load_state_dict(payload['optimizer'])
        self.scheduler.load_state_dict(payload['scheduler'])
        if int(self.scheduler.last_epoch) != step:
            raise RuntimeError('scheduler position differs from the committed update')
        self.saved_milestones = set(int(s) for s in payload.get('milestones_saved', ()))
        set_rng_state(payload['rank_rng'][self.rank])
        return step


# ---------------------------------------------------------------------------
# Collectives
# ---------------------------------------------------------------------------

def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def broadcast_object(value, src: int = 0):
    if dist.is_available() and dist.is_initialized():
        box = [value]
        dist.broadcast_object_list(box, src=src)
        return box[0]
    return value


# ---------------------------------------------------------------------------
# Preemption
# ---------------------------------------------------------------------------

class Preemption:
    """Deferred signals: a TERM/USR1/USR2 only raises a flag; the loop acts at a boundary.

    Slurm signals the batch script (``--signal=B:TERM@600``), which touches
    the request marker; ranks may also receive the signal directly.  Every
    update, all ranks agree (MAX all-reduce) whether a request is pending.
    """

    def __init__(self, run_root: Path, rank: int, device):
        self.run_root = Path(run_root)
        self.rank = int(rank)
        self.device = device
        self.flag = False
        self.request_marker = self.run_root / REQUEST_MARKER
        self.ready_marker = self.run_root / READY_MARKER

    def install(self) -> None:
        for name in ('SIGTERM', 'SIGUSR1', 'SIGUSR2'):
            signal.signal(getattr(signal, name), self._handler)

    def _handler(self, signum, frame) -> None:
        self.flag = True

    @staticmethod
    def restart_count() -> int:
        return int(os.environ.get('SLURM_RESTART_COUNT', '0'))

    def requested(self) -> bool:
        requested = self.flag
        if self.rank == 0:
            requested |= self.request_marker.is_file()
        flag = torch.tensor(int(requested), dtype=torch.int32, device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def publish_ready(self, checkpoint: Path, completed_updates: int) -> None:
        if self.rank == 0:
            write_json_atomic(self.ready_marker, dict(
                status='checkpoint_ready', job_id=os.environ.get('SLURM_JOB_ID'),
                restart_count=self.restart_count(), completed_updates=int(completed_updates),
                checkpoint=str(checkpoint), run_root=str(self.run_root)))
        barrier()


__all__ = ['EncoderEMA', 'FORMAT', 'Preemption', 'READY_MARKER', 'REQUEST_MARKER', 'REQUEUE_EXIT_CODE',
           'Recovery', 'barrier', 'broadcast_object', 'gather_rng_states', 'load_payload', 'rng_state', 'save_atomic', 'set_rng_state', 'write_json_atomic']

"""SPT/Lightning training with frozen mixture, full-state recovery and SSL validation.

Stable-pretraining's inherited training_step owns backward, clipping, optimizer
and scheduler steps. Lightning owns precision, DDP wrapping and iteration.
Recipe hooks retain the existing committed-update sampler, encoder EMA, .pt
checkpoint format, Slurm requeue and validation behavior.
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset
import lightning as pl
from lightning.fabric.plugins.environments import SLURMEnvironment
from lightning.pytorch.strategies import DDPStrategy
import stable_pretraining as spt
from stable_pretraining.callbacks.registry import ModuleRegistryCallback

import checkpoint as ckpt
import data as datamod
import model as modeling
import optim
import sampling
from decode import verify_native_assets

ROOT = Path(__file__).resolve().parent


class CurrentStreamDDPStrategy(DDPStrategy):
    """Create AccumulateGrad nodes on the stream used for training.

    Lightning's auxiliary-stream DDP constructor produces a stream mismatch
    warning with this pinned PyTorch build. The encoder uses ordinary Inductor
    compilation, so initialize DDP on the current forward/backward stream.
    """

    def _setup_model(self, module):
        return torch.nn.parallel.DistributedDataParallel(
            module=module, device_ids=self.determine_ddp_device_ids(), **self._ddp_kwargs)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def fingerprint(value) -> str:
    """Order-stable SHA-256 of nested tensors/arrays/scalars (smoke-test identities)."""
    digest = hashlib.sha256()

    def add(x):
        if torch.is_tensor(x):
            a = x.detach().cpu().contiguous()
            digest.update(str((str(a.dtype), tuple(a.shape))).encode())
            digest.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, np.ndarray):
            digest.update(str((str(x.dtype), x.shape)).encode())
            digest.update(x.tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=str):
                add(key)
                add(x[key])
        elif isinstance(x, (tuple, list)):
            for item in x:
                add(item)
        else:
            digest.update(repr(x).encode())

    add(value)
    return digest.hexdigest()


def append_jsonl(path: Path, row: dict) -> None:
    with Path(path).open('a') as stream:
        stream.write(json.dumps(row, sort_keys=True) + '\n')


class AlignedGC:
    """Cyclic GC only at shared update boundaries; reference counting stays on.

    Automatic collection is disabled after warmup; collections run every
    ``interval`` updates on all ranks together (a stall on one rank would
    otherwise desynchronize the others).  Set-up objects are frozen once.
    """

    def __init__(self, cfg: dict, start_step: int, rank: int):
        self.enabled = bool(cfg.get('enabled', True))
        self.interval = int(cfg.get('interval_steps', 200))
        self.freeze = bool(cfg.get('freeze', True))
        self.next_step = int(start_step) + int(cfg.get('warmup_steps', 50))
        self.rank = rank
        self.previous_enabled = gc.isenabled()
        self.owns_freeze = False
        self.active = False
        self.collections: list[dict] = []

    def maybe_collect(self, step: int) -> None:
        if not self.enabled or step < self.next_step:
            return
        gc.disable()
        started = time.perf_counter()
        ckpt.barrier()
        collected = gc.collect()
        if not self.active and self.freeze and gc.get_freeze_count() == 0:
            gc.freeze()
            self.owns_freeze = True
        self.active = True
        ckpt.barrier()
        wall_ms = (time.perf_counter() - started) * 1000
        self.next_step = step + self.interval
        self.collections.append(dict(step=step, collected=collected, wall_ms=wall_ms))
        if self.rank == 0:
            print(f'[aligned-gc] step={step} wall_ms={wall_ms:.2f} collected={collected}', flush=True)

    def restore(self) -> None:
        if self.owns_freeze:
            gc.unfreeze()
            self.owns_freeze = False
        (gc.enable if self.previous_enabled else gc.disable)()
        self.active = False


class ProfileWindow:
    """Synchronized clips/s over ``measure`` updates after ``warmup`` updates."""

    def __init__(self, cfg: dict, output_dir: Path, rank: int, world_size: int, device):
        self.warmup, self.measure = int(cfg['warmup']), int(cfg['measure'])
        self.output_dir, self.rank, self.world_size, self.device = Path(output_dir), rank, world_size, device
        self.started = self.ended = None
        self.rows: list[dict] = []
        self.report = None

    def after_update(self, completed: int, batch: dict, loss: float, step_wall_ms: float) -> None:
        if self.warmup < completed <= self.warmup + self.measure:
            self.rows.append(dict(update=completed, step_wall_ms=step_wall_ms, loss=loss,
                                  pipeline_ms={k: float(v) for k, v in batch['timings_ms'].items()}))
        if completed == self.warmup:
            torch.cuda.synchronize(self.device)
            ckpt.barrier()
            self.started = time.perf_counter()
        elif completed == self.warmup + self.measure:
            torch.cuda.synchronize(self.device)
            ckpt.barrier()
            self.ended = time.perf_counter()
            self._finish(batch)

    def _finish(self, batch: dict) -> None:
        elapsed = self.ended - self.started
        rank_row = dict(rank=self.rank, seconds=elapsed, loss=self.rows[-1]['loss'] if self.rows else None)
        ranks = [None] * self.world_size
        if dist.is_available() and dist.is_initialized():
            dist.all_gather_object(ranks, rank_row)
        else:
            ranks[0] = rank_row
        self.output_dir.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for row in self.rows for k in row['pipeline_ms']})
        summary = {k: dict(mean=float(np.mean([r['pipeline_ms'][k] for r in self.rows if k in r['pipeline_ms']])),
                           max=float(np.max([r['pipeline_ms'][k] for r in self.rows if k in r['pipeline_ms']])))
                   for k in keys}
        per_rank = dict(rank=self.rank, measured_updates=len(self.rows),
                        step_wall_ms=dict(mean=float(np.mean([r['step_wall_ms'] for r in self.rows])),
                                          max=float(np.max([r['step_wall_ms'] for r in self.rows]))),
                        pipeline_ms=summary, updates=self.rows)
        ckpt.write_json_atomic(self.output_dir / f'profile-rank{self.rank}.json', per_rank)
        if self.rank == 0:
            clips = self.measure * int(batch['global_frame'].shape[0]) * self.world_size
            seconds = max(item['seconds'] for item in ranks)
            self.report = dict(scope='synchronized production training window, including loader waits',
                               warmup_updates=self.warmup, measured_updates=self.measure, global_clips=clips,
                               seconds=seconds, global_clips_per_second=clips / seconds, ranks=ranks,
                               runtime={name: importlib.metadata.version(name)
                                        for name in ('torch', 'pylance', 'numpy', 'einops')},
                               hip=torch.version.hip, python=sys.version)
            ckpt.write_json_atomic(self.output_dir / 'synchronized-throughput.json', self.report)
            print(f'[profile] {clips / seconds:.2f} clips/s over {self.measure} updates', flush=True)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(self, plan: dict):
        self.plan = plan
        self.cfg = plan['config']
        self.budget = plan['budget']
        self.mode = plan['mode']
        self.run_root = Path(plan['output'])
        self.bounded = plan.get('bounded') or {}
        self.rank = int(os.environ.get('SLURM_PROCID', os.environ.get('RANK', '0')))
        self.world_size = int(os.environ.get('SLURM_NTASKS', os.environ.get('WORLD_SIZE', '1')))
        self.local_rank = datamod.environment_local_rank()
        self.restart_count = ckpt.Preemption.restart_count()
        self.total_updates = int(self.budget['total_steps'])
        self.checkpoint_policy = sampling.retained_checkpoint_policy(self.cfg, self.budget)
        if plan.get('checkpoint_policy', self.checkpoint_policy) != self.checkpoint_policy:
            raise RuntimeError('checkpoint retention policy changed after planning')
        self.log_every = int(self.bounded.get('log_every', self.cfg['logging']['log_every_n_updates']))
        self.validation_every = int(self.bounded.get('validation_every', self.cfg['validation']['every_n_updates']))
        self.stop_after = self.bounded.get('stop_after')
        self.signal_at = self.bounded.get('signal_at')
        self.wandb_run = None
        self.wandb_identity = None

    def log(self, message: str) -> None:
        if self.rank == 0:
            print(message, flush=True)

    # -- setup --------------------------------------------------------------

    def setup_distributed(self) -> None:
        if self.world_size != int(self.cfg['data']['world_size']):
            raise RuntimeError(f"this recipe needs {self.cfg['data']['world_size']} ranks, got {self.world_size}")
        torch.set_float32_matmul_precision(str(self.cfg['precision']['float32_matmul_precision']))
        if not torch.cuda.is_available():
            raise RuntimeError('training requires ROCm GPUs')
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device('cuda', self.local_rank)
        dist.init_process_group('nccl', init_method='env://', rank=self.rank, world_size=self.world_size,
                                device_id=self.device, timeout=dt.timedelta(minutes=15))
        seed = int(self.cfg['seed']) + (self.rank if bool(self.cfg.get('seed_per_rank', True)) else 0)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.effective_seed = seed

    def setup_data(self) -> None:
        manifest, identity = sampling.load_manifest(self.plan['manifest']['path'], verify=False)
        if identity != self.plan['manifest']['sha256']:
            raise RuntimeError('frozen manifest changed after the plan was written')
        if manifest['schedule'] != self.budget:
            raise RuntimeError('frozen schedule differs from the plan budget')
        if int(self.cfg['seed']) != int(manifest['seed']):
            raise RuntimeError('run seed differs from the frozen manifest seed')
        self.manifest = manifest
        self.identity = dict(path=str(self.plan['manifest']['path']), sha256=identity)
        data_cfg, loader, aug = self.cfg['data'], self.cfg['loader'], self.cfg['augmentation']
        self.training = datamod.TrainingStream(
            manifest, rank=self.rank, world_size=self.world_size, batch_size=int(data_cfg['batch_per_rank']),
            seed=int(self.cfg['seed']), loader=loader, augmentation=aug)
        val_cfg = self.cfg['validation']
        batch_size = int(val_cfg['global_batch']) // self.world_size
        self.validation = [datamod.MixedValidationStream(
            manifest, rank=self.rank, world_size=self.world_size, batch_size=batch_size,
            seed=int(val_cfg['seed']), loader=loader, augmentation=aug,
            batches=int(val_cfg['global_batches']))]
        datamod.check_disjoint(self.training.sources, self.validation[0].sources)
        self.plan_sampler = self.training.plan
        self.validation_protocol = sampling.mixed_validation_protocol(self.cfg, manifest)
        if self.validation_protocol != self.plan['validation_protocol']:
            raise RuntimeError('mixed held-out protocol changed after planning')
        self.views = datamod.build_view_preparer(self.device, aug)

    def setup_model(self) -> None:
        cfg = self.cfg
        encoder = modeling.build_encoder(cfg['model'])
        projector = modeling.build_projector(cfg['model'], cfg['projector'])
        self.net = modeling.LeVJEPA(encoder, projector).to(self.device)
        self.sigreg = modeling.build_sigreg(cfg['loss']['sigreg']).to(self.device)
        self.validation_sigreg = modeling.build_sigreg(cfg['loss']['sigreg']).to(self.device)
        self.sigreg_weight = float(cfg['loss']['sigreg_weight'])
        self.clip_norm = float(cfg['loss']['gradient_clip_norm'])
        self.optimizer = optim.build_optimizer(self.net, cfg['optimizer'])
        self.scheduler = optim.build_scheduler(self.optimizer, cfg['scheduler'], total_steps=self.total_updates,
                                               warmup_steps=int(cfg['scheduler']['warmup_steps']),
                                               decay_steps=int(self.budget['decay_steps']))
        self.log(f"[model] ViT-{self.checkpoint_policy['model']} encoder {sum(p.numel() for p in encoder.parameters()):,} parameters; "
                 f"optimizer partition {self.optimizer.partition}")

    def setup_recovery(self) -> None:
        """EMA and recovery state, created only after DDP broadcast rank 0's weights.

        Ranks build the encoder from different seeds; the DDP constructor makes
        every rank start from rank 0's initialization.  Snapshotting the EMA
        before that broadcast would leave ranks 1..7 tracking weights that never
        trained (the previous callback initialized after the sync as well).
        """
        cfg = self.cfg
        ema_cfg = cfg['ema']
        self.ema = ckpt.EncoderEMA(self.net.encoder, decay=float(ema_cfg['decay']), device=self.device,
                                   dtype=str(ema_cfg['dtype']), update_every=int(ema_cfg['update_every']),
                                   start_step=int(ema_cfg['start_step']))
        self.recovery = ckpt.Recovery(run_root=self.run_root, model=self.net, ema=self.ema, optimizer=self.optimizer,
                                      scheduler=self.scheduler, plan=self.plan_sampler, budget=self.budget,
                                      identity=self.identity, config=cfg, rank=self.rank, world_size=self.world_size,
                                      retained_policy=self.checkpoint_policy)

    def restore_if_needed(self) -> int:
        """Explicit ``--resume-checkpoint`` or the run's own ``checkpoints/last.pt`` after a requeue."""
        candidate = self.plan.get('resume_checkpoint')
        own_last = self.run_root / 'checkpoints' / 'last.pt'
        if own_last.is_file():
            candidate = str(own_last)
        if not candidate:
            self.log('[resume] fresh run')
            return 0
        payload = getattr(self, 'resume_payload', None) or ckpt.load_payload(candidate)
        if sampling_config_differs(payload['config'], self.cfg):
            raise RuntimeError('checkpoint scientific configuration differs from this plan')
        completed = self.recovery.restore(payload)
        self.wandb_identity = payload.get('wandb')
        self.resume_payload = None
        self.resume_rng = ckpt.rng_state()
        self.restored_from = str(candidate)
        self.log(f'[resume] restored full state at update {completed} from {candidate}')
        return completed

    def setup_wandb(self, resumed: bool) -> None:
        cfg = self.cfg['wandb']
        if self.rank != 0 or not bool(cfg.get('enabled', True)):
            return
        import wandb
        wandb_dir = self.run_root / '.wandb'
        wandb_dir.mkdir(parents=True, exist_ok=True)
        kwargs = dict(project=cfg['project'], entity=cfg.get('entity'), name=self.plan['name'], group=cfg.get('group'),
                      job_type=self.plan.get('job_type', cfg.get('job_type')), tags=list(cfg.get('tags', ())),
                      dir=str(wandb_dir), config=dict(self.cfg, plan=dict(mode=self.mode, name=self.plan['name'])))
        if self.wandb_identity:
            if self.wandb_identity.get('project') != cfg['project']:
                raise RuntimeError('resumed W&B project differs from the saved run identity')
            kwargs.update(id=self.wandb_identity['id'], resume='must')
        self.wandb_run = wandb.init(**kwargs)
        identity = dict(id=self.wandb_run.id, project=self.wandb_run.project, entity=self.wandb_run.entity)
        if self.wandb_identity and identity != self.wandb_identity:
            raise RuntimeError('resumed W&B identity differs from the full-state checkpoint')
        self.wandb_identity = identity
        ckpt.write_json_atomic(self.run_root / 'wandb_identity.json', identity)
        self.log(f"[wandb] {'resumed' if resumed else 'new'} run {identity}")

    def write_run_manifest(self, completed: int) -> None:
        if self.rank != 0:
            return
        manifest = dict(
            config=self.cfg, plan=dict(mode=self.mode, name=self.plan['name'], bounded=self.bounded,
                                       profile=self.plan.get('profile')),
            frozen_manifest=self.identity, schedule=self.budget, start_update=completed,
            effective_seed_rank0=self.effective_seed, world_size=self.world_size,
            runtime=dict(torch=torch.__version__, hip=torch.version.hip, python=sys.version,
                         packages={name: importlib.metadata.version(name)
                                   for name in ('torch', 'pylance', 'numpy', 'einops', 'wandb', 'stable-pretraining', 'lightning')}),
            native=verify_native_assets(), wandb=self.wandb_identity, job_id=os.environ.get('SLURM_JOB_ID'),
            restart_count=self.restart_count, host=os.uname().nodename,
            validation_protocol=self.validation_protocol,
            validation_notes=['EMA encoder, online projector', 'per-rank BatchNorm with restored buffers',
                              '40 mixed held-out batches; pooled ECFs; fixed directions; isolated RNG'])
        ckpt.write_json_atomic(self.run_root / f'run_manifest-restart{self.restart_count}.json', manifest)

    # -- one update ---------------------------------------------------------

    def check_finite(self, loss: torch.Tensor, completed_before: int, stage: str) -> None:
        bad = (~torch.isfinite(loss.detach()).all()).to(torch.int32)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bool(bad.item()):
            path = self.run_root / f'nonfinite-loss-rank{self.rank}.json'
            ckpt.write_json_atomic(path, dict(stage=stage, rank=self.rank, completed_updates=completed_before,
                                              action='abort all ranks; no automatic NaN retry'))
            raise FloatingPointError(f'non-finite {stage} loss on at least one rank after {completed_before} updates')

    def training_objective(self, batch: dict) -> dict:
        """SPT calls this inside Lightning's bf16 training-step context."""
        global_view, local_views = self.views(batch)
        projections = self.net(global_view, local_views)
        return modeling.multiview_objective(projections, self.sigreg, self.sigreg_weight, self.world_size)

    # -- validation ---------------------------------------------------------

    def validation_due(self, completed: int) -> bool:
        return completed > 0 and (completed % self.validation_every == 0 or (
            bool(self.cfg['validation']['at_end']) and completed == self.total_updates))

    def validation_step(self, batch_index: int, batch: dict) -> torch.Tensor:
        """Use the unchanged training objective, with an independently seeded sketch."""
        seed = (int(self.cfg['validation']['seed']) + batch_index * 10007 + self.rank * 101) % (1 << 63)
        buffers = {name: value.detach().clone() for name, value in self.net.named_buffers()}
        try:
            torch.random.default_generator.manual_seed(seed)
            if self.device.type == 'cuda':
                torch.cuda.manual_seed(seed)
            with torch.no_grad(), torch.autocast(self.device.type,
                    dtype=getattr(torch, self.cfg['precision']['autocast_dtype']), cache_enabled=False):
                global_view, local_views = self.views(batch)
                for buffer in self.net.buffers():
                    dist.broadcast(buffer, src=0)
                projections = self.net(global_view, local_views)
                # Match the formal mixed sweep independently of encoder RNG consumption.
                direction_seed = (int(self.cfg['validation']['direction_seed']) + seed) % (1 << 63)
                torch.random.default_generator.manual_seed(direction_seed)
                if self.device.type == 'cuda':
                    torch.cuda.manual_seed(direction_seed)
                output = modeling.multiview_objective(projections, self.validation_sigreg,
                                                      self.sigreg_weight, self.world_size)
        finally:
            with torch.no_grad():
                for name, value in self.net.named_buffers():
                    value.copy_(buffers[name])
        values = torch.stack([output[name].detach().float() for name in modeling.METRIC_NAMES])
        self.check_finite(values, -1, 'validation')
        return values.to(torch.float64)

    def evaluate_mixed(self) -> dict:
        """Isolate the complete validation lifecycle, including lazy native setup."""
        stream = self.validation[0]
        rng = ckpt.rng_state()
        modes = [(module, module.training) for module in self.net.modules()]
        buffers = {name: value.detach().clone() for name, value in self.net.named_buffers()}
        rows = []
        counts = np.zeros(4, dtype=np.int64)
        iterator = None
        try:
            self.ema.swap_in(self.net.encoder)
            self.net.train(True)  # Retain token dropping and local projector batch statistics.
            with torch.no_grad(), modeling.disable_drop_path(self.net.encoder):
                iterator = stream.iterate(0, stream.total_batches)
                for batch in iterator:
                    index = int(batch['batch_index'])
                    rows.append(self.validation_step(index, batch))
                    counts += np.bincount(stream.draws(index)[:, 0], minlength=4)
        finally:
            try:
                if iterator is not None:
                    iterator.close()
            finally:
                try:
                    stream.close()
                finally:
                    self.ema.swap_out(self.net.encoder)
                    with torch.no_grad():
                        for name, value in self.net.named_buffers():
                            value.copy_(buffers[name])
                    for module, mode in modes:
                        module.training = mode
                    ckpt.set_rng_state(rng)
        if len(rows) != stream.total_batches:
            raise RuntimeError('incomplete mixed validation')
        packed = torch.stack(rows)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed /= self.world_size
        source_counts = torch.as_tensor(counts, device=self.device)
        dist.all_reduce(source_counts, op=dist.ReduceOp.SUM)
        actual_counts = source_counts.cpu().tolist()
        if actual_counts != list(sampling.cumulative_draws(stream.total_batches)):
            raise RuntimeError(f'incorrect mixed validation coverage: {actual_counts}')
        means = packed.mean(0).tolist()
        return dict(metrics={f'validate/mixed/{name}': value for name, value in zip(modeling.METRIC_NAMES, means)},
                    per_batch=[dict(batch=i, **dict(zip(modeling.METRIC_NAMES, values)))
                               for i, values in enumerate(packed.cpu().tolist())],
                    source_counts=dict(zip(sampling.NAMES, actual_counts)))

    def publish_validation(self, row: dict) -> None:
        if self.rank != 0:
            return
        if not hasattr(self, '_recorded_validation_steps'):
            self._recorded_validation_steps = set()
            curves = self.run_root / self.cfg['logging']['curves_file']
            if curves.exists():
                for line in curves.open():
                    try:
                        old = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # A crash may leave a partial trailing line.
                    if old.get('kind') == 'validation' and old.get('protocol_sha256') == self.validation_protocol['sha256']:
                        self._recorded_validation_steps.add(old['step'])
        if row['step'] not in self._recorded_validation_steps:
            self.record(row, wandb_metrics=row['metrics'], step=row['step'])
            self._recorded_validation_steps.add(row['step'])

    def validate(self, completed: int) -> dict:
        path = self.run_root / 'validation' / f'step-{completed:08d}.json'
        cached, error = None, None
        if self.rank == 0 and path.exists():
            try:
                cached = json.loads(path.read_text())
                if cached['step'] != completed or cached['protocol_sha256'] != self.validation_protocol['sha256']:
                    raise RuntimeError('existing validation result has a conflicting identity')
            except Exception as exc:
                error = repr(exc)
        cached, error = ckpt.broadcast_object((cached, error))
        if error:
            raise RuntimeError(error)
        if cached is not None:
            self.publish_validation(cached)
            return cached['metrics']
        started = time.perf_counter()
        before = self.smoke_fingerprints() if self.mode == 'smoke' else None
        result = self.evaluate_mixed()
        if before is not None:
            if before != self.smoke_fingerprints():
                raise RuntimeError('validation changed training state')
            # Re-evaluate unchanged weights to exercise fixed augmentations, masks and directions.
            repeated = self.evaluate_mixed()
            if result != repeated or before != self.smoke_fingerprints():
                raise RuntimeError('mixed validation is not repeatable or isolated')
            receipt = self.run_root / 'smoke' / f'validation-isolation-{completed}-rank{self.rank}.json'
            receipt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_json_atomic(receipt, dict(status='passed', completed_updates=completed,
                protocol_sha256=self.validation_protocol['sha256'], repeatable=True,
                peak_allocated_gib=torch.cuda.max_memory_allocated(self.device) / 2**30,
                before=before, after=self.smoke_fingerprints()))
        result['metrics']['validate/seconds'] = time.perf_counter() - started
        row = dict(kind='validation', step=completed, model=self.cfg['model']['scale'],
                   protocol_sha256=self.validation_protocol['sha256'], validation_protocol=self.validation_protocol,
                   bvd_epoch=self.plan_sampler.state(completed)['sources']['bvd']['passes'], **result)
        error = None
        if self.rank == 0:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                ckpt.write_json_atomic(path, row)
                self.publish_validation(row)
            except Exception as exc:
                error = repr(exc)
        error = ckpt.broadcast_object(error)
        if error:
            raise RuntimeError(f'failed to publish validation: {error}')
        self.log(f"[validation] update {completed}: mixed loss {row['metrics']['validate/mixed/loss']:.5f} "
                 f"({row['metrics']['validate/seconds']:.0f}s)")
        return row['metrics']

    # -- logging ------------------------------------------------------------

    def record(self, row: dict, *, wandb_metrics: dict | None = None, step: int | None = None) -> None:
        if self.rank != 0:
            return
        append_jsonl(self.run_root / self.cfg['logging']['curves_file'], row)
        if self.wandb_run is not None and wandb_metrics:
            self.wandb_run.log(wandb_metrics, step=step)

    def log_training(self, completed: int, output: dict, step_wall_ms: float, batch: dict) -> None:
        values = torch.stack([output[name].detach().to(torch.float32) for name in modeling.METRIC_NAMES])
        dist.all_reduce(values, op=dist.ReduceOp.AVG)
        if self.rank != 0:
            return
        metrics = {f'fit/{name}': float(v) for name, v in zip(modeling.METRIC_NAMES, values.tolist())}
        state = self.plan_sampler.state(completed)
        stage = sampling.stage_at(completed, self.budget)
        lrs = [float(group['lr']) for group in self.optimizer.param_groups]
        exposure = {f'exposure/{name}/{key}': value for name, source in state['sources'].items()
                    for key, value in source.items()}
        exposure['exposure/bvd_epoch'] = state['sources']['bvd']['passes']
        wandb_metrics = dict(metrics, **exposure, **{'hparams/lr': lrs[0], 'perf/step_wall_ms': step_wall_ms,
                                                   'perf/pipeline_total_ms': float(batch['timings_ms'].get('total', 0.0))})
        self.record(dict(kind='train', step=completed, stage=stage, bvd_epoch=state['sources']['bvd']['passes'],
                         sampler=state, lr=lrs, metrics=metrics, step_wall_ms=step_wall_ms),
                    wandb_metrics=wandb_metrics, step=completed)
        print(f"[train] update {completed}/{self.total_updates} {stage} loss={metrics['fit/loss']:.4f} "
              f"pred={metrics['fit/pred_loss']:.4f} sigreg={metrics['fit/sigreg_loss']:.2f} lr={lrs[0]:.3e} "
              f"{step_wall_ms:.0f}ms", flush=True)

    # -- smoke rehearsal ----------------------------------------------------

    def smoke_fingerprints(self) -> dict:
        return dict(parameters=fingerprint(dict(self.net.named_parameters())),
                    buffers=fingerprint(dict(self.net.named_buffers())),
                    optimizer=fingerprint(self.optimizer.state_dict()),
                    scheduler=fingerprint(self.scheduler.state_dict()),
                    ema=fingerprint(self.ema.state), ema_counters=fingerprint(dict(num_updates=self.ema.num_updates,
                                                                                    last_step=self.ema.last_step)),
                    rng=fingerprint(ckpt.rng_state()))

    def smoke_request_preemption(self, completed: int) -> None:
        """Write pre-preemption identities, then send the real Slurm TERM to this job."""
        records = self.run_root / 'smoke'
        records.mkdir(parents=True, exist_ok=True)
        row = dict(completed_updates=completed, next_request=self.training.request_digests.get(completed),
                   wandb_id=(self.wandb_identity or {}).get('id'), **self.smoke_fingerprints())
        ckpt.write_json_atomic(records / f'before-rank{self.rank}.json', row)
        if self.rank == 0:
            os.kill(os.getpid(), signal.SIGTERM)  # a direct rank signal is also deferred
            subprocess.run(['scancel', '--signal=TERM', '--batch', os.environ['SLURM_JOB_ID']], check=True)
            deadline = time.monotonic() + 15
            while not self.preemption.request_marker.is_file():
                if time.monotonic() > deadline:
                    raise RuntimeError('batch script did not record the TERM request')
                time.sleep(0.05)
        ckpt.barrier()

    def smoke_check_resume(self, completed: int) -> dict:
        saved = json.loads((self.run_root / 'smoke' / f'before-rank{self.rank}.json').read_text())
        saved_rank0 = json.loads((self.run_root / 'smoke' / 'before-rank0.json').read_text())
        current = self.smoke_fingerprints()
        checks = {f'{key}_restored': saved[key] == current[key] for key in
                  ('parameters', 'optimizer', 'scheduler', 'ema', 'ema_counters', 'rng')}
        # Projector BatchNorm statistics are per rank between forwards; the
        # checkpoint holds rank 0's, which DDP broadcasts anyway at the next forward.
        checks['buffers_restored'] = saved_rank0['buffers'] == current['buffers']
        checks['cursor_restored'] = int(saved['completed_updates']) == completed
        checks['scheduler_position'] = int(self.scheduler.last_epoch) == completed
        if self.rank == 0:
            checks['wandb_id_restored'] = saved['wandb_id'] == (self.wandb_identity or {}).get('id')
        return checks

    def smoke_finish(self, completed: int, checks: dict, losses: list) -> None:
        records = self.run_root / 'smoke'
        result = dict(status='passed' if all(checks.values()) else 'failed', rank=self.rank,
                      job_id=os.environ.get('SLURM_JOB_ID'), restart_count=self.restart_count,
                      end_update=completed, scheduler_step=int(self.scheduler.last_epoch), losses=losses,
                      checks=checks, wandb=self.wandb_identity, cross_blob_windows=self.training.cross_blob_windows)
        ckpt.write_json_atomic(records / f'after-rank{self.rank}.json', result)
        ckpt.barrier()
        if self.rank == 0:
            rows = [json.loads(p.read_text()) for p in sorted(records.glob('after-rank*.json'))]
            status = 'passed' if len(rows) == self.world_size and all(r['status'] == 'passed' for r in rows) else 'failed'
            ckpt.write_json_atomic(self.run_root / 'smoke-summary.json',
                                   dict(status=status, ranks=rows, manifest_sha256=self.identity['sha256'],
                                        signal_at=self.signal_at, stop_after=self.stop_after))
            print(f'[smoke] {status}: TERM/requeue restored parameters, optimizer, EMA, scheduler, RNG, cursor'
                  ' and W&B identity', flush=True)
        ckpt.barrier()

    # -- preemption ---------------------------------------------------------

    def preempt(self, completed: int) -> None:
        if (self.mode == 'train' and self.cfg['checkpoint']['retention_policy'] == sampling.PERIODIC_POLICY_VERSION
                and completed in self.recovery.retained_points):
            path = self.recovery.save_scheduled(completed, wandb_identity=self.wandb_identity)
        else:
            path = self.recovery.save_last(completed, wandb_identity=self.wandb_identity,
                                           extra=dict(reason='preemption request'))
        self.preemption.publish_ready(path, completed)
        self.log(f'[preemption] durable checkpoint at update {completed}: {path}; stopping SPT for requeue')
        self.preempted = True
        self.lightning_trainer.should_stop = True

    def shutdown(self, iterator=None) -> None:
        if iterator is not None:
            iterator.close()
        self.training.close()
        for stream in self.validation:
            stream.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()
            self.wandb_run = None
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()

    # -- SPT/Lightning lifecycle --------------------------------------------

    def start_fit(self) -> None:
        # Lightning has already synchronized parameters/buffers through DDP.
        self.setup_recovery()
        completed = self.restore_if_needed()
        if completed != self.start_update:
            raise RuntimeError('resume cursor changed between planning and SPT setup')
        self.completed = completed
        self.setup_wandb(completed > 0 or self.plan.get('resume_checkpoint') is not None)
        self.wandb_identity = ckpt.broadcast_object(self.wandb_identity)
        self.preemption = ckpt.Preemption(self.run_root, self.rank, self.device)
        # Override Lightning's TERM handler: only our committed-boundary requeue
        # protocol may stop this allocation, never Lightning's immediate exception.
        self.preemption.install()
        self.write_run_manifest(completed)
        self.gc_control = AlignedGC(self.cfg['runtime_gc'], completed, self.rank)
        self.profile_window = ProfileWindow(self.plan['profile'], self.run_root / 'performance',
                                           self.rank, self.world_size, self.device) if self.plan.get('profile') else None
        # Loader/Trainer setup may consume RNG. Restore immediately before the
        # first resumed forward, after rank-local data prefetch has started.
        self.pending_rng = getattr(self, 'resume_rng', None)
        self.pending_validation = self.validation_due(completed)
        self.log(f'[stable-pretraining] updates {completed} -> {self.stop} of {self.total_updates}; '
                 f'SIGReg={self.cfg["loss"]["sigreg"]["implementation"]}; restart {self.restart_count}')

    def before_update(self, batch: dict) -> None:
        if int(batch['batch_index']) != self.completed:
            raise RuntimeError('SPT loader batch disagrees with the committed update')
        if self.pending_rng is not None:
            ckpt.set_rng_state(self.pending_rng)
            self.pending_rng = None
        if self.mode == 'smoke' and self.restart_count and self.smoke_checks is None:
            self.smoke_checks = self.smoke_check_resume(self.completed)
            saved = json.loads((self.run_root / 'smoke' / f'before-rank{self.rank}.json').read_text())
            self.smoke_checks['next_request_matches'] = (
                saved['next_request'] == self.training.request_digests.get(self.completed))
            if not all(self.smoke_checks.values()):
                raise RuntimeError(f'failed recovery checks: {self.smoke_checks}')
            self.log(f'[smoke] resumed at update {self.completed}; recovery checks passed')
        if self.pending_validation:
            self.validate(self.completed)
            self.pending_validation = False
        self.update_started = time.perf_counter()

    def complete_update(self, batch: dict, output: dict, completed: int) -> None:
        if completed != self.completed + 1 or int(self.scheduler.last_epoch) != completed:
            raise RuntimeError('SPT optimizer/scheduler did not complete exactly one update')
        self.completed = completed
        self.ema.update(self.net.encoder, completed)
        step_wall_ms = (time.perf_counter() - self.update_started) * 1000
        periodic = self.cfg['checkpoint']['retention_policy'] == sampling.PERIODIC_POLICY_VERSION
        if self.mode == 'train' and periodic:
            # Scheduled publication precedes any preemption at this exact boundary.
            self.recovery.save_scheduled(completed, wandb_identity=self.wandb_identity)
        elif self.mode == 'train' and bool(self.cfg['checkpoint']['milestones']):
            self.recovery.save_retained(completed, wandb_identity=self.wandb_identity)
        self.losses.append(float(output['loss'].detach()))
        self.gc_control.maybe_collect(completed)
        if completed % self.log_every == 0 or completed == 1:
            self.log_training(completed, output, step_wall_ms, batch)
        if self.mode == 'smoke' and not self.restart_count and completed == int(self.signal_at):
            self.smoke_request_preemption(completed)
        if self.preemption.requested():
            self.preempt(completed)
            return
        if completed % int(self.cfg['checkpoint']['every_n_updates']) == 0 and self.mode == 'train' and not periodic:
            self.recovery.save_rolling(completed, keep=int(self.cfg['checkpoint']['keep_rolling']),
                                       wandb_identity=self.wandb_identity)
        if self.validation_due(completed):
            self.validate(completed)
        if self.profile_window is not None:
            self.profile_window.after_update(completed, batch, self.losses[-1], step_wall_ms)

    def finish_fit(self) -> None:
        if self.preempted:
            return
        if self.completed != self.stop:
            raise RuntimeError(f'SPT stopped at {self.completed}, expected {self.stop}')
        if self.mode == 'smoke':
            if not self.restart_count or not self.smoke_checks:
                raise RuntimeError('smoke ended without the required TERM/requeue restoration')
            self.smoke_finish(self.completed, self.smoke_checks, self.losses)
            error = None
            if self.rank == 0:
                try:
                    summary = json.loads((self.run_root / 'smoke-summary.json').read_text())
                    if summary['status'] != 'passed':
                        raise RuntimeError('qualification recovery summary failed')
                    for step in (int(self.signal_at), int(self.stop_after)):
                        for rank in range(self.world_size):
                            receipt = json.loads((self.run_root / 'smoke' /
                                f'validation-isolation-{step}-rank{rank}.json').read_text())
                            if (receipt['status'] != 'passed' or not receipt['repeatable']
                                    or receipt['protocol_sha256'] != self.validation_protocol['sha256']):
                                raise RuntimeError('qualification validation receipt failed')
                    summary.update(validation_protocol_sha256=self.validation_protocol['sha256'],
                                   repeated_mixed_validation_passed=True)
                    ckpt.write_json_atomic(self.run_root / 'smoke-summary.json', summary)
                except Exception as exc:
                    error = repr(exc)
            error = ckpt.broadcast_object(error)
            if error:
                raise RuntimeError(error)
            self.recovery.save_last(self.completed, wandb_identity=self.wandb_identity, extra=dict(reason='smoke end'))
        if self.mode == 'train' and self.completed == self.total_updates:
            error = None
            if self.rank == 0:
                try:
                    points = self.checkpoint_policy['checkpoints']
                    total_bytes = 0
                    for point in points:
                        checkpoint = self.run_root / 'checkpoints' / point['filename']
                        total_bytes += checkpoint.stat().st_size
                        result = json.loads((self.run_root / 'validation' /
                            f"step-{point['completed_updates']:08d}.json").read_text())
                        if (result['step'] != point['completed_updates']
                                or result['protocol_sha256'] != self.validation_protocol['sha256']):
                            raise RuntimeError('completion validation identity mismatch')
                    ckpt.write_json_atomic(self.run_root / 'completion-audit.json',
                        dict(status='passed', checkpoints=len(points), validation_results=len(points),
                             checkpoint_bytes=total_bytes, protocol_sha256=self.validation_protocol['sha256']))
                except Exception as exc:
                    error = repr(exc)
            error = ckpt.broadcast_object(error)
            if error:
                raise RuntimeError(f'campaign completion audit failed: {error}')
        if self.rank == 0:
            if self.completed == self.total_updates:
                ckpt.write_json_atomic(self.run_root / 'training-complete.json',
                                       dict(status='complete', completed_updates=self.completed, wandb=self.wandb_identity))
            else:
                ckpt.write_json_atomic(self.run_root / 'bounded-complete.json',
                                       dict(status='complete', mode=self.mode, completed_updates=self.completed,
                                            backend='stable_pretraining',
                                            profile=self.profile_window.report if self.profile_window else None))

    def run(self) -> None:
        self.setup_distributed()
        self.setup_data()
        self.setup_model()
        modeling.compile_encoder(self.net.encoder, self.cfg['compilation'])
        candidate = self.plan.get('resume_checkpoint')
        own_last = self.run_root / 'checkpoints' / 'last.pt'
        if own_last.is_file():
            candidate = str(own_last)
        self.resume_payload = getattr(self, 'resume_payload', None) or ckpt.load_payload(candidate) if candidate else None
        if self.resume_payload is not None and sampling_config_differs(self.resume_payload['config'], self.cfg):
            raise RuntimeError('checkpoint backend/scientific configuration differs; start a fresh run')
        self.start_update = int(self.resume_payload['completed_updates']) if self.resume_payload else 0
        self.stop = self.total_updates if self.stop_after is None else min(self.total_updates, int(self.stop_after))
        self.completed = self.start_update
        self.preempted = False
        self.smoke_checks = None
        self.losses = []
        self.gc_control = None
        if self.start_update >= self.stop:
            # A final checkpoint may precede interrupted final validation/publication.
            try:
                self.start_fit()
                if self.validation_due(self.completed):
                    self.validate(self.completed)
                self.finish_fit()
            finally:
                self.shutdown()
            return
        dataset = TrainingBatches(self.training, self.start_update, self.stop)
        loader = DataLoader(dataset, batch_size=None, num_workers=0, collate_fn=identity_batch)
        module = PretrainingModule(self)
        plugins = [SLURMEnvironment(auto_requeue=False)] if 'SLURM_JOB_ID' in os.environ else None
        self.lightning_trainer = pl.Trainer(
            accelerator='gpu', devices=self.world_size, num_nodes=1,
            strategy=CurrentStreamDDPStrategy(process_group_backend='nccl', find_unused_parameters=False,
                                              timeout=dt.timedelta(minutes=15)),
            precision='bf16-mixed', max_epochs=1, max_steps=self.stop - self.start_update,
            limit_train_batches=self.stop - self.start_update, limit_val_batches=0,
            num_sanity_val_steps=0, use_distributed_sampler=False,
            enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
            logger=False, callbacks=[ModuleRegistryCallback()], plugins=plugins,
            default_root_dir=str(self.run_root), log_every_n_steps=self.log_every)
        try:
            self.lightning_trainer.fit(module, train_dataloaders=loader)
        finally:
            dataset.close()
            if self.gc_control is not None:
                self.gc_control.restore()
            self.shutdown()
        if self.preempted:
            sys.exit(ckpt.REQUEUE_EXIT_CODE)


def identity_batch(batch):
    return batch


class TrainingBatches(IterableDataset):
    """Already sharded GPU batches; the saved update counter owns the data cursor."""

    def __init__(self, stream, start: int, stop: int):
        self.stream, self.start, self.stop = stream, int(start), int(stop)
        self.iterator = None

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        self.close()
        self.iterator = self.stream.iterate(self.start, self.stop)
        return self.iterator

    def close(self):
        if self.iterator is not None:
            self.iterator.close()
            self.iterator = None


class PretrainingModule(spt.Module):
    """Use the pinned SPT training_step, including manual backward and stepping.

    The existing optimizer/checkpoint objects keep .pt files readable by the
    downstream tools. Lightning global_step is attempt-local; start_update
    maps it to the experiment's absolute committed-update counter.
    """

    def __init__(self, runtime):
        super().__init__(hparams=runtime.cfg)
        self.runtime = runtime
        self.net = runtime.net

    def forward(self, batch, stage):
        if stage != 'fit':
            raise ValueError('held-out validation is managed at committed update boundaries')
        return self.runtime.training_objective(batch)

    def configure_optimizers(self):
        return [self.runtime.optimizer], [dict(scheduler=self.runtime.scheduler, interval='step', frequency=1)]

    def on_train_start(self):
        super().on_train_start()
        for name in self._optimizer_index_to_name.values():
            self._optimizer_gradient_clip_val[name] = self.runtime.clip_norm
            self._optimizer_gradient_clip_algorithm[name] = 'norm'
        self.runtime.start_fit()

    def on_train_batch_start(self, batch, batch_idx):
        self.runtime.before_update(batch)

    def on_before_backward(self, loss):
        self.runtime.check_finite(loss, self.runtime.completed, 'training')

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.runtime.complete_update(batch, outputs, self.runtime.start_update + int(self.global_step))

    def on_train_end(self):
        self.runtime.finish_fit()

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # The rank-local rocDecode pipeline already returns device-resident views.
        return batch


SCIENTIFIC_SECTIONS = ('training_backend', 'seed', 'seed_per_rank', 'data', 'loader', 'augmentation', 'model', 'projector', 'loss',
                       'optimizer', 'scheduler', 'ema', 'precision', 'compilation', 'validation')


def sampling_config_differs(saved: dict, current: dict) -> bool:
    return any(saved.get(key) != current.get(key) for key in SCIENTIFIC_SECTIONS)


def main(plan: dict) -> None:
    Trainer(plan).run()


if __name__ == '__main__':  # pragma: no cover - ranks are launched through run.py
    main(json.loads(Path(sys.argv[1]).read_text()))

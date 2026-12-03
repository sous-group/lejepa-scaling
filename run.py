#!/usr/bin/env python
"""Command line: resolve the recipe, plan a run, submit it, launch ranks, audit the repo.

    python run.py train   --name NAME [--output DIR] [--node NODE] [--dry-run|--submit]
    python run.py smoke   --name NAME ...        # bounded updates + real TERM/requeue rehearsal
    python run.py profile --name NAME ...        # 50 warmup + 150 measured updates
    python run.py resume  --checkpoint PATH --name NAME --output NEWDIR [--submit]
    python run.py audit                          # self-containment audit of the repository
    python run.py verify  --plan PLAN.json       # compute-node bootstrap: hash every pinned input

Everything is a dry run unless ``--submit`` is given.  Planning never imports
torch, so it works on the login host.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

import sampling

ROOT = Path(__file__).resolve().parent
RUNTIME_FILES = ('run.py', 'train.py', 'model.py', 'sampling.py', 'data.py', 'decode.py', 'optim.py',
                 'checkpoint.py', 'submit.slurm')
LOCAL_MODULES = {Path(name).stem for name in RUNTIME_FILES if name.endswith('.py')}
THIRD_PARTY = {'einops', 'lance', 'numpy', 'pyarrow', 'torch', 'wandb', 'yaml', 'lightning', 'stable_pretraining'}
PLAN_FORMAT = 'le_vjepa_scaling_plan_v1'
READY_MARKER = '.preemption-ready.json'
MODES = ('train', 'smoke', 'profile', 'resume')
JOB_TYPES = dict(train='pretrain', smoke='smoke', profile='profile', resume='pretrain')


# ---------------------------------------------------------------------------
# Configuration and planning
# ---------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with Path(path).open() as stream:
        return yaml.safe_load(stream)


def resolve_path(value) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path)


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def source_hashes() -> dict:
    return {name: sampling.sha256(ROOT / name) for name in RUNTIME_FILES}


def validate_recipe(cfg: dict, manifest: dict) -> None:
    """Fail early when the configuration and the frozen manifest disagree."""
    if cfg.get('training_backend') != 'stable_pretraining':
        raise ValueError('training_backend must be stable_pretraining')
    if cfg['loss']['sigreg'].get('implementation') != 'levjepa2_per_rank_v1':
        raise ValueError('training requires the LeVJEPA per-rank SIGReg implementation')
    data = cfg['data']
    product = int(data['world_size']) * int(data['batch_per_rank'])
    if product != int(data['global_batch']) or int(data['global_batch']) != sampling.GLOBAL_BATCH:
        raise ValueError('eight ranks x 128 clips must give the 1,024-clip global batch of the frozen plan')
    if int(data['accumulation']) != 1:
        raise ValueError('the recipe uses gradient accumulation 1')
    if int(data['frames']) != manifest['frames'] or int(data['frame_stride']) != 1:
        raise ValueError('model inputs are 16 real frames at stride 1')
    if list(data['weights']) != manifest['weights'] or list(data['sources']) != list(sampling.NAMES):
        raise ValueError('mixture weights/sources differ from the frozen manifest')
    if int(data['bvd_passes']) != sampling.BVD_PASSES or manifest['schedule'] != sampling.schedule(manifest['sources'][0]['slot_count']):
        raise ValueError('BVD passes or frozen schedule differ from the two-pass recipe')
    if cfg['loss'].get('prediction_reduction') != 'locals_only_v1':
        raise ValueError('prediction loss must average only the global/local comparisons')
    if int(cfg['scheduler']['warmup_steps']) != int(manifest['schedule']['warmup_steps']):
        raise ValueError('warmup must equal the frozen schedule warmup')
    if int(cfg['validation']['global_batch']) % int(data['world_size']):
        raise ValueError('validation global batch must divide across ranks')
    val = cfg['validation']
    if (val.get('mode') != 'mixed_heldout_v1' or val.get('global_batches') != 40
            or val['global_batch'] != 1024 or val['clips_per_source'] != 2048
            or not val['use_ema_encoder'] or val.get('direction_seed') != 77777
            or val['seed'] != 0 or val['every_n_updates'] != 5000 or not val['at_end']
            or (data['world_size'], data['batch_per_rank']) != (8, 128)):
        raise ValueError('mixed validation requires 40 fixed batches, eight ranks x 128, EMA and fixed seeds')
    if cfg['loss']['sigreg_weight'] != .06 or cfg['loss']['sigreg']['normalize_by_n']:
        raise ValueError('mixed validation requires training SIGReg with coefficient 0.06 and global N scaling')
    sampling.validate_model_config(cfg['model'])
    if cfg['ema']['decay'] != .99 or cfg['ema']['update_every'] != 1:
        raise ValueError('the hybrid requires encoder EMA 0.99 after every update')
    if int(cfg['seed']) != int(manifest['seed']):
        raise ValueError('seed is pinned by the frozen manifest: mixture permutations and temporal windows use '
                         f"{manifest['seed']}, so the run seed must match")


def default_output(name: str, mode: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    return ROOT / 'outputs' / f'{mode}-{name}-{stamp}'


def build_plan(args, mode: str) -> dict:
    cfg = load_config(args.config)
    manifest_path = resolve_path(cfg['data']['manifest']).resolve()
    manifest, identity = sampling.load_manifest(manifest_path, verify=False)
    validate_recipe(cfg, manifest)
    budget = manifest['schedule']
    checkpoint_policy = sampling.retained_checkpoint_policy(cfg, budget)
    validation_protocol = sampling.mixed_validation_protocol(cfg, manifest)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', args.name):
        raise ValueError('invalid run name')
    output = (Path(args.output).expanduser() if args.output else default_output(args.name, mode)).resolve()
    if any(c in str(output) for c in '\n\r,'):
        raise ValueError('unsafe Slurm output path')
    slurm = dict(cfg['slurm'])
    node = args.node or slurm.get('nodelist')
    if node and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', str(node)):
        raise ValueError('invalid Slurm node name')
    timeout = args.time or cfg.get(mode, {}).get('time') or slurm['time']
    if not re.fullmatch(r'(?:\d+-)?\d{1,2}:\d{2}:\d{2}', timeout):
        raise ValueError('invalid Slurm time')
    bounded, profile, resume_checkpoint = {}, None, None
    if mode == 'smoke':
        smoke = cfg['smoke']
        bounded = dict(stop_after=int(smoke['stop_after']), signal_at=int(smoke['signal_at']),
                       validation_every=int(smoke['validation_every']), log_every=int(smoke['log_every']))
        if not 0 < bounded['signal_at'] < bounded['stop_after']:
            raise ValueError('smoke must send TERM before its bounded stop')
        if int(cfg['loader']['request_digest_batches']) <= bounded['signal_at']:
            cfg['loader']['request_digest_batches'] = bounded['signal_at'] + 1
    if mode == 'profile':
        warmup = int(args.warmup if args.warmup is not None else cfg['profile']['warmup'])
        measure = int(args.measure if args.measure is not None else cfg['profile']['measure'])
        if warmup < 1 or measure < 1:
            raise ValueError('profile needs positive warmup and measured updates')
        profile = dict(warmup=warmup, measure=measure)
        bounded = dict(stop_after=warmup + measure, log_every=int(cfg['logging']['log_every_n_updates']))
    if mode == 'resume':
        checkpoint = Path(args.checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise ValueError(f'resume checkpoint does not exist: {checkpoint}')
        if not args.output:
            raise ValueError('resume requires a NEW --output directory')
        resume_checkpoint = str(checkpoint)
    plan_path = output / 'launch' / 'plan.json'
    command = ['sbatch', '--parsable', f'--chdir={ROOT}', f'--job-name={args.name}',
               f"--partition={slurm['partition']}", f"--nodes={slurm['nodes']}",
               f"--ntasks-per-node={slurm['ntasks_per_node']}", f"--gpus-per-node={slurm['gpus_per_node']}",
               f"--cpus-per-task={slurm['cpus_per_task']}", f"--mem={slurm['mem']}", f'--time={timeout}',
               f"--signal={slurm['signal']}", '--requeue', '--exclusive', f'--output={output}/logs/%x-%j.out',
               f'--error={output}/logs/%x-%j.err']
    if node:
        command.append(f'--nodelist={node}')
    dependency = getattr(args, 'dependency', None)
    if dependency:
        if not re.fullmatch(r'(?:afterany|afterok):[0-9]+(?::[0-9]+)*(?:,(?:afterany|afterok):[0-9]+(?::[0-9]+)*)*', dependency):
            raise ValueError('dependency must contain afterany/afterok and numeric job IDs')
        command.append(f'--dependency={dependency}')
    command += [f'--export=ALL,LE_VJEPA_SCALING_ROOT={ROOT},LE_VJEPA_SCALING_PLAN={plan_path},LE_VJEPA_SCALING_OUTPUT={output}',
                str(ROOT / 'submit.slurm')]
    python = resolve_path(cfg['runtime']['python'])
    plan = dict(
        format=PLAN_FORMAT, mode='train' if mode == 'resume' else mode, name=args.name, output=str(output),
        job_type=JOB_TYPES[mode], config=cfg, config_sha256=config_sha256(cfg),
        manifest=dict(path=str(manifest_path), sha256=identity), budget=budget, checkpoint_policy=checkpoint_policy,
        bounded=bounded, profile=profile, resume_checkpoint=resume_checkpoint,
        validation_protocol=validation_protocol, dependency=dependency,
        resources=dict(node=node, cpus_per_task=int(slurm['cpus_per_task']), gpus=int(slurm['gpus_per_node']),
                       ranks=int(slurm['ntasks_per_node']), time=timeout, python=str(python)),
        assets=dict(manifest_sha256=identity, source_sha256=source_hashes(),
                    bridge_sha256=sampling.sha256(ROOT / 'native/bridge/libjepa_rocdecode_rpp.so'),
                    rocdecode_sha256=sampling.sha256(ROOT / 'native/rocdecode/lib/librocdecode.so.1.5.0'),
                    frozen_sources={s['name']: dict(source_count=s['source_count'], slot_count=s['slot_count'],
                                                     validation_count=s['validation_count'])
                                    for s in manifest['sources']}),
        command=command, command_shell=shlex.join(command), created=datetime.now(timezone.utc).isoformat())
    return plan


def summarize_plan(plan: dict) -> dict:
    """Dry-run view: resolved recipe, assets, budget, and the exact Slurm command."""
    cfg = plan['config']
    recipe = dict(
        data=f"{'/'.join(cfg['data']['sources'])} at {'/'.join(map(str, cfg['data']['weights']))}, "
             f"{cfg['data']['frames']} frames at {cfg['data']['stored_fps']} fps, "
             f"global batch {cfg['data']['global_batch']} = {cfg['data']['world_size']} x {cfg['data']['batch_per_rank']}",
        views=f"one {cfg['augmentation']['global_size']} global crop + {cfg['augmentation']['local_crops']} "
              f"{cfg['augmentation']['local_size']} local crops, {cfg['loader']['crop_geometry']}",
        model=f"ViT-{plan['checkpoint_policy']['model']} patch {cfg['model']['patch_size']}, width {cfg['model']['residual_dim']}, depth {cfg['model']['depth']}, "
              f"{cfg['model']['num_heads']} heads, block-causal CLS, token drop {cfg['model']['token_drop_rate']}, "
              f"projector {cfg['projector']['hidden_dim']}->{cfg['projector']['output_dim']}, drop path {cfg['model']['drop_path_rate']}",
        objective=f"local-only projection MSE (global versus each local) + {cfg['loss']['sigreg_weight']} x SIGReg "
                  f"(knots {cfg['loss']['sigreg']['knots']}, {cfg['loss']['sigreg']['num_proj']} projections)",
        optimizer=f"Muon (2D, rms {cfg['optimizer']['muon_rms_scale']}) + AdamW, lr {cfg['optimizer']['lr']}, "
                  f"wd {cfg['optimizer']['weight_decay']}, clip {cfg['loss']['gradient_clip_norm']}",
        schedule=f"warmup {plan['budget']['warmup_steps']}, {plan['budget']['bvd_passes']} BVD passes at {plan['budget']['main_steps']}, "
                 f"cooldown {plan['budget']['decay_steps']}, total {plan['budget']['total_steps']}",
        ema=f"encoder float32 EMA, decay {cfg['ema']['decay']}, every {cfg['ema']['update_every']} update(s)",
        precision=f"{cfg['precision']['autocast_dtype']} autocast, encoder compile {cfg['compilation']['enabled']}")
    return dict(status='dry-run; no jobs submitted', mode=plan['mode'], name=plan['name'], output=plan['output'],
                recipe=recipe, bounded=plan['bounded'], profile=plan['profile'],
                resume_checkpoint=plan['resume_checkpoint'], budget=plan['budget'], checkpoint_policy=plan['checkpoint_policy'], assets=plan['assets'],
                validation_protocol=plan['validation_protocol'], dependency=plan['dependency'],
                resources=plan['resources'], wandb=dict(cfg['wandb'], name=plan['name'], job_type=plan['job_type']),
                command=plan['command_shell'], config=cfg)


def submit(plan: dict) -> dict:
    output = Path(plan['output'])
    if output.exists():
        raise FileExistsError(f'choose a new output directory: {output}')
    (output / 'logs').mkdir(parents=True)
    (output / 'launch').mkdir()
    plan_path = output / 'launch' / 'plan.json'
    (output / 'launch' / 'config.yaml').write_text(yaml.safe_dump(plan['config'], sort_keys=False))
    plan['status'] = 'prepared'
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    if plan['command'][0] != 'sbatch':
        raise RuntimeError('plan command must be an sbatch invocation')
    job = subprocess.check_output(['sbatch', *plan['command'][1:]], text=True).strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError(f'unrecognized sbatch response: {job!r}')
    plan.update(job_id=job, status='submitted')
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    return dict(status='submitted', job_id=job, output=str(output), plan=str(plan_path), command=plan['command_shell'])


# ---------------------------------------------------------------------------
# Compute-node entry points
# ---------------------------------------------------------------------------

def read_plan(path) -> dict:
    plan = json.loads(Path(path).read_text())
    if plan.get('format') != PLAN_FORMAT:
        raise RuntimeError('unsupported plan format')
    return plan


def rank_environment(plan: dict) -> None:
    """Per-rank caches and thread limits, set before torch is imported."""
    runtime = plan['config']['runtime']
    rank = os.environ.get('SLURM_PROCID', os.environ.get('RANK', '0'))
    tag = os.environ.get('SLURM_JOB_ID', 'local')
    if not re.fullmatch(r'[A-Za-z0-9._-]+', f'{tag}-{rank}'):
        raise ValueError('invalid cache tag')
    cache_root = Path(os.environ.get('TMPDIR', runtime.get('tmpdir', '/tmp'))) / f"le-vjepa-scaling-{os.environ.get('USER', 'user')}-{tag}-{rank}"
    caches = dict(MIOPEN_USER_DB_PATH='user-db', MIOPEN_CUSTOM_CACHE_DIR='kernel-cache',
                  PYTORCH_KERNEL_CACHE_PATH='torch-kernels', TORCHINDUCTOR_CACHE_DIR='torchinductor',
                  TRITON_CACHE_DIR='triton')
    for variable, name in caches.items():
        path = cache_root / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    threads = str(runtime.get('native_threads', 1))
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS'):
        os.environ.setdefault(variable, threads)
    os.environ.setdefault('LANCE_CPU_THREADS', str(runtime.get('lance_cpu_threads', 1)))
    os.environ.setdefault('LANCE_IO_THREADS', str(runtime.get('lance_io_threads', 1)))
    os.environ.setdefault('TOKIO_WORKER_THREADS', str(runtime.get('tokio_worker_threads', 1)))
    os.environ.setdefault('TORCH_NCCL_ASYNC_ERROR_HANDLING', '1')
    os.environ.setdefault('ROCM_PATH', str(runtime.get('rocm_path', '/opt/rocm')))


def rank_entry(plan_path) -> None:
    plan = read_plan(plan_path)
    rank_environment(plan)
    import train  # imports torch only now, with the per-rank environment in place
    train.main(plan)


def gpu_idle_guard(expected_gpus: int, max_used_gib: float) -> dict:
    """Refuse an allocation whose GPUs already hold another job's memory."""
    result = subprocess.run(['rocm-smi', '--showmeminfo', 'vram', '--json'], check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    cards = sorted(key for key in payload if key.startswith('card'))
    if len(cards) != expected_gpus:
        raise RuntimeError(f'GPU guard: expected {expected_gpus} visible GPUs, found {len(cards)}')
    usage = {card: int(payload[card]['VRAM Total Used Memory (B)']) / 2**30 for card in cards}
    occupied = {card: gib for card, gib in usage.items() if gib > max_used_gib}
    if occupied:
        raise RuntimeError(f'GPU guard: refusing occupied allocation; {occupied}')
    return usage


def check_native_pins(plan_assets: dict, native_report: dict) -> None:
    """The bridge and rocDecode the ranks will load must be the ones the plan recorded."""
    for key in ('bridge_sha256', 'rocdecode_sha256'):
        if native_report[key] != plan_assets[key]:
            raise RuntimeError(f'native asset {key} changed after the plan was written; prepare a new plan')


def verify_entry(plan_path, gpu_guard: bool) -> dict:
    """Bootstrap check run once per job attempt before the ranks start."""
    plan = read_plan(plan_path)
    manifest, identity = sampling.load_manifest(plan['manifest']['path'], plan['manifest']['sha256'], verify=True)
    if manifest['schedule'] != plan['budget']:
        raise RuntimeError('frozen schedule changed after planning')
    if source_hashes() != plan['assets']['source_sha256']:
        raise RuntimeError('runtime sources changed after the plan was written; prepare a new plan')
    from decode import verify_native_assets
    native = verify_native_assets()
    check_native_pins(plan['assets'], native)
    report = dict(status='pass', manifest_sha256=identity, native=native,
                  verified_inputs=len(manifest['sha256']), restart_count=int(os.environ.get('SLURM_RESTART_COUNT', '0')))
    if gpu_guard:
        report['gpu_vram_gib'] = gpu_idle_guard(int(plan['resources']['gpus']),
                                                float(plan['config']['slurm']['gpu_idle_guard_gib']))
    output = Path(plan['output'])
    if output.is_dir():
        (output / 'launch' / f"verify-restart{report['restart_count']}.json").write_text(json.dumps(report, indent=2) + '\n')
    return report


def ready_entry(output) -> int:
    """0 when the preemption marker describes this exact job attempt and its checkpoint exists."""
    marker = Path(output) / READY_MARKER
    if not marker.is_file():
        return 1
    data = json.loads(marker.read_text())
    valid = (data.get('status') == 'checkpoint_ready' and data.get('job_id') == os.environ.get('SLURM_JOB_ID')
             and int(data.get('restart_count', -1)) == int(os.environ.get('SLURM_RESTART_COUNT', '0'))
             and Path(data['checkpoint']).is_file())
    if valid:
        print(json.dumps(data))
    return 0 if valid else 1


# ---------------------------------------------------------------------------
# Self-containment audit
# ---------------------------------------------------------------------------

SITE_SPECIFIC_PATH = re.compile(r'/(?:shared|scratch|gpfs|lustre|mnt)/[A-Za-z0-9_./-]+')


def audit() -> dict:
    violations, notes = [], []
    python_files = [ROOT / name for name in RUNTIME_FILES if name.endswith('.py')]
    if len(RUNTIME_FILES) > 9:
        violations.append(f'{len(RUNTIME_FILES)} runtime files exceed the budget of nine')
    stdlib = set(sys.stdlib_module_names)
    for path in python_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name.split('.')[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    violations.append(f'{path.name}: relative import')
                elif node.module:
                    modules = [node.module.split('.')[0]]
            for module in modules:
                if module not in stdlib and module not in THIRD_PARTY and module not in LOCAL_MODULES:
                    violations.append(f'{path.name}: import of {module!r} is neither stdlib, a declared dependency, '
                                      'nor a local runtime module')
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) and \
                    getattr(node.value.value, 'id', None) == 'sys' and node.value.attr == 'path':
                violations.append(f'{path.name}: sys.path manipulation')
            if isinstance(node, ast.Call):
                target = ast.unparse(node.func)
                if target in ('importlib.util.spec_from_file_location', 'runpy.run_path', 'importlib.import_module'):
                    violations.append(f'{path.name}: dynamic module loading via {target}')
                is_subprocess = (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                                 and node.func.value.id == 'subprocess')
                if is_subprocess:
                    first = node.args[0] if node.args else None
                    if isinstance(first, ast.List) and first.elts:
                        first = first.elts[0]
                    program = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else '<dynamic>'
                    if program not in ('scancel', 'sbatch', 'scontrol', 'squeue', 'rocm-smi', 'readelf'):
                        violations.append(f'{path.name}: subprocess call to {program!r}')
                    notes.append(f'{path.name}: subprocess {program}')
    scanned = [ROOT / name for name in RUNTIME_FILES] + [ROOT / 'config.yaml']
    for path in scanned:
        for match in SITE_SPECIFIC_PATH.finditer(path.read_text()):
            violations.append(f'{path.name}: references {match.group(0)}')
    manifest, identity = sampling.load_manifest(resolve_path(load_config(ROOT / 'config.yaml')['data']['manifest']),
                                                verify=False)
    for source in manifest['sources']:
        for key in sampling.LOCAL_INDEX_KEYS:
            if not Path(source[key]).resolve().is_relative_to(ROOT):
                violations.append(f"manifest {source['name']}.{key} lives outside the repository")
        for path in [source['catalog']] + source['shard_paths']:
            if SITE_SPECIFIC_PATH.search(path):
                violations.append(f"manifest {source['name']} contains a site-specific path: {path}")
    for pinned in manifest['sha256']:
        if SITE_SPECIFIC_PATH.search(pinned):
            violations.append(f'manifest pin contains a site-specific path: {pinned}')
    # Prune large writable trees before descending, rather than statting every
    # installed package and prior output on the shared filesystem.
    for directory, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = [name for name in dirs if name not in {'.venv', '__pycache__', 'outputs', '.pytest_cache'}]
        for name in dirs + files:
            path = Path(directory) / name
            if path.is_symlink():
                target = path.resolve()
                if not target.is_relative_to(ROOT):
                    violations.append(f'{path.relative_to(ROOT)}: symlink leaves the repository')
    venv = ROOT / '.venv'
    if venv.is_symlink():
        violations.append('.venv is a symlink')
    notes.append(f".venv: {'directory' if venv.is_dir() else 'absent'}")
    bridge = ROOT / 'native/bridge/libjepa_rocdecode_rpp.so'
    try:
        dynamic = subprocess.check_output(['readelf', '-d', str(bridge)], text=True)
        rpath = [line for line in dynamic.splitlines() if 'RPATH' in line or 'RUNPATH' in line]
        notes.append('bridge ' + '; '.join(line.strip() for line in rpath))
        if any(SITE_SPECIFIC_PATH.search(line) for line in rpath):
            violations.append('native bridge RPATH contains a site-specific path')
    except (OSError, subprocess.CalledProcessError) as error:
        notes.append(f'readelf unavailable: {error}')
    return dict(status='pass' if not violations else 'fail', runtime_files=list(RUNTIME_FILES),
                runtime_file_count=len(RUNTIME_FILES), manifest_sha256=identity, violations=violations, notes=notes)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    for mode in MODES:
        s = sub.add_parser(mode)
        s.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
        s.add_argument('--name', default=f'video-mix-8s-{mode}')
        s.add_argument('--output', type=Path, help='new run directory (default outputs/<mode>-<name>-<stamp>)')
        s.add_argument('--node', help='Slurm node, e.g. node_name; default lets Slurm choose')
        s.add_argument('--time', help='Slurm time limit override')
        s.add_argument('--dependency', help='Slurm afterany/afterok dependencies, e.g. afterany:48710')
        group = s.add_mutually_exclusive_group()
        group.add_argument('--submit', action='store_true')
        group.add_argument('--dry-run', action='store_true', help='default')
        if mode == 'profile':
            s.add_argument('--warmup', type=int)
            s.add_argument('--measure', type=int)
        if mode == 'resume':
            s.add_argument('--checkpoint', type=Path, required=True, help='full-state checkpoint (last.pt, a milestone, or recovery-*.pt)')
    rank = sub.add_parser('rank')
    rank.add_argument('--plan', type=Path, required=True)
    verify = sub.add_parser('verify')
    verify.add_argument('--plan', type=Path, required=True)
    verify.add_argument('--gpu-guard', action='store_true')
    ready = sub.add_parser('ready')
    ready.add_argument('--output', type=Path, required=True)
    sub.add_parser('audit')
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.command == 'rank':
        rank_entry(args.plan)
        return 0
    if args.command == 'verify':
        print(json.dumps(verify_entry(args.plan, args.gpu_guard), indent=2))
        return 0
    if args.command == 'ready':
        return ready_entry(args.output)
    if args.command == 'audit':
        report = audit()
        print(json.dumps(report, indent=2))
        return 0 if report['status'] == 'pass' else 1
    plan = build_plan(args, args.command)
    if args.submit:
        if audit()['status'] != 'pass':
            raise RuntimeError('self-containment audit failed; refusing to submit')
        print(json.dumps(submit(plan), indent=2))
    else:
        print(json.dumps(summarize_plan(plan), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())

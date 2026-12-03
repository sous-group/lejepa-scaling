"""Torch-free mixture planning, exposure schedule, and frozen-manifest access.

One optimizer update consumes exactly one global batch of 1,024 clips drawn
from BVD/PE/K710/SSv2 at 70/15/10/5.  Every quantity here is addressed by
the committed global-update counter, so prefetching never advances the clock
and a resumed run reproduces the next batch without replaying earlier data.

Each source is expanded into ceil(frames / 64) eight-second slots.  A source
queue is a keyed Feistel permutation of its slots; every slot is visited once
before the queue is reshuffled with a fresh key.  Temporal starts inside a
slot depend on the draw identity (source, ordinal), so revisits of the same
slot see different windows.  A 16-frame window may straddle two physical
H.264 blobs, which the loader assembles without padding or re-encoding.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

NAMES = ('bvd', 'pe', 'k710', 'ssv2')
WEIGHTS = (70, 15, 10, 5)
GLOBAL_BATCH = 1024
WARMUP_UPDATES = 9330
BVD_PASSES = 2
SLOT_FRAMES = 64
CLIP_FRAMES = 16
MASK = (1 << 64) - 1
MANIFEST_FORMAT = 'video_mix_8s_v1'
SOURCE_DTYPE = np.dtype([('source', '<u4'), ('shard', '<u2'), ('row', '<u4'),
                         ('frames', '<u4'), ('blobs', '<u2')])
WINDOW_DTYPE = np.dtype(SOURCE_DTYPE.descr + [('start', '<u4')])
# Manifest entries whose paths point at indexes shipped beside the manifest.
LOCAL_INDEX_KEYS = ('sources', 'slots', 'validation')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def mix64(value):
    """SplitMix64 finalizer; the single hash behind every sampling decision."""
    value = (int(value) + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


# --------------------------------------------------------------------------
# Quotas and exposure clock
# --------------------------------------------------------------------------

def cumulative_draws(completed_batches):
    """Largest-remainder cumulative quotas; exact 70/15/10/5 every five batches."""
    if int(completed_batches) != completed_batches or completed_batches < 0:
        raise ValueError('global batch number must be a nonnegative integer')
    total = int(completed_batches) * GLOBAL_BATCH
    counts = [total * weight // 100 for weight in WEIGHTS]
    order = sorted(range(4), key=lambda s: (-(total * WEIGHTS[s] % 100), s))
    for source in order[:total - sum(counts)]:
        counts[source] += 1
    return tuple(counts)


def batch_quotas(batch):
    return tuple(b - a for a, b in zip(cumulative_draws(batch), cumulative_draws(batch + 1)))


def updates_for_bvd_draws(draws):
    """Smallest update count whose cumulative BVD draws reach ``draws``."""
    if draws <= 0:
        return 0
    per_hundred = GLOBAL_BATCH * WEIGHTS[0]
    low, high = 0, (int(draws) * 100 + per_hundred - 1) // per_hundred + 1
    while low < high:
        middle = (low + high) // 2
        if cumulative_draws(middle)[0] >= draws:
            high = middle
        else:
            low = middle + 1
    return low


def schedule(bvd_slots):
    """Two BVD passes (warmup included) plus ceil(main / 10) linear cooldown."""
    milestones = []
    for epoch in ('0.25', '0.5', '1', '1.5', '2'):
        target = Fraction(epoch) * int(bvd_slots)
        target_draws = (target.numerator + target.denominator - 1) // target.denominator
        step = updates_for_bvd_draws(target_draws)
        milestones.append(dict(epoch=float(epoch), label='bvd-' + epoch, step=step,
                               bvd_draws=cumulative_draws(step)[0], probe=epoch != '0.25'))
    main = milestones[-1]['step']
    cooldown = (main + 9) // 10
    return dict(bvd_slots=int(bvd_slots), bvd_passes=BVD_PASSES, steps_per_epoch=updates_for_bvd_draws(bvd_slots),
                main_steps=main, warmup_steps=WARMUP_UPDATES, decay_steps=cooldown,
                total_steps=main + cooldown, milestones=milestones,
                warmup_in_main_phase=True,
                boundary_policy='first complete batch reaching BVD slot target')


def stage_at(step, budget):
    if step >= budget['total_steps']:
        return 'complete'
    if step >= budget['main_steps']:
        return 'cooldown'
    return 'warmup' if step < budget['warmup_steps'] else 'stable'


def milestone_table(budget):
    """Historical milestones recorded in the frozen data plan (not the retention policy)."""
    table = {int(row['step']): row['label'] for row in budget['milestones']}
    table[int(budget['total_steps'])] = 'cooled-final'
    return table


# Checkpoint saves never change the frozen data/LR clock.
CHECKPOINT_POLICY_VERSION = 'old_enc_quarter_epochs_isoflop_v1'
PERIODIC_POLICY_VERSION = 'periodic_full_state_v1'
COMPUTE_VERSION = 'c1_executed_matrix_flops_v1'
C_MATRIX_FLOPS = 57_466_592_468_188_266_496
MODEL_PRESETS = {
    'S': dict(residual_dim=384, depth=12, num_heads=6, mlp_ratio=4.0, expected_encoder_parameters=21_590_016),
    'B': dict(residual_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, expected_encoder_parameters=85_647_360),
    'L': dict(residual_dim=1024, depth=24, num_heads=16, mlp_ratio=4.0, expected_encoder_parameters=303_099_904),
    'H': dict(residual_dim=1280, depth=32, num_heads=16, mlp_ratio=4.0, expected_encoder_parameters=630_666_240),
    'G': dict(residual_dim=1408, depth=40, num_heads=16, mlp_ratio=48/11, expected_encoder_parameters=1_011_094_016),
}
REGULAR_CHECKPOINTS = ((.25,34019),(.5,68037),(.75,102056),(1.,136074),
                       (1.25,170092),(1.5,204111),(1.75,238129),(2.,272147))
ISOFLOP_TARGETS = {
    'S': ('1/8','1/4'),
    'B': ('1/2','3/4','1'), 'L': ('1/2','3/4','1','2','3'),
    'H': ('1/2','3/4','1','2','3','4','6'), 'G': ('1/2','3/4','1','2','3','4','6'),
}


def validate_model_config(model):
    key = str(model.get('scale', '')).removeprefix('ViT-').upper()
    if key not in MODEL_PRESETS:
        raise ValueError('checkpoint model.scale must be ViT-S/B/L/H/G')
    required = dict(MODEL_PRESETS[key], implementation='c1_vit_v1', img_size=224, patch_size=16,
                    num_frames=16, tubelet_size=1, use_rope=True, attn_mode='block_causal',
                    token_drop_rate=.95)
    for name, expected in required.items():
        if model.get(name) != expected:
            raise ValueError(f'C1 encoder requires model.{name}={expected!r}; got {model.get(name)!r}')
    if model.get('drop_path_rate') not in (0., .20):
        raise ValueError('C1 encoder requires drop_path_rate 0.0 or 0.20 for the controlled speed comparison')
    if {'attention_window','keep_global','keep_local','reference_commit'} & model.keys():
        raise ValueError('C1 encoder configuration contains obsolete reference-encoder fields')
    return key


def matrix_compute(config):
    """Global forward/backward matrix work, including executed fixed-K DropPath.

    No optimizer/EMA, decode, elementwise or communication work; multiply-add=2.
    Full patch projection precedes sparse token selection. Masked attention has
    no assumed causal-kernel discount. All components are integer FLOP counts.
    """
    model, data, aug = config['model'], config['data'], config['augmentation']
    d, depth = int(model['residual_dim']), int(model['depth'])
    hidden = int(d * float(model['mlp_ratio']))
    patch, tubelet = int(model['patch_size']), int(model['tubelet_size'])
    frames, locals_ = int(data['frames']), int(aug['local_crops'])
    batch, world = int(data['batch_per_rank']), int(data['world_size'])
    full = [(frames//tubelet)*(int(side)//patch)**2 for side in (aug['global_size'], aug['local_size'])]
    tokens = [max(1,round(n*(1-float(model['token_drop_rate']))))+1 for n in full]
    rate = float(model['drop_path_rate'])
    if not 0 <= rate < 1 or depth < 1 or min(batch,world,locals_) < 1:
        raise ValueError('invalid encoder compute geometry')
    probabilities = np.linspace(0, rate, depth, dtype=np.float32).tolist()
    subsets = [[max(int(batch*(1-p)),1),max(int(batch*locals_*(1-p)),1)] for p in probabilities]
    def block(n):
        return 8*n*d*d + 4*n*d*hidden + 4*n*n*d
    patch_train = 2 * world * batch * 2 * (full[0]+locals_*full[1]) * (3*tubelet*patch*patch) * d
    blocks_train = 3 * world * sum(g*block(tokens[0])+l*block(tokens[1]) for g,l in subsets)
    ph, out = int(config['projector']['hidden_dim']), int(config['projector']['output_dim'])
    views = 1 + locals_
    projector_train = 3 * world * batch * 2 * views * (d*ph+ph*out)
    projections, knots = (int(config['loss']['sigreg'][k]) for k in ('num_proj','knots'))
    sigreg_train = 4 * world * batch * views * out * projections + 4 * views * projections * knots * world
    parts = dict(patch_train=patch_train, blocks_train=blocks_train, projector_train=projector_train, sigreg_train=sigreg_train)
    return dict(version=COMPUTE_VERSION, flops_per_update=sum(parts.values()), components=parts,
                global_tokens=tokens[0], local_tokens=tokens[1], mlp_width=hidden,
                drop_path_subsets=subsets, world_size=world, global_batch=batch*world)


def nearest_isoflop_step(target_flops, flops_per_update):
    """Nearest integer save step under the prospective 10%-cooldown convention."""
    if target_flops <= 0 or flops_per_update <= 0:
        raise ValueError('compute targets must be positive')
    def work(k):
        return (k+(k+9)//10)*flops_per_update
    low, high = 1, max(1, -(-int(target_flops)//int(flops_per_update)))
    while low < high:
        middle = (low+high)//2
        if work(middle) < target_flops:
            low = middle+1
        else:
            high = middle
    return min({max(1,low-1),low},key=lambda k:(abs(work(k)-target_flops),k))


def retained_checkpoint_policy(config, budget):
    """Passive saves; the frozen exposure and LR schedules are never modified."""
    model = validate_model_config(config['model'])
    def check(path, expected):
        value = config
        for key in path.split('.'):
            value = value.get(key) if isinstance(value,dict) else None
        if value != expected:
            raise ValueError(f'{CHECKPOINT_POLICY_VERSION} requires {path}={expected!r}; got {value!r}')
    for path,expected in {
        'data.frames':16,'data.frame_stride':1,'data.global_batch':1024,'data.accumulation':1,
        'data.weights':[70,15,10,5],'data.bvd_passes':2,
        'augmentation.local_crops':6,'augmentation.global_size':224,'augmentation.local_size':96,
        'projector.hidden_dim':2048,'projector.output_dim':256,'loss.sigreg.knots':17,
        'loss.sigreg.num_proj':1024,'scheduler.warmup_steps':9330,
    }.items():
        check(path,expected)
    if config['data']['world_size']*config['data']['batch_per_rank'] != 1024:
        raise ValueError('checkpoint compute geometry requires physical global batch 1024')
    for key,expected in dict(bvd_slots=97537379,warmup_steps=9330,main_steps=272147,decay_steps=27215,total_steps=299362,bvd_passes=2).items():
        if budget.get(key) != expected:
            raise ValueError(f'checkpoint policy requires budget.{key}={expected}')
    cost = matrix_compute(config)
    flops = cost['flops_per_update']
    policy = config['checkpoint']['retention_policy']
    if policy == PERIODIC_POLICY_VERSION:
        if config['checkpoint']['every_n_updates'] != 5000 or config['checkpoint']['milestones']:
            raise ValueError('periodic checkpoint policy requires 5000 updates and milestones=false')
        steps = list(range(5000, budget['total_steps'], 5000)) + [budget['total_steps']]
        return dict(version=policy, model=model,
                    step_units='completed_global_optimizer_updates_including_warmup',
                    compute=dict(matrix_flops_per_global_update=flops, estimator=cost),
                    checkpoints=[dict(completed_updates=s,
                        filename='cooled-final.pt' if s == budget['total_steps'] else f'recovery-{s:08d}.pt',
                        labels=['cooled-final' if s == budget['total_steps'] else f'periodic-{s}'],
                        final_cooled=s == budget['total_steps'], regular_bvd_epochs=[], isoflop_targets=[],
                        stage=stage_at(s, budget), actual_matrix_flops=s * flops) for s in steps])
    if policy != CHECKPOINT_POLICY_VERSION:
        raise ValueError(f'unsupported checkpoint retention policy: {policy!r}')
    points, unreachable = {}, []
    def point(step,filename):
        return points.setdefault(step,dict(completed_updates=step,filename=filename,labels=[],regular_bvd_epochs=[],
                                           isoflop_targets=[],final_cooled=False,
                                           stage=stage_at(step,budget),actual_matrix_flops=step*flops))
    for epoch,step in REGULAR_CHECKPOINTS:
        label=f'bvd-{epoch:g}'
        entry=point(step,label+'.pt'); entry['labels'].append(label); entry['regular_bvd_epochs'].append(epoch)
    for fraction in ISOFLOP_TARGETS[model]:
        multiplier=Fraction(fraction)
        label=('C' if multiplier==1 else 'C/'+str(multiplier.denominator) if multiplier.numerator==1
               else str(multiplier.numerator)+'C/'+str(multiplier.denominator) if multiplier.denominator!=1
               else str(multiplier.numerator)+'C')
        target=int(C_MATRIX_FLOPS*multiplier)
        step=nearest_isoflop_step(target,flops)
        cooldown=(step+9)//10
        meta=dict(target_finished_budget=label,target_matrix_flops=target,future_cooldown_updates=cooldown,
                  future_finished_updates=step+cooldown,future_finished_matrix_flops=(step+cooldown)*flops)
        if step>budget['total_steps']:
            unreachable.append(dict(meta,required_update=step)); continue
        label='isoflop-'+label
        entry=point(step,label.replace('/','-over-')+'.pt'); entry['labels'].append(label); entry['isoflop_targets'].append(meta)
    final=point(budget['total_steps'],'cooled-final.pt'); final['labels'].append('cooled-final'); final['final_cooled']=True
    return dict(version=CHECKPOINT_POLICY_VERSION,model=model,step_units='completed_global_optimizer_updates_including_warmup',
                compute=dict(reference_model='LeVJEPA scaling ViT-B',reference_finished_updates=299362,C_matrix_flops=C_MATRIX_FLOPS,
                             matrix_flops_per_global_update=flops,estimator=cost,
                             convention='forward/backward encoder/projector/SIGReg matrix operations; executed DropPath; multiply-add=2',
                             isoflop_labels='prospective finished budget including ceil(save_step/10) cooldown; actual compute recorded separately',
                             future_cooldowns_are_metadata_only=True),
                checkpoints=[points[s] for s in sorted(points)],unreachable_targets=unreachable)


# --------------------------------------------------------------------------
# Slots, temporal starts, physical blob layout
# --------------------------------------------------------------------------

def slot_count(frames):
    return (int(frames) + SLOT_FRAMES - 1) // SLOT_FRAMES if frames >= CLIP_FRAMES else 0


def temporal_start(frames, slot, draw_seed):
    """Start belongs to this 64-frame slot; a short final slot shifts back.

    Starts near a physical boundary may need both blobs.  No frame is padded.
    """
    if not 0 <= slot < slot_count(frames):
        raise ValueError('ineligible source or slot')
    low = min(int(slot) * SLOT_FRAMES, int(frames) - CLIP_FRAMES)
    high = min(int(slot) * SLOT_FRAMES + SLOT_FRAMES - 1, int(frames) - CLIP_FRAMES)
    return low + mix64(draw_seed) % (high - low + 1)


def physical_segments(frames, blobs, start, count=CLIP_FRAMES):
    """Split [start, start + count) into (blob, offset_in_blob, frames) pieces.

    Stores hold 64-frame blobs with a final blob of up to 96 frames (short
    remainders are merged into the previous blob), or a single blob.
    """
    if start < 0 or count < 1 or start + count > frames:
        raise ValueError('window exceeds source without padding')
    if blobs < 1 or (blobs > 1 and not 0 < frames - SLOT_FRAMES * (blobs - 1) <= 96):
        raise ValueError('invalid physical blob layout')
    output = []
    while count:
        blob = min(start // SLOT_FRAMES, blobs - 1)
        begin = blob * SLOT_FRAMES if blobs > 1 else 0
        end = frames if blob == blobs - 1 else begin + SLOT_FRAMES
        take = min(count, end - start)
        output.append((blob, start - begin, take))
        start += take
        count -= take
    return output


def permute_queue(positions, size, key):
    """Six-round balanced Feistel permutation, cycle-walked onto [0, size).

    This gives random access to a shuffled queue without storing 60M entries.
    Cycle walking preserves bijectivity, including non-power-of-two lengths.
    """
    values = np.asarray(positions, dtype=np.uint64).copy()
    if size < 1 or np.any(values >= size):
        raise ValueError('queue position outside source')
    if size == 1:
        return values.astype(np.int64)
    bits = max(1, (int(size - 1).bit_length() + 1) // 2)
    mask = np.uint64((1 << bits) - 1)
    keys = [np.uint64(mix64(key + r)) for r in range(6)]
    pending = np.arange(len(values))
    while len(pending):
        value = values[pending]
        left, right = value >> np.uint64(bits), value & mask
        with np.errstate(over='ignore'):
            for round_key in keys:
                f = right + round_key
                f = (f ^ (f >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
                f = (f ^ (f >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
                f ^= f >> np.uint64(31)
                left, right = right, left ^ (f & mask)
        values[pending] = (left << np.uint64(bits)) | right
        pending = pending[values[pending] >= size]
    return values.astype(np.int64)


def draw_seed(seed, source_index, ordinal):
    """Temporal-start seed of one draw; changes every time a slot is revisited."""
    return mix64(int(seed) ^ (int(source_index) << 48) ^ int(ordinal))


def training_window(records, cumulative, slot, ordinal, *, seed, source_index):
    """Map a global slot of one source to (record, start) using the draw identity."""
    position = int(np.searchsorted(cumulative, slot, side='right') - 1)
    record = records[position]
    local_slot = int(slot - cumulative[position])
    start = temporal_start(int(record['frames']), local_slot, draw_seed(seed, source_index, ordinal))
    return record, start


def window_requests(record, start):
    """Lance rows and in-blob ranges that assemble one 16-frame window."""
    segments = physical_segments(int(record['frames']), int(record['blobs']), start)
    return int(record['shard']), int(record['source']), [
        (int(record['row']) + blob, offset, count) for blob, offset, count in segments]


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------

class MixPlan:
    """Counter-addressed draws: batch -> (source, ordinal) rows, split by rank."""

    def __init__(self, sizes, seed=0):
        self.sizes = tuple(map(int, sizes))
        if len(self.sizes) != 4 or min(self.sizes) < 1:
            raise ValueError('four nonempty sources required')
        self.seed = int(seed)

    def draws(self, batch, rank=None, world_size=8):
        if GLOBAL_BATCH % world_size or (rank is not None and not 0 <= rank < world_size):
            raise ValueError('invalid rank/world size')
        begin, end = cumulative_draws(batch), cumulative_draws(batch + 1)
        rows = np.concatenate([np.column_stack((np.full(end[s] - begin[s], s, dtype=np.int64),
                                                np.arange(begin[s], end[s], dtype=np.int64)))
                               for s in range(4)])
        order = np.random.default_rng(mix64(self.seed ^ int(batch) ^ 0x4241544348)).permutation(GLOBAL_BATCH)
        rows = rows[order]
        if rank is not None:
            rows = rows.reshape(world_size, GLOBAL_BATCH // world_size, 2)[rank]
        return rows

    def slots(self, source, ordinals):
        """Queue positions -> slot ids; a fresh permutation key for every pass."""
        size = self.sizes[source]
        ordinals = np.asarray(ordinals, dtype=np.int64)
        cycles, positions = np.divmod(ordinals, size)
        result = np.empty(len(positions), dtype=np.int64)
        for cycle in np.unique(cycles):
            selected = cycles == cycle
            key = mix64(self.seed ^ (source << 48) ^ mix64(int(cycle)))
            result[selected] = permute_queue(positions[selected], size, key)
        return result

    def state(self, completed_batches):
        counts = cumulative_draws(completed_batches)
        return dict(global_batch=int(completed_batches), seed=self.seed,
                    sources={name: dict(draws=draws, completed_passes=draws // size,
                                        queue_position=draws % size, passes=draws / size)
                             for name, draws, size in zip(NAMES, counts, self.sizes)})


# --------------------------------------------------------------------------
# Frozen manifest
# --------------------------------------------------------------------------

def resolve_manifest_path(value, root):
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def load_manifest(path, expected_sha256=None, verify=True):
    """Read the frozen manifest; resolve shipped index paths relative to it.

    ``verify`` re-hashes every pinned input (shipped indexes and the external
    raw-data catalogs/splits they were derived from).  The compute-node
    bootstrap does this once per job; planning passes ``verify=False``.
    """
    path = Path(path).resolve()
    identity = sha256(path)
    if expected_sha256 and identity != expected_sha256:
        raise RuntimeError('frozen video_mix_8s manifest changed')
    manifest = json.loads(path.read_text())
    if manifest['format'] != MANIFEST_FORMAT or manifest['weights'] != list(WEIGHTS):
        raise ValueError('unsupported mixture manifest')
    root = path.parent
    for source in manifest['sources']:
        for key in LOCAL_INDEX_KEYS:
            source[key] = str(resolve_manifest_path(source[key], root))
    manifest['sha256'] = {str(resolve_manifest_path(name, root)): digest
                          for name, digest in manifest['sha256'].items()}
    if tuple(s['name'] for s in manifest['sources']) != NAMES:
        raise ValueError('source order must be BVD/PE/K710/SSv2')
    if manifest['frames'] != CLIP_FRAMES or manifest['slot_frames'] != SLOT_FRAMES:
        raise ValueError('frozen manifest frame contract changed')
    if verify:
        for filename, digest in manifest['sha256'].items():
            if sha256(filename) != digest:
                raise RuntimeError('frozen input/index changed: ' + filename)
    return manifest, identity


def manifest_plan(manifest):
    return MixPlan([s['slot_count'] for s in manifest['sources']], manifest['seed'])


__all__ = ['NAMES', 'WEIGHTS', 'GLOBAL_BATCH', 'WARMUP_UPDATES', 'SOURCE_DTYPE', 'WINDOW_DTYPE',
           'MixPlan', 'batch_quotas', 'cumulative_draws', 'draw_seed', 'load_manifest',
           'manifest_plan', 'milestone_table', 'retained_checkpoint_policy', 'mix64', 'permute_queue', 'physical_segments',
           'schedule', 'sha256', 'slot_count', 'stage_at', 'temporal_start', 'training_window',
           'updates_for_bvd_draws', 'window_requests']


class HeldoutPlan:
    """Training quotas/sharding with fixed cyclic permutations of held-out rows.

    Each source has 2,048 rows. A cyclic fixed permutation avoids duplicates
    within a global batch even at queue boundaries. Forty batches visit every
    row: 14 BVD passes, 3 PE passes, 2 K710 passes and 1 SSv2 pass. Every visit
    has its own batch/rank augmentation seed, fixed across checkpoints.
    """
    def __init__(self, sizes=(2048, 2048, 2048, 2048), seed=0):
        self.sizes = tuple(map(int, sizes))
        self.seed = int(seed)
        if self.sizes != (2048,) * 4:
            raise ValueError('this protocol requires the frozen 2048 clips/source')
        self.mix = MixPlan(self.sizes, self.seed)
        self.queues = tuple(np.random.default_rng(mix64(
            self.seed ^ (s << 48) ^ 0x484F4C444F5554)).permutation(n)
            for s, n in enumerate(self.sizes))

    def draws(self, batch, rank=None, world_size=8):
        rows = self.mix.draws(batch, rank=rank, world_size=world_size).copy()
        for source, size in enumerate(self.sizes):
            mask = rows[:, 0] == source
            rows[mask, 1] = self.queues[source][rows[mask, 1] % size]
        return rows

    def description(self, batches):
        counts = cumulative_draws(batches)
        return dict(seed=self.seed, batches=int(batches), global_batch=1024, per_rank_batch=128,
                    world_size=8, weights=list(WEIGHTS), holdout_sizes=list(self.sizes),
                    source_draws=dict(zip(NAMES, counts)),
                    source_passes={s: n / size for s, n, size in zip(NAMES, counts, self.sizes)},
                    duplicate_rows_within_batch=False,
                    notes='Repeated visits are augmented/masked separately; they are not additional unique held-out videos.')


def mixed_validation_protocol(cfg, manifest):
    """Identity shared by every model and checkpoint, independent of run paths."""
    val = cfg['validation']
    plan = HeldoutPlan([s['validation_count'] for s in manifest['sources']], val['seed'])
    rows = np.concatenate([plan.draws(b) for b in range(val['global_batches'])])
    protocol = dict(version='c1_mixed_heldout_v1', sampling=plan.description(val['global_batches']),
                    draws_sha256=hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest(),
                    holdouts={s['name']: sha256(s['validation']) for s in manifest['sources']},
                    frames=16, fps=8, augmentation=cfg['augmentation'],
                    precision=cfg['precision'], token_drop_rate=.95, drop_path_rate=0.,
                    encoder='ema', projector='online; per-rank batch statistics; buffers restored',
                    augmentation_seed='seed + batch*10007 + rank*101',
                    geometry_seed='geometry_seed(seed, batch, rank)',
                    direction_seed=val['direction_seed'],
                    direction_policy='direction_seed + seed + batch*10007 + rank*101; independent per rank',
                    sigreg=cfg['loss']['sigreg'], sigreg_weight=cfg['loss']['sigreg_weight'],
                    aggregation='mean of 40 mixed batch objectives; pool rank ECFs before nonlinear penalty')
    protocol['sha256'] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return protocol

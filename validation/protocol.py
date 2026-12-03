"""Pure held-out batch plan for an independent, training-recipe evaluator."""
from __future__ import annotations

import collections
import io
import pickle
from pathlib import Path
import zipfile

import numpy as np
import sampling

PROTOCOL = 'mixed_holdout_online_ema_v1'


class _TensorPlaceholder:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _MetadataReader(pickle.Unpickler):
    """Read configuration/step/key names without importing Torch or tensor data."""
    def persistent_load(self, pid):
        return _TensorPlaceholder()

    def find_class(self, module, name):
        if module == 'collections' and name == 'OrderedDict':
            return collections.OrderedDict
        if module == 'builtins' and name in ('set', 'frozenset', 'slice', 'complex'):
            return getattr(__import__(module), name)
        return _TensorPlaceholder


def checkpoint_metadata(path):
    with zipfile.ZipFile(Path(path)) as archive:
        member = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
        return _MetadataReader(io.BytesIO(archive.read(member))).load()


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
        self.mix = sampling.MixPlan(self.sizes, self.seed)
        self.queues = tuple(np.random.default_rng(sampling.mix64(
            self.seed ^ (s << 48) ^ 0x484F4C444F5554)).permutation(n)
            for s, n in enumerate(self.sizes))

    def draws(self, batch, rank=None, world_size=8):
        rows = self.mix.draws(batch, rank=rank, world_size=world_size).copy()
        for source, size in enumerate(self.sizes):
            mask = rows[:, 0] == source
            rows[mask, 1] = self.queues[source][rows[mask, 1] % size]
        return rows

    def description(self, batches):
        counts = sampling.cumulative_draws(batches)
        return dict(seed=self.seed, batches=int(batches), global_batch=1024, per_rank_batch=128,
                    world_size=8, weights=list(sampling.WEIGHTS), holdout_sizes=list(self.sizes),
                    source_draws=dict(zip(sampling.NAMES, counts)),
                    source_passes={s: n / size for s, n, size in zip(sampling.NAMES, counts, self.sizes)},
                    duplicate_rows_within_batch=False,
                    notes='Repeated visits are augmented/masked separately; they are not additional unique held-out videos.')

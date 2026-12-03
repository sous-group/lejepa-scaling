"""Checks of source weighting, holdout coverage and frozen paired sampling."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation'))
from protocol import HeldoutPlan


def test_full_source_coverage_without_within_batch_duplicates():
    plan = HeldoutPlan(seed=0)
    counts = np.zeros(4, dtype=int)
    seen = [set() for _ in range(4)]
    for batch in range(40):
        rows = plan.draws(batch)
        assert rows.shape == (1024, 2)
        for source in range(4):
            ids = rows[rows[:, 0] == source, 1]
            assert len(np.unique(ids)) == len(ids)
            assert np.all((ids >= 0) & (ids < 2048))
            counts[source] += len(ids)
            seen[source].update(ids.tolist())
        sharded = np.concatenate([plan.draws(batch, rank=rank) for rank in range(8)])
        np.testing.assert_array_equal(sharded, rows)
    np.testing.assert_array_equal(counts, [28672, 6144, 4096, 2048])
    assert all(len(ids) == 2048 for ids in seen)


def test_plan_is_identical_across_checkpoints_and_changes_with_seed():
    a, b, c = HeldoutPlan(seed=0), HeldoutPlan(seed=0), HeldoutPlan(seed=1)
    for batch in (0, 7, 18, 39):
        np.testing.assert_array_equal(a.draws(batch), b.draws(batch))
        assert not np.array_equal(a.draws(batch), c.draws(batch))

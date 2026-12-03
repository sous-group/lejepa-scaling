"""Torch-free sampling: ported invariants plus equivalence with the previous implementation."""
import json

import numpy as np
import pytest

import sampling
from sampling import (MixPlan, batch_quotas, cumulative_draws, load_manifest, permute_queue, physical_segments,
                      schedule, sha256, slot_count, stage_at, temporal_start, updates_for_bvd_draws)


@pytest.mark.parametrize('frames', [1, 15, 16, 17, 63, 64, 65, 79, 80, 95, 96, 97, 127, 128, 129, 160, 193, 10000])
def test_slots_and_natural_unpadded_boundaries(frames):
    assert slot_count(frames) == ((frames + 63) // 64 if frames >= 16 else 0)
    blobs = 1 + max(0, (frames - 96 + 63) // 64)
    for slot in range(slot_count(frames)):
        for visit in range(50):
            start = temporal_start(frames, slot, visit)
            assert 0 <= start <= frames - 16
            assert start >= min(64 * slot, frames - 16)
            parts = physical_segments(frames, blobs, start)
            assert sum(count for _, _, count in parts) == 16
            decoded = [blob * 64 + pos for blob, begin, count in parts for pos in range(begin, begin + count)]
            assert decoded == list(range(start, start + 16))


def test_final_window_can_assemble_two_physical_blobs():
    assert physical_segments(70, 2, 54) == [(0, 54, 10), (1, 0, 6)]
    assert physical_segments(170, 3, 60) == [(0, 60, 4), (1, 0, 12)]
    with pytest.raises(ValueError):
        physical_segments(70, 2, 55)


def test_exact_quota_period_and_no_rounding_drift():
    assert np.sum([batch_quotas(b) for b in range(5)], axis=0).tolist() == [3584, 768, 512, 256]
    for batch in list(range(50)) + [99999, 1000000]:
        quotas = batch_quotas(batch)
        assert sum(quotas) == 1024 and min(quotas) >= 51
        assert max(abs(q - w * 10.24) for q, w in zip(quotas, (70, 15, 10, 5))) < 1
    assert cumulative_draws(500000) == (358400000, 76800000, 51200000, 25600000)


@pytest.mark.parametrize('size', [1, 2, 3, 5, 16, 17, 63, 64, 65, 257, 1023, 1024, 1025, 10007])
def test_queue_is_a_bijection_for_every_cycle(size):
    original = np.arange(size)
    for key in (0, 1, 18446744073709551615):
        shuffled = permute_queue(original, size, key)
        assert np.array_equal(np.sort(shuffled), original)
        assert np.array_equal(shuffled[::3], permute_queue(original[::3], size, key))


def test_source_cycles_revisit_all_slots_once_and_change_starts():
    plan = MixPlan((997, 347, 269, 257))
    for source, count in enumerate(plan.sizes):
        first = plan.slots(source, np.arange(count))
        second = plan.slots(source, np.arange(count, 2 * count))
        assert np.array_equal(np.sort(first), np.arange(count))
        assert np.array_equal(np.sort(second), np.arange(count))
        assert not np.array_equal(first, second)
    assert len({temporal_start(128, 0, visit) for visit in range(100)}) > 30


def test_rank_disjoint_draws_and_prefetch_independent_recovery():
    plan = MixPlan((100003, 10007, 5003, 997))
    for batch in (0, 4, 149, 9330, 98765):
        ranks = [plan.draws(batch, rank) for rank in range(8)]
        assert all(len(r) == 128 for r in ranks)
        combined = np.concatenate(ranks)
        assert len(set(map(tuple, combined))) == 1024
        assert np.array_equal(combined, plan.draws(batch))
    saved = plan.state(150)
    next_batch = plan.draws(150)
    for batch in range(150, 250):
        plan.draws(batch)  # prefetched, never committed
    assert plan.state(150) == saved
    restored = MixPlan(plan.sizes, saved['seed'])
    assert np.array_equal(restored.draws(saved['global_batch']), next_batch)
    assert restored.state(150) == saved


def test_schedule_retains_pre_decay_boundary_and_finishes_cooldown():
    budget = schedule(60000123)
    assert 83000 < budget['steps_per_epoch'] < 98000
    assert budget['main_steps'] == updates_for_bvd_draws(2 * 60000123)
    assert budget['decay_steps'] == (budget['main_steps'] + 9) // 10
    assert len(budget['milestones']) == 5 and budget['bvd_passes'] == 2
    for row in budget['milestones']:
        assert cumulative_draws(row['step'])[0] >= row['epoch'] * 60000123
        assert cumulative_draws(row['step'] - 1)[0] < row['epoch'] * 60000123
    assert stage_at(9329, budget) == 'warmup'
    assert stage_at(9330, budget) == 'stable'
    assert stage_at(budget['main_steps'], budget) == 'cooldown'
    assert stage_at(budget['total_steps'], budget) == 'complete'
    table = sampling.milestone_table(budget)
    assert table[budget['main_steps']] == 'bvd-2' and table[budget['total_steps']] == 'cooled-final'


def test_manifest_relative_pins_and_identity_are_enforced(tmp_path):
    (tmp_path / 'x').mkdir()
    index = tmp_path / 'x' / 'index.npy'
    np.save(index, np.arange(8))
    sources = [dict(name=n, slot_count=10, source_count=5, validation_count=2, sources='x/index.npy',
                    slots='x/index.npy', validation='x/index.npy') for n in sampling.NAMES]
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(dict(format='video_mix_8s_v1', weights=[70, 15, 10, 5], frames=16, slot_frames=64,
                                    sources=sources, sha256={'x/index.npy': sha256(index)})))
    identity = sha256(path)
    manifest, observed = load_manifest(path, identity)
    assert observed == identity
    assert manifest['sources'][0]['slots'] == str(index) and str(index) in manifest['sha256']
    np.save(index, np.arange(9))
    with pytest.raises(RuntimeError, match='index changed'):
        load_manifest(path, identity)
    with pytest.raises(RuntimeError, match='manifest changed'):
        load_manifest(path, 'bad')


# --- equivalence with the previous implementation --------------------------------------------

def test_matches_previous_plan_implementation(reference):
    ref = reference('data/video_mix_plan.py', 'ref_video_mix_plan')
    # Mixture quotas and duration intentionally change; preserve queue permutation
    # and temporal/physical-window semantics against the previous implementation.
    for frames in (16, 70, 96, 97, 160, 1000):
        for slot in range(slot_count(frames)):
            for visit in range(20):
                assert temporal_start(frames, slot, visit) == ref.temporal_start(frames, slot, visit)
    for frames, blobs in ((70, 1), (130, 2), (170, 3), (300, 5)):
        for start in range(0, frames - 16 + 1, 7):
            assert physical_segments(frames, blobs, start) == ref.physical_segments(frames, blobs, start)
    for size in (1, 5, 1024, 1025, 57578236):
        positions = np.unique(np.array([0, 1, 2, size - 1, size // 2]) % size)
        for key in (0, 7, 2**64 - 1):
            assert np.array_equal(permute_queue(positions, size, key), ref.permute_queue(positions, size, key))
    sizes = (57578236, 2517565, 1267916, 156433)
    plan, ref_plan = MixPlan(sizes, 0), ref.MixPlan(sizes, 0)
    for source in range(4):
        ordinals = np.array([0, 1, 2, sizes[source] - 1, sizes[source], 2 * sizes[source] + 3, 10**9])
        assert np.array_equal(plan.slots(source, ordinals), ref_plan.slots(source, ordinals))


def test_training_window_matches_previous_slot_source_logic(reference):
    ref = reference('data/video_mix_plan.py', 'ref_video_mix_plan')
    rng = np.random.default_rng(0)
    frames = rng.integers(16, 400, size=50)
    records = np.zeros(50, dtype=sampling.SOURCE_DTYPE)
    records['source'] = np.arange(50) * 3
    records['shard'] = rng.integers(0, 10, size=50)
    records['row'] = rng.integers(0, 1000, size=50)
    records['frames'] = frames
    records['blobs'] = 1 + np.maximum(0, (frames - 96 + 63) // 64)
    cumulative = np.concatenate(([0], ((frames + 63) // 64).cumsum()))
    for slot in range(int(cumulative[-1])):
        for ordinal in (slot, slot + 10**6, slot + 10**9):
            record, start = sampling.training_window(records, cumulative, slot, ordinal, seed=0, source_index=2)
            position = int(np.searchsorted(cumulative, slot, side='right') - 1)
            expected = ref.temporal_start(int(records[position]['frames']), slot - int(cumulative[position]),
                                          ref.mix64(0 ^ (2 << 48) ^ ordinal))
            assert start == expected and record == records[position]
            shard, source, parts = sampling.window_requests(record, start)
            assert shard == int(record['shard']) and source == int(record['source'])
            assert parts == [(int(record['row']) + blob, offset, count) for blob, offset, count in
                             ref.physical_segments(int(record['frames']), int(record['blobs']), start)]

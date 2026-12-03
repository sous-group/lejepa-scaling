"""Crop geometry and seeds equal the previous crop_geometry/sampling_seeds modules; cross-blob assembly."""
import numpy as np
import pytest

import data as datamod
import decode


@pytest.mark.parametrize('seed', [0, 5, 2**62 + 3])
def test_squash_geometry_matches_reference(reference, seed):
    ref = reference('data/crop_geometry.py', 'ref_crop_geometry')
    clips, frames, local_crops = 5, 16, 6
    widths = np.repeat(np.array([640, 384, 1280, 384, 720], dtype=np.uint32), frames)
    heights = np.repeat(np.array([384, 640, 384, 384, 480], dtype=np.uint32), frames)
    expected = ref.sample_multicrop_geometry_squash(widths, heights, clips=clips, frames=frames, local_crops=local_crops,
                                                    local_scale=(0.02, 0.4), global_scale=(0.8, 1.0), seed=seed)
    actual = decode.sample_squash_geometry(clips=clips, frames=frames, local_crops=local_crops,
                                           local_scale=(0.02, 0.4), global_scale=(0.8, 1.0), seed=seed)
    assert np.array_equal(expected[0], actual[0])
    assert all(np.array_equal(e, a) for e, a in zip(expected[1], actual[1]))
    assert all(np.array_equal(e, a) for e, a in zip(expected[2], actual[2]))
    assert actual[0].shape == (clips * frames, 4) and actual[0].dtype == np.int32
    assert all(m.dtype == np.uint32 and not m.any() for m in actual[2])


def test_geometry_seed_matches_previous_per_rank_composition(reference):
    ref = reference('data/sampling_seeds.py', 'ref_sampling_seeds')
    for batch_index in (0, 1, 5000, 380626):
        for rank in range(8):
            assert decode.geometry_seed(0, batch_index, rank) == ref.geometry_seed(0, 0, batch_index, rank=rank, per_rank=True)
    assert ref.effective_seed(0, True, {'SLURM_PROCID': '5'}) == 5


def packet_clip(first_pts, count, width=64, height=48):
    packets = tuple(bytes([first_pts + i]) * 4 for i in range(count))
    return datamod.PacketClip(packets, np.arange(first_pts, first_pts + count), np.arange(first_pts, first_pts + count),
                              width, height, 4 * count)


def test_cross_blob_assembly_rebases_pts_and_keeps_bytes():
    first = packet_clip(48, 16)   # keyframe at 48, frames 54..63 wanted -> 16 packets from keyframe
    first = datamod.PacketClip(first.packets, first.packet_pts, np.arange(54, 64), 64, 48, first.read_bytes)
    second = packet_clip(0, 6)
    merged = datamod.assemble_packets([first, second])
    assert merged.packets == first.packets + second.packets
    assert merged.packet_pts.tolist() == list(range(0, 22))
    assert merged.target_pts.tolist() == list(range(6, 16)) + list(range(16, 22))
    assert merged.read_bytes == first.read_bytes + second.read_bytes
    with pytest.raises(RuntimeError, match='16 real frames'):
        datamod.assemble_packets([first, packet_clip(0, 7)])
    with pytest.raises(RuntimeError, match='dimensions'):
        datamod.assemble_packets([first, packet_clip(0, 6, width=32)])
    assert datamod.assemble_packets([second]) is second


def test_indexed_clip_reads_from_preceding_keyframe():
    class Handle:
        def __init__(self, payload):
            self.payload = payload
        def read_range(self, begin, length):
            return self.payload[begin:begin + length]
    payload = bytes(range(0, 200))
    offsets = list(range(0, 201, 5))  # 40 packets of 5 bytes
    metadata = dict(encoded_frames=40, width=64, height=48, offsets=offsets, pts=list(range(40)), keyframes=[0, 8, 16, 24, 32])
    clip = datamod.indexed_clip(Handle(payload), metadata, start=10, frames=16)
    assert clip.packet_pts.tolist() == list(range(8, 26)) and clip.target_pts.tolist() == list(range(10, 26))
    assert b''.join(clip.packets) == payload[40:130] and clip.read_bytes == 90
    with pytest.raises(ValueError):
        datamod.indexed_clip(Handle(payload), metadata, start=30, frames=16)
    prepared = datamod.prepare_batch([clip, clip], 1.5)
    assert prepared.clips == 2 and prepared.frames == 16 and prepared.clip_packet_offsets.tolist() == [0, 18, 36]
    assert prepared.canvas_width == 64 and prepared.packet_bytes == 180 and prepared.payload_bytes == 180

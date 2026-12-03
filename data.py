"""Lance reads, mixed-source batches, prefetch, and GPU view preparation.

The training stream is prebatched and DDP-sharded: for global update ``k``
rank ``r`` receives rows ``MixPlan.draws(k, r)`` (128 ``(source, ordinal)``
pairs), resolves every ordinal to a slot/window, reads the indexed H.264
packets straight out of the Lance stores (range reads, no decoding on CPU),
and hands the packets to this rank's native pipeline.  CPU preparation runs
``prefetch_depth`` batches ahead in threads; a single GPU thread decodes the
next batch into the alternate pipeline slot while the model trains on the
current one.  Prefetching never touches the committed update counter.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import os
import threading
import time

import lance
import numpy as np
import torch
import torch.distributed as dist

from decode import CROP_GEOMETRY, Pipeline, PreparedBatch, geometry_seed
from sampling import CLIP_FRAMES, GLOBAL_BATCH, NAMES, MixPlan, HeldoutPlan, manifest_plan, training_window, window_requests

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
METADATA_COLUMNS = ['encoded_frames', 'width', 'height', 'offsets', 'pts', 'keyframes']


# ---------------------------------------------------------------------------
# Indexed H.264 range reads
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PacketClip:
    packets: tuple[bytes, ...]
    packet_pts: np.ndarray
    target_pts: np.ndarray
    width: int
    height: int
    read_bytes: int


def indexed_clip(handle, metadata: dict, start: int, frames: int) -> PacketClip:
    """Read exactly the packets from the preceding keyframe through ``start + frames``."""
    encoded_frames = int(metadata["encoded_frames"])
    if start < 0 or start + frames > encoded_frames:
        raise ValueError("requested frames are outside the indexed physical row")
    keys = np.asarray(metadata["keyframes"], dtype=np.int64)
    key_position = int(np.searchsorted(keys, start, side="right")) - 1
    if key_position < 0:
        raise RuntimeError("indexed H.264 row has no preceding keyframe")
    first = int(keys[key_position])
    stop = start + frames
    offsets = np.asarray(metadata["offsets"], dtype=np.int64)
    begin, end = int(offsets[first]), int(offsets[stop])
    payload = handle.read_range(begin, end - begin)
    if len(payload) != end - begin:
        raise IOError("short indexed H.264 Lance range read")
    packets = tuple(payload[int(offsets[index]) - begin: int(offsets[index + 1]) - begin]
                    for index in range(first, stop))
    return PacketClip(packets=packets, packet_pts=np.asarray(metadata["pts"][first:stop], dtype=np.int64),
                      target_pts=np.arange(start, stop, dtype=np.int64), width=int(metadata["width"]),
                      height=int(metadata["height"]), read_bytes=len(payload))


def assemble_packets(segments: list[PacketClip]) -> PacketClip:
    """Decode consecutive independent Annex-B blobs in one decoder session.

    Each segment begins at its own IDR, including SPS/PPS.  Rebase packet PTS
    so the native decoder gathers the requested 16 frames across both streams.
    This preserves encoded bytes and does not pad or re-encode any frame.
    """
    if len(segments) == 1:
        return segments[0]
    width, height = segments[0].width, segments[0].height
    packets, packet_pts, targets = [], [], []
    cursor = 0
    for segment in segments:
        if (segment.width, segment.height) != (width, height):
            raise RuntimeError('source dimensions changed across physical blobs')
        if len(segment.packets) != len(segment.packet_pts) or np.any(np.diff(segment.packet_pts) != 1):
            raise RuntimeError('cross-blob assembly requires indexed B-frame-free packets')
        shift = cursor - int(segment.packet_pts[0])
        packets.extend(segment.packets)
        packet_pts.extend(segment.packet_pts + shift)
        targets.extend(segment.target_pts + shift)
        cursor += len(segment.packets)
    if len(targets) != CLIP_FRAMES:
        raise RuntimeError('assembled window must contain exactly 16 real frames')
    return PacketClip(tuple(packets), np.asarray(packet_pts, dtype=np.int64),
                      np.asarray(targets, dtype=np.int64), width, height,
                      sum(s.read_bytes for s in segments))


def prepare_batch(clips: list[PacketClip], elapsed_ms: float) -> PreparedBatch:
    counts = np.asarray([len(clip.packets) for clip in clips], dtype=np.int32)
    offsets = np.concatenate((np.zeros(1, dtype=np.int32), counts.cumsum(dtype=np.int32)))
    widths = np.asarray([clip.width for clip in clips], dtype=np.uint32)
    heights = np.asarray([clip.height for clip in clips], dtype=np.uint32)
    packets = tuple(packet for clip in clips for packet in clip.packets)
    return PreparedBatch(
        packets=packets, packet_pts=np.concatenate([clip.packet_pts for clip in clips]),
        clip_packet_offsets=offsets, target_pts=np.concatenate([clip.target_pts for clip in clips]),
        widths=widths, heights=heights, canvas_width=int(widths.max()), canvas_height=int(heights.max()),
        clips=len(clips), frames=len(clips[0].target_pts),
        payload_bytes=sum(clip.read_bytes for clip in clips), packet_bytes=sum(map(len, packets)),
        prepare_ms=elapsed_ms)


def request_digest(indices, prepared: PreparedBatch) -> str:
    """Identity of one rank batch's exact rows/frames (used by the recovery smoke)."""
    digest = hashlib.sha256()
    for value in (indices, prepared.target_pts, prepared.packet_pts, prepared.clip_packet_offsets,
                  prepared.widths, prepared.heights):
        array = np.asarray(value, dtype='<i8')
        digest.update(np.asarray([array.size], dtype='<i8').tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

class SlotSource:
    """One frozen source: its eligible records, slot cumsum, and fixed validation windows."""

    def __init__(self, info: dict, *, source_index: int, seed: int, training: bool, max_open_shards: int = 64):
        self.info = info
        self.name = str(info['name'])
        self.source_index = int(source_index)
        self.seed = int(seed)
        self.training = bool(training)
        self.records = np.load(info['sources'], mmap_mode='r')
        self.cumulative = np.load(info['slots'], mmap_mode='r')
        self.validation = np.load(info['validation'], mmap_mode='r')
        if len(self.records) != int(info['source_count']) or int(self.cumulative[-1]) != int(info['slot_count']):
            raise RuntimeError(f'{self.name}: frozen index counts differ from the manifest')
        if len(self.validation) != int(info['validation_count']):
            raise RuntimeError(f'{self.name}: validation window count differs from the manifest')
        self.size = int(info['slot_count']) if self.training else int(info['validation_count'])
        self.catalog = str(info['catalog'])
        self.max_open_shards = int(max_open_shards)
        self._datasets: OrderedDict[int, object] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return self.size

    @property
    def source_ids(self) -> np.ndarray:
        table = self.records if self.training else self.validation
        return np.asarray(table['source'], dtype=np.int64)

    def _dataset(self, shard: int):
        with self._lock:
            ds = self._datasets.pop(shard, None)
            if ds is None:
                ds = lance.dataset(self.info['shard_paths'][shard], version=self.info['shard_versions'][shard])
            self._datasets[shard] = ds
            while len(self._datasets) > self.max_open_shards:
                self._datasets.popitem(last=False)
            return ds

    def requests(self, slot: int, ordinal: int):
        """(shard, source id, [(row, offset, frames), ...]) for one slot draw or validation window."""
        if self.training:
            record, start = training_window(self.records, self.cumulative, slot, ordinal,
                                            seed=self.seed, source_index=self.source_index)
        else:
            record = self.validation[slot]
            start = int(record['start'])
        return window_requests(record, start)

    def read_group(self, shard: int, requests):
        """One metadata/blob take per shard; segments are assembled by the caller."""
        ds = self._dataset(shard)
        requests = sorted(requests, key=lambda r: r[2])
        rows = [r[2] for r in requests]
        columns = list(METADATA_COLUMNS)
        if self.name != 'k710':
            columns.append('source_selection_index')
        metadata = ds.take(rows, columns=columns).to_pylist()
        handles = ds.take_blobs('h264', indices=rows)
        output = []
        try:
            for (position, segment, row, start, frames, expected_source), stored, handle in zip(
                    requests, metadata, handles, strict=True):
                if handle is None:
                    raise RuntimeError('null indexed H.264 blob')
                if self.name != 'k710' and stored['source_selection_index'] != expected_source:
                    raise RuntimeError('physical blob belongs to a different source/holdout')
                output.append((position, segment, indexed_clip(handle, stored, start, frames)))
        finally:
            for handle in handles:
                if handle is not None and not handle.closed:
                    handle.close()
        return output


def check_disjoint(training_sources, validation_sources) -> None:
    """Fail before training if a held-out source video is also eligible for training."""
    for validation in validation_sources:
        for training in training_sources:
            if training.catalog != validation.catalog:
                continue
            overlap = np.intersect1d(training.source_ids, validation.source_ids, assume_unique=True)
            if len(overlap):
                raise RuntimeError(f'{training.name}: {len(overlap):,} held-out sources are eligible for training')


# ---------------------------------------------------------------------------
# Prebatched, prefetched iterables
# ---------------------------------------------------------------------------

def distributed_position(expected_world_size: int) -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
        world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    if world != int(expected_world_size) or not 0 <= rank < world:
        raise RuntimeError("DDP geometry changed: "
                           f"expected world={expected_world_size}, got rank={rank}, world={world}")
    return rank, world


def environment_local_rank() -> int:
    candidates = {name: int(os.environ[name]) for name in ("LOCAL_RANK", "SLURM_LOCALID") if name in os.environ}
    if not candidates:
        return 0
    if len(set(candidates.values())) != 1:
        raise RuntimeError("inconsistent process-local rank environment: "
                           + ", ".join(f"{name}={value}" for name, value in candidates.items()))
    return next(iter(candidates.values()))


class BatchStream:
    """Shared machinery: Lance read pool, two native slots, prefetch iteration."""

    def __init__(self, sources, *, batch_size, world_size, seed, loader, augmentation, training):
        self.sources = list(sources)
        self.batch_size = int(batch_size)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.training = bool(training)
        self.num_frames = CLIP_FRAMES
        self.decode_workers = int(loader['decode_workers'])
        self.read_workers = int(loader['read_workers'])
        self.prefetch_depth = int(loader['prefetch_depth'])
        self.pipeline_slots = int(loader['pipeline_slots'])
        if self.pipeline_slots != 2:
            raise ValueError("two buffer slots are required so a batch is never overwritten while in use")
        if min(self.decode_workers, self.read_workers, self.prefetch_depth) < 1:
            raise ValueError("loader worker counts must be positive")
        if str(loader['crop_geometry']) != CROP_GEOMETRY:
            raise ValueError(f"this pipeline implements only {CROP_GEOMETRY}")
        self.global_size = int(augmentation['global_size'])
        self.local_size = int(augmentation['local_size'])
        self.local_crops = int(augmentation['local_crops'])
        self.local_scale = tuple(float(v) for v in augmentation['local_scale'])
        self.global_scale = tuple(float(v) for v in augmentation['global_scale'])
        self.digest_limit = int(loader.get('request_digest_batches', 10))
        self.request_digests: dict[int, str] = {}
        self.cross_blob_windows = 0
        self._pipelines: list[Pipeline] = []
        self._read_executor: ThreadPoolExecutor | None = None
        self._runtime_owner: tuple[int, int, int] | None = None
        self.rank = None

    # -- runtime ------------------------------------------------------------

    def open_runtime(self) -> None:
        rank, _ = distributed_position(self.world_size)
        owner = self._runtime_owner
        if self._pipelines:
            if owner is None or owner[0] != os.getpid() or owner[1] != rank:
                raise RuntimeError("rocDecode runtime ownership changed after creation: "
                                   f"created={owner}, current=(pid={os.getpid()}, rank={rank})")
            return
        if not torch.cuda.is_available():
            raise RuntimeError("the rocDecode loader requires a ROCm GPU")
        if self.world_size > 1 and not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError("create the loader runtime after the process group binds the rank-local GPU")
        local_rank = environment_local_rank()
        visible = torch.cuda.device_count()
        if visible < self.world_size or not 0 <= local_rank < visible:
            raise RuntimeError("every GPU of this one-node job must be visible to every rank so its "
                               f"device ordinal reaches the right VCN engine; local_rank={local_rank}, "
                               f"visible={visible}, world={self.world_size}")
        device = torch.cuda.current_device()
        if device != local_rank:
            raise RuntimeError(f"device binding mismatch: rank={rank} local_rank={local_rank} current={device}")
        torch.cuda.set_device(device)
        pipelines: list[Pipeline] = []
        try:
            for _ in range(self.pipeline_slots):
                pipelines.append(Pipeline(self.batch_size, self.num_frames, device=device,
                                          decode_workers=self.decode_workers))
            executor = ThreadPoolExecutor(max_workers=self.read_workers, thread_name_prefix="lance-read")
        except Exception:
            for pipeline in reversed(pipelines):
                pipeline.close()
            raise
        self._pipelines = pipelines
        self._read_executor = executor
        self._runtime_owner = (os.getpid(), int(rank), int(device))
        self.rank = int(rank)
        print(f"[decode-runtime] pid={os.getpid()} rank={rank} device=cuda:{device} "
              f"slots={self.pipeline_slots} visible={visible}", flush=True)

    def close(self) -> None:
        owner = self._runtime_owner
        if owner is not None and owner[0] != os.getpid():
            self._read_executor = None
            self._pipelines = []
            self._runtime_owner = None
            return
        executor = self._read_executor
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
            self._read_executor = None
        for pipeline in reversed(self._pipelines):
            pipeline.close()
        self._pipelines = []
        self._runtime_owner = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # -- per-batch work -----------------------------------------------------

    def _read_requests(self, selections, batch_index: int, indices) -> PreparedBatch:
        """selections: list of (source, slot, ordinal) in batch position order."""
        started = time.perf_counter()
        groups: dict[tuple[int, int], list] = {}
        segments: list = [None] * len(selections)
        for position, (source_id, slot, ordinal) in enumerate(selections):
            shard, expected_source, parts = self.sources[source_id].requests(int(slot), int(ordinal))
            segments[position] = [None] * len(parts)
            groups.setdefault((source_id, shard), []).extend(
                (int(position), i, row, start, count, expected_source)
                for i, (row, start, count) in enumerate(parts))
        assert self._read_executor is not None
        futures = [self._read_executor.submit(self.sources[source_id].read_group, shard, requests)
                   for (source_id, shard), requests in groups.items()]
        for future in as_completed(futures):
            for position, segment, clip in future.result():
                segments[position][segment] = clip
        if any(not parts or any(part is None for part in parts) for parts in segments):
            raise RuntimeError('incomplete cross-blob window')
        prepared = prepare_batch([assemble_packets(parts) for parts in segments],
                                 (time.perf_counter() - started) * 1000)
        self.cross_blob_windows += sum(len(parts) > 1 for parts in segments)
        if batch_index < self.digest_limit:
            self.request_digests[batch_index] = request_digest(indices, prepared)
        return prepared

    def _process(self, slot: int, prepared: PreparedBatch, batch_index: int) -> dict:
        seed = geometry_seed(self.seed, batch_index, self.rank)
        views = self._pipelines[slot].process(
            prepared, global_size=self.global_size, local_size=self.local_size, local_crops=self.local_crops,
            local_scale=self.local_scale, global_scale=self.global_scale, seed=seed)
        views.timings_ms.update(read=prepared.prepare_ms, canvas_width=prepared.canvas_width,
                                canvas_height=prepared.canvas_height, payload_bytes=prepared.payload_bytes)
        return dict(global_frame=views.global_frame, local_frames=views.local_frames,
                    crop_geometry=CROP_GEOMETRY, squash_filter=views.squash_filter,
                    geometry_seed=seed, batch_index=batch_index, timings_ms=views.timings_ms)

    def _prepare(self, batch_index: int) -> PreparedBatch:  # pragma: no cover - subclass hook
        raise NotImplementedError

    def iterate(self, start_batch: int, stop_batch: int):
        """Yield GPU uint8 view batches for [start_batch, stop_batch) with prefetch overlap."""
        self.open_runtime()
        if not 0 <= start_batch <= stop_batch:
            raise RuntimeError('invalid batch range')
        if start_batch == stop_batch:
            return
        cpu_pool = ThreadPoolExecutor(max_workers=self.prefetch_depth, thread_name_prefix="prefetch")
        gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode-slot")
        futures: deque = deque()
        submitted = start_batch

        def submit() -> None:
            nonlocal submitted
            futures.append(cpu_pool.submit(self._prepare, submitted))
            submitted += 1

        try:
            while submitted < min(start_batch + self.prefetch_depth, stop_batch):
                submit()
            prepared = futures.popleft().result()
            if submitted < stop_batch:
                submit()
            current = gpu_pool.submit(self._process, start_batch % self.pipeline_slots, prepared, start_batch)
            for batch_index in range(start_batch, stop_batch):
                views = current.result()
                following = None
                if batch_index + 1 < stop_batch:
                    # Wait for the next CPU batch before yielding so the GPU slot
                    # for batch k+1 is already being filled while k trains.
                    prepared = futures.popleft().result()
                    if submitted < stop_batch:
                        submit()
                    following = gpu_pool.submit(self._process, (batch_index + 1) % self.pipeline_slots,
                                                prepared, batch_index + 1)
                yield views
                if following is not None:
                    current = following
        finally:
            for future in futures:
                future.cancel()
            cpu_pool.shutdown(wait=True, cancel_futures=True)
            gpu_pool.shutdown(wait=True, cancel_futures=True)


class TrainingStream(BatchStream):
    """The 70/15/10/5 mixture: global batch k, rank r -> 128 clips, counter addressed."""

    def __init__(self, manifest: dict, *, rank: int, world_size: int, batch_size: int, seed: int,
                 loader: dict, augmentation: dict):
        sources = [SlotSource(info, source_index=i, seed=int(manifest['seed']), training=True,
                              max_open_shards=int(loader.get('max_open_shards', 64)))
                   for i, info in enumerate(manifest['sources'])]
        super().__init__(sources, batch_size=batch_size, world_size=world_size, seed=seed,
                         loader=loader, augmentation=augmentation, training=True)
        if self.world_size * self.batch_size != GLOBAL_BATCH:
            raise ValueError('frozen mix requires eight ranks x 128 clips = 1,024')
        if tuple(s.name for s in self.sources) != NAMES:
            raise ValueError('source order must be BVD/PE/K710/SSv2')
        self.plan: MixPlan = manifest_plan(manifest)
        self.total_batches = int(manifest['schedule']['total_steps'])
        self.plan_rank = int(rank)

    def draws(self, batch_index: int) -> np.ndarray:
        return self.plan.draws(batch_index, self.plan_rank, self.world_size)

    def _prepare(self, batch_index: int) -> PreparedBatch:
        indices = self.draws(batch_index)
        selections = [None] * len(indices)
        for source_id in range(4):
            positions = np.flatnonzero(indices[:, 0] == source_id)
            ordinals = indices[positions, 1]
            slots = self.plan.slots(source_id, ordinals)
            for position, slot, ordinal in zip(positions, slots, ordinals):
                selections[int(position)] = (source_id, int(slot), int(ordinal))
        return self._read_requests(selections, batch_index, indices)


class MixedValidationStream(BatchStream):
    """Forty fixed mixed batches, physically sharded into eight groups of 128."""

    def __init__(self, manifest, *, rank, world_size, batch_size, seed, loader, augmentation, batches=40):
        if (world_size, batch_size, batches) != (8, 128, 40):
            raise ValueError('mixed validation requires 40 batches, eight ranks, 128 clips/rank')
        sources = [SlotSource(info, source_index=i, seed=int(manifest['seed']), training=False,
                              max_open_shards=int(loader['max_open_shards']))
                   for i, info in enumerate(manifest['sources'])]
        super().__init__(sources, batch_size=batch_size, world_size=world_size, seed=seed,
                         loader=loader, augmentation=augmentation, training=False)
        self.plan = HeldoutPlan(tuple(len(s) for s in sources), seed)
        self.plan_rank = int(rank)
        self.total_batches = int(batches)
        self.total_clips = self.total_batches * GLOBAL_BATCH

    def draws(self, batch_index):
        return self.plan.draws(batch_index, rank=self.plan_rank, world_size=self.world_size)

    def _prepare(self, batch_index):
        rows = self.draws(batch_index)
        return self._read_requests([(int(s), int(row), int(row)) for s, row in rows], batch_index, rows)


class ValidationStream(BatchStream):
    """Fixed held-out windows of one source: 2,048 clips, two global batches, same every time."""

    def __init__(self, manifest: dict, source_index: int, *, rank: int, world_size: int, batch_size: int,
                 seed: int, loader: dict, augmentation: dict):
        info = manifest['sources'][source_index]
        source = SlotSource(info, source_index=source_index, seed=int(manifest['seed']), training=False,
                            max_open_shards=int(loader.get('max_open_shards', 64)))
        super().__init__([source], batch_size=batch_size, world_size=world_size, seed=seed,
                         loader=loader, augmentation=augmentation, training=False)
        self.name = source.name
        self.total_clips = len(source)
        global_batch = self.batch_size * self.world_size
        if self.total_clips % global_batch:
            raise RuntimeError(f'validation source {self.name} size {self.total_clips} is not divisible by {global_batch}')
        self.total_batches = self.total_clips // global_batch
        self._plan = np.arange(self.total_clips).reshape(self.total_batches, self.world_size, self.batch_size)[:, rank]

    def _prepare(self, batch_index: int) -> PreparedBatch:
        indices = self._plan[batch_index]
        selections = [(0, int(slot), int(slot)) for slot in indices]
        return self._read_requests(selections, batch_index, indices)


# ---------------------------------------------------------------------------
# GPU view preparation (flips, local photometrics, normalization)
# ---------------------------------------------------------------------------

class ViewPreparer:
    """RPP crops -> normalized float views; the reference ViewBuilder's post-crop steps.

    Draw order on the device RNG: global flips, local flips, local jitter gate
    and brightness/contrast/saturation factors, grayscale gate.  Crops are not
    redrawn here: RPP already produced the spatial views.
    """

    def __init__(self, device, *, flip_p=0.5, jitter=(0.4, 0.4, 0.2), jitter_p=0.8, gray_p=0.2,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.flip_p = float(flip_p)
        self.jitter_strength = tuple(float(v) for v in jitter)
        self.jitter_p = float(jitter_p)
        self.gray_p = float(gray_p)
        self.mean = torch.tensor(mean, device=device).view(3, 1, 1)
        self.std = torch.tensor(std, device=device).view(3, 1, 1)

    @torch.no_grad()
    def __call__(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        global_view = batch["global_frame"].float().div_(255.0)
        local_views = batch["local_frames"].permute(1, 0, 2, 3, 4, 5).float().div_(255.0)
        clips, views = global_view.shape[0], local_views.shape[0]
        global_flip = (torch.rand(clips, device=global_view.device) < self.flip_p).view(clips, 1, 1, 1, 1)
        local_flip = (torch.rand(views, clips, device=local_views.device) < self.flip_p).view(views, clips, 1, 1, 1, 1)
        global_view = torch.where(global_flip, global_view.flip(-1), global_view)
        local_views = torch.where(local_flip, local_views.flip(-1), local_views)
        local_views = self.jitter(local_views)
        return self.normalize(global_view), self.normalize(local_views)

    @staticmethod
    def luminance(x):
        return 0.299 * x[..., 0:1, :, :] + 0.587 * x[..., 1:2, :, :] + 0.114 * x[..., 2:3, :, :]

    def jitter(self, x):
        V, B = x.shape[:2]
        device = x.device
        shape = (V, B, 1, 1, 1, 1)

        def factor(strength):
            return torch.empty(V, B, device=device).uniform_(1 - strength, 1 + strength).view(shape)

        apply = (torch.rand(V, B, device=device) < self.jitter_p).view(shape)
        one = torch.ones(shape, device=device)
        bri, con, sat = (torch.where(apply, factor(s), one) for s in self.jitter_strength)

        x = (x * bri).clamp_(0, 1)
        m = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = ((x - m) * con + m).clamp_(0, 1)
        lum = self.luminance(x)
        x = ((x - lum) * sat + lum).clamp_(0, 1)

        to_gray = (torch.rand(V, B, device=device) < self.gray_p).view(shape)
        return torch.where(to_gray, self.luminance(x).expand_as(x), x)

    def normalize(self, x):
        return (x - self.mean) / self.std


def build_view_preparer(device, augmentation: dict) -> ViewPreparer:
    return ViewPreparer(device, flip_p=0.5 if bool(augmentation['hflip']) else 0.0,
                        jitter=tuple(augmentation['color_jitter']), jitter_p=float(augmentation['color_jitter_prob']),
                        gray_p=float(augmentation['grayscale_prob']), mean=tuple(augmentation['mean']),
                        std=tuple(augmentation['std']))


__all__ = ['BatchStream', 'PacketClip', 'SlotSource', 'TrainingStream', 'ValidationStream', 'ViewPreparer',
           'assemble_packets', 'build_view_preparer', 'check_disjoint', 'distributed_position', 'indexed_clip',
           'prepare_batch', 'request_digest']

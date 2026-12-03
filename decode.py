"""Native rocDecode/RPP interface and crop geometry for the ``lkuhn_squash_v1`` views.

Compressed Annex-B packets stay in Python-owned ``bytes``.  The repo-local
bridge (``native/bridge``) owns a pool of persistent rocDecode sessions on one
GPU, converts the selected NV12 surfaces to RGB inside a torch-owned canvas,
squashes every frame to a 224x224 square, and lets RPP cut the global and
local crops directly into torch-owned uint8 view tensors.  No decoded pixel
ever travels through host memory.

Geometry: every clip draws its six local boxes and then its global box from
one ``random.Random(seed)`` stream in the 224-square (RandomResizedCrop-style
area/aspect sampling), shared by all 16 frames.  Flips and photometrics are
applied later on the GPU views (see ``data.ViewPreparer``), never here.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from sampling import sha256

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / 'native'
BRIDGE_LIBRARY = NATIVE / 'bridge' / 'libjepa_rocdecode_rpp.so'
BRIDGE_CAPABILITIES = NATIVE / 'bridge' / 'rpp_build_capabilities.json'
BRIDGE_SOURCE = NATIVE / 'bridge' / 'source' / 'rocdecode_rpp.cpp'
ROCDECODE_LIBRARY = NATIVE / 'rocdecode' / 'lib' / 'librocdecode.so.1'
VAAPI_MANIFEST = NATIVE / 'vaapi-runtime.json'
CROP_GEOMETRY = 'lkuhn_squash_v1'
SQUASH_SIZE = 224
SQUASH_FILTERS = {1: 'TRIANGULAR', 2: 'BILINEAR'}
_LOADED_DEPENDENCIES: list[ctypes.CDLL] = []


# ---------------------------------------------------------------------------
# Asset identity
# ---------------------------------------------------------------------------

def vaapi_library_dir() -> Path:
    data = json.loads(VAAPI_MANIFEST.read_text())
    return ROOT / data['bundle'] / data['library_dir']


def verify_vaapi_bundle() -> dict:
    """Hash the pinned AMD VA-API user-space bundle shipped under native/."""
    data = json.loads(VAAPI_MANIFEST.read_text())
    bundle = (ROOT / data['bundle']).resolve()
    for name, expected in data['files'].items():
        path = bundle / name
        if not path.resolve().is_relative_to(bundle) or sha256(path) != expected:
            raise RuntimeError(f'AMD VA-API runtime file changed: {name}')
    for name, expected in data['symlinks'].items():
        path = bundle / name
        if (not path.is_symlink() or str(path.readlink()) != expected
                or not path.resolve().is_relative_to(bundle) or not path.is_file()):
            raise RuntimeError(f'AMD VA-API runtime symlink changed: {name}')
    return dict(bundle=str(bundle), files=len(data['files']), symlinks=len(data['symlinks']),
                packages=[dict(name=p['name'], version=p['version']) for p in data['packages']])


def verify_native_assets() -> dict:
    """Check the bridge against its build record and hash the patched rocDecode."""
    for path in (BRIDGE_LIBRARY, BRIDGE_CAPABILITIES, BRIDGE_SOURCE, ROCDECODE_LIBRARY):
        if not path.is_file():
            raise RuntimeError(f'missing native asset: {path}')
    meta = json.loads(BRIDGE_CAPABILITIES.read_text())
    report = dict(bridge=str(BRIDGE_LIBRARY), bridge_sha256=sha256(BRIDGE_LIBRARY),
                  bridge_source_sha256=sha256(BRIDGE_SOURCE),
                  rocdecode=str(ROCDECODE_LIBRARY.resolve()), rocdecode_sha256=sha256(ROCDECODE_LIBRARY),
                  triangular_symbol_available=bool(meta['triangular_symbol_available']),
                  filter_policy=meta['filter_policy'])
    if meta['source_sha256'] != report['bridge_source_sha256']:
        raise RuntimeError('native bridge source differs from its build record')
    if meta['library_sha256'] != report['bridge_sha256']:
        raise RuntimeError('native bridge library differs from its build record')
    if meta.get('rocdecode_sha256') not in (None, report['rocdecode_sha256']):
        raise RuntimeError('patched rocDecode library differs from its build record')
    report['vaapi'] = verify_vaapi_bundle()
    return report


# ---------------------------------------------------------------------------
# ctypes bridge
# ---------------------------------------------------------------------------

def _load_library() -> ctypes.CDLL:
    """Load the repo-local rocDecode first so the bridge binds to it by soname."""
    dependency = ctypes.CDLL(str(ROCDECODE_LIBRARY.resolve()), mode=ctypes.RTLD_GLOBAL)
    _LOADED_DEPENDENCIES.append(dependency)
    library = ctypes.CDLL(str(BRIDGE_LIBRARY), mode=ctypes.RTLD_GLOBAL)
    void_pointer = ctypes.c_void_p
    library.jepa_rocdecode_rpp_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    library.jepa_rocdecode_rpp_create.restype = void_pointer
    library.jepa_rocdecode_rpp_destroy.argtypes = [void_pointer]
    library.jepa_rocdecode_rpp_destroy.restype = ctypes.c_int
    library.jepa_rocdecode_rpp_error.argtypes = [void_pointer]
    library.jepa_rocdecode_rpp_error.restype = ctypes.c_char_p
    library.jepa_rocdecode_rpp_decode.argtypes = [
        void_pointer, ctypes.POINTER(void_pointer), ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int, void_pointer,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32]
    library.jepa_rocdecode_rpp_decode.restype = ctypes.c_int
    for name in ('jepa_rocdecode_rpp_set_color_fence', 'jepa_rocdecode_rpp_squash',
                 'jepa_rocdecode_rpp_squash_filter'):
        if not hasattr(library, name):
            raise RuntimeError(f'native bridge lacks {name}; the matched squash geometry requires it')
    library.jepa_rocdecode_rpp_set_color_fence.argtypes = [void_pointer, ctypes.c_int]
    library.jepa_rocdecode_rpp_set_color_fence.restype = ctypes.c_int
    library.jepa_rocdecode_rpp_resize_crop_mirror.argtypes = [
        void_pointer, void_pointer, void_pointer, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32)]
    library.jepa_rocdecode_rpp_resize_crop_mirror.restype = ctypes.c_int
    library.jepa_rocdecode_rpp_synchronize.argtypes = [void_pointer]
    library.jepa_rocdecode_rpp_synchronize.restype = ctypes.c_int
    library.jepa_rocdecode_rpp_squash.argtypes = [
        void_pointer, void_pointer, void_pointer, ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
    library.jepa_rocdecode_rpp_squash.restype = ctypes.c_int
    library.jepa_rocdecode_rpp_squash_filter.argtypes = [void_pointer]
    library.jepa_rocdecode_rpp_squash_filter.restype = ctypes.c_int
    return library


_PY_BYTES_AS_STRING = ctypes.pythonapi.PyBytes_AsString
_PY_BYTES_AS_STRING.argtypes = [ctypes.py_object]
_PY_BYTES_AS_STRING.restype = ctypes.c_void_p


# ---------------------------------------------------------------------------
# Batch records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PreparedBatch:
    """CPU-side description of one decoded batch: packets plus frame selection."""
    packets: tuple[bytes, ...]
    packet_pts: np.ndarray
    clip_packet_offsets: np.ndarray
    target_pts: np.ndarray
    widths: np.ndarray
    heights: np.ndarray
    canvas_width: int
    canvas_height: int
    clips: int
    frames: int
    payload_bytes: int
    packet_bytes: int
    prepare_ms: float


@dataclass
class ViewBatch:
    global_frame: torch.Tensor          # (clips, frames, 3, G, G) uint8, view into a pipeline slot
    local_frames: torch.Tensor          # (clips, local_crops, frames, 3, L, L) uint8
    global_rois: np.ndarray
    local_rois: list[np.ndarray]
    squash_filter: str
    timings_ms: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Crop geometry (lkuhn_squash_v1)
# ---------------------------------------------------------------------------

def _box(rng, scale, ratio, size):
    # ViewBuilder.sample_boxes: independent area/ratio and continuous offsets,
    # with each side clipped independently. Quantize only for RPP's integer ROI.
    area = size * size * rng.uniform(*scale)
    aspect = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
    width = min(size, math.sqrt(area * aspect))
    height = min(size, math.sqrt(area / aspect))
    x = rng.random() * (size - width)
    y = rng.random() * (size - height)
    w = min(size, max(1, round(width)))
    h = min(size, max(1, round(height)))
    return min(size-w, max(0, round(x))), min(size-h, max(0, round(y))), w, h


def sample_squash_geometry(*, clips, frames, local_crops, local_scale=(0.02, 0.4),
                           global_scale=(0.8, 1.0), ratio=(3/4, 4/3), seed=0, frame_size=SQUASH_SIZE):
    """Per-clip XYWH boxes in the square intermediate, expanded over frames; no flips."""
    if clips < 1 or frames < 1 or local_crops < 0 or frame_size < 1:
        raise ValueError("invalid clip/view/frame dimensions")
    for scale in (local_scale, global_scale):
        if len(scale) != 2 or not 0 < scale[0] <= scale[1] <= 1:
            raise ValueError("crop scales must satisfy 0 < low <= high <= 1")
    if len(ratio) != 2 or not 0 < ratio[0] <= ratio[1]:
        raise ValueError("invalid aspect ratio range")
    rng = random.Random(int(seed))
    global_rois = np.empty((clips, 4), dtype=np.int32)
    local_rois = [np.empty((clips, 4), dtype=np.int32) for _ in range(local_crops)]
    for clip in range(clips):
        for view in range(local_crops):
            local_rois[view][clip] = _box(rng, local_scale, ratio, frame_size)
        global_rois[clip] = _box(rng, global_scale, ratio, frame_size)
    mirrors = [np.zeros(clips * frames, dtype=np.uint32) for _ in range(local_crops)]
    return (np.repeat(global_rois, frames, axis=0),
            [np.repeat(rois, frames, axis=0) for rois in local_rois], mirrors)


def geometry_seed(seed, batch_index, rank, epoch=0):
    """Per-rank, per-batch geometry seed (the previous loader's composition)."""
    return (int(seed) + int(epoch) * 0xA24BAED4963EE407 + int(batch_index) * 0x9FB21C651E98DF25
            + int(rank)) & ((1 << 63) - 1)


# ---------------------------------------------------------------------------
# Persistent pipeline
# ---------------------------------------------------------------------------

class Pipeline:
    """Persistent rocDecode sessions and RPP buffers for one rank and one slot.

    Two slots per dataset let the next batch decode while the model consumes
    the current one: each slot owns its decoded canvas and view tensors.
    """

    def __init__(self, max_clips: int, frames: int, *, device: int, decode_workers: int) -> None:
        if min(max_clips, frames, decode_workers) < 1:
            raise ValueError("all pipeline capacities/worker counts must be positive")
        self._owner_pid = os.getpid()
        self.device_index = int(device)
        self._bind_device("pipeline creation")
        self.device = torch.device("cuda", self.device_index)
        self.max_clips = int(max_clips)
        self.frames = int(frames)
        self.max_frames = self.max_clips * self.frames
        self.decode_workers = min(int(decode_workers), self.max_clips)
        self._library = _load_library()
        self._handle = self._library.jepa_rocdecode_rpp_create(
            self.device_index, self.max_frames, self.max_clips, self.decode_workers)
        if not self._handle:
            message = self._library.jepa_rocdecode_rpp_error(None)
            detail = message.decode() if message else "unknown native error"
            raise RuntimeError(f"failed to create rocDecode/RPP context: {detail}")
        # Mixed-resolution batches have a different max canvas surprisingly
        # often.  Retain one flat, power-of-two backing allocation and expose
        # an exact-shaped view instead of reallocating multi-GiB tensors.
        self._decoded_storage: torch.Tensor | None = None
        self._decoded: torch.Tensor | None = None
        self._squashed: torch.Tensor | None = None
        self._global_output: torch.Tensor | None = None
        self._global_signature: tuple[int, int] | None = None
        self._local_view_major: torch.Tensor | None = None
        self._local_final: torch.Tensor | None = None
        self._local_signature: tuple[int, int, int, int] | None = None
        self._native_allocation_pending = False
        # Keep the final view-major -> clip-major copy off PyTorch's default
        # stream so a second slot can prepare while the model computes.
        self._layout_stream = torch.cuda.Stream(device=self.device)

    # -- lifetime -----------------------------------------------------------

    def _bind_device(self, operation: str) -> None:
        """HIP's current device is thread-local; bind every calling thread."""
        current_pid = os.getpid()
        if current_pid != self._owner_pid:
            raise RuntimeError("rocDecode/RPP pipeline cannot cross a process boundary: "
                               f"created by pid={self._owner_pid}, used by pid={current_pid} during {operation}")
        if not torch.cuda.is_available():
            raise RuntimeError(f"ROCm GPU became unavailable during rocDecode {operation}")
        torch.cuda.set_device(self.device_index)
        current_device = torch.cuda.current_device()
        if current_device != self.device_index:
            raise RuntimeError("failed to bind rocDecode/RPP calling thread: "
                               f"expected cuda:{self.device_index}, got cuda:{current_device} during {operation}")

    def _require_open(self, operation: str) -> None:
        if getattr(self, "_handle", None) is None:
            raise RuntimeError(f"rocDecode/RPP pipeline is closed during {operation}")

    def close(self) -> None:
        # A forked child must never synchronize, free, or destroy its parent's
        # handles; make the inherited wrapper inert instead.
        if os.getpid() != getattr(self, "_owner_pid", os.getpid()):
            self._handle = None
            return
        handle = getattr(self, "_handle", None)
        if handle:
            self._bind_device("pipeline destruction")
            layout_stream = getattr(self, "_layout_stream", None)
            if layout_stream is not None:
                layout_stream.synchronize()
            self._check(self._library.jepa_rocdecode_rpp_destroy(handle), "pipeline destruction")
            self._handle = None
        for name in ("_decoded", "_decoded_storage", "_squashed", "_global_output",
                     "_local_view_major", "_local_final", "_layout_stream"):
            if hasattr(self, name):
                setattr(self, name, None)

    def __getstate__(self):
        raise RuntimeError("Pipeline owns native HIP/VAAPI handles and cannot be pickled")

    def __reduce_ex__(self, _protocol):
        raise RuntimeError("Pipeline owns native HIP/VAAPI handles and cannot be pickled")

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _error(self) -> str:
        message = self._library.jepa_rocdecode_rpp_error(self._handle)
        return message.decode() if message else "unknown native error"

    def _check(self, status: int, operation: str) -> None:
        if status != 0:
            raise RuntimeError(f"{operation} failed: {self._error()}")

    # -- buffers ------------------------------------------------------------

    @staticmethod
    def _packet_arrays(packets: Iterable[bytes]):
        keepalive = []
        for packet in packets:
            if not isinstance(packet, bytes):
                packet = bytes(packet)
            if not packet:
                raise ValueError("empty video payload")
            keepalive.append(packet)
        pointers = (ctypes.c_void_p * len(keepalive))(*(_PY_BYTES_AS_STRING(p) for p in keepalive))
        lengths = (ctypes.c_size_t * len(keepalive))(*(len(p) for p in keepalive))
        return keepalive, pointers, lengths

    def _ensure_decoded(self, frame_count: int, height: int, width: int) -> torch.Tensor:
        required = int(frame_count) * int(height) * int(width) * 3
        if required <= 0:
            raise ValueError("decoded tensor dimensions must be positive")
        if self._decoded_storage is None or self._decoded_storage.numel() < required:
            capacity = 1 << (required - 1).bit_length()
            had_storage = self._decoded_storage is not None
            self._decoded = None
            self._decoded_storage = None
            if had_storage:
                # Release obsolete cached blocks before asking HIP for more.
                torch.cuda.empty_cache()
            self._decoded_storage = torch.empty(capacity, dtype=torch.uint8, device=self.device)
            self._native_allocation_pending = True
        self._decoded = self._decoded_storage[:required].view(frame_count, height, width, 3)
        return self._decoded

    def _ensure_outputs(self, *, clips: int, frames: int, local_crops: int, global_size: int, local_size: int):
        frame_count = clips * frames
        global_signature = frame_count, global_size
        if self._global_output is None or self._global_signature != global_signature:
            self._global_output = torch.empty((frame_count, 3, global_size, global_size),
                                              dtype=torch.uint8, device=self.device)
            self._native_allocation_pending = True
            self._global_signature = global_signature
        local_signature = clips, frames, local_crops, local_size
        if self._local_final is None or self._local_signature != local_signature:
            self._local_view_major = torch.empty((local_crops, frame_count, 3, local_size, local_size),
                                                 dtype=torch.uint8, device=self.device)
            self._local_final = torch.empty((clips, local_crops, frames, 3, local_size, local_size),
                                            dtype=torch.uint8, device=self.device)
            self._local_signature = local_signature
            self._native_allocation_pending = True
        return self._global_output, self._local_view_major, self._local_final

    def _handoff_native_allocations(self) -> None:
        if self._native_allocation_pending:
            # torch.empty may reuse a freed block whose previous PyTorch work
            # is still queued; native nonblocking HIP streams do not inherit
            # the allocator's stream ordering.  Fence newly allocated buffers.
            torch.cuda.synchronize(self.device)
        self._native_allocation_pending = False

    # -- processing ---------------------------------------------------------

    def process(self, prepared: PreparedBatch, *, global_size: int, local_size: int, local_crops: int,
                local_scale: tuple[float, float], global_scale: tuple[float, float], seed: int) -> ViewBatch:
        """Hardware-decode, squash to 224, and cut global/local views for one batch."""
        self._require_open("batch processing")
        self._bind_device("batch processing")
        if prepared.frames != self.frames or prepared.clips > self.max_clips:
            raise ValueError("prepared batch is incompatible with pipeline capacity")
        if local_crops < 0:
            raise ValueError("local_crops must be non-negative")
        if np.any(prepared.widths <= 0) or np.any(prepared.heights <= 0):
            raise ValueError("source dimensions must be positive")
        total_started = time.perf_counter()
        frame_count = prepared.clips * prepared.frames
        keepalive, packet_pointers, packet_lengths = self._packet_arrays(prepared.packets)

        allocation_started = time.perf_counter()
        decoded = self._ensure_decoded(frame_count, prepared.canvas_height, prepared.canvas_width)
        global_output, local_view_major, local_final = self._ensure_outputs(
            clips=prepared.clips, frames=prepared.frames, local_crops=local_crops,
            global_size=global_size, local_size=local_size)
        squash_shape = (frame_count, SQUASH_SIZE, SQUASH_SIZE, 3)
        if self._squashed is None or tuple(self._squashed.shape) != squash_shape:
            self._squashed = torch.empty(squash_shape, dtype=torch.uint8, device=self.device)
            self._native_allocation_pending = True
        self._handoff_native_allocations()
        allocation_ms = (time.perf_counter() - allocation_started) * 1_000

        decode_started = time.perf_counter()
        self._check(self._library.jepa_rocdecode_rpp_set_color_fence(self._handle, 1), "color frame fence")
        self._check(self._library.jepa_rocdecode_rpp_decode(
            self._handle, packet_pointers, packet_lengths,
            prepared.packet_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(prepared.packets),
            prepared.clip_packet_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            prepared.target_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            prepared.clips, prepared.frames, ctypes.c_void_p(decoded.data_ptr()),
            prepared.widths.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            prepared.heights.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            prepared.canvas_width, prepared.canvas_height), "rocDecode")
        decode_ms = (time.perf_counter() - decode_started) * 1_000
        assert len(keepalive) == len(prepared.packets)

        squash_started = time.perf_counter()
        self._check(self._library.jepa_rocdecode_rpp_squash(
            self._handle, ctypes.c_void_p(decoded.data_ptr()), ctypes.c_void_p(self._squashed.data_ptr()),
            prepared.widths.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            prepared.heights.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), SQUASH_SIZE),
            "RPP squash to 224")
        squash_filter = SQUASH_FILTERS.get(self._library.jepa_rocdecode_rpp_squash_filter(self._handle))
        if squash_filter is None:
            raise RuntimeError("bridge returned an unknown squash filter")
        squash_ms = (time.perf_counter() - squash_started) * 1_000

        geometry_started = time.perf_counter()
        global_rois, local_rois, local_mirrors = sample_squash_geometry(
            clips=prepared.clips, frames=prepared.frames, local_crops=local_crops,
            local_scale=local_scale, global_scale=global_scale, seed=seed)
        geometry_ms = (time.perf_counter() - geometry_started) * 1_000
        if (global_rois.shape != (frame_count, 4) or any(r.shape != (frame_count, 4) for r in local_rois)
                or any(m.shape != (frame_count,) for m in local_mirrors)):
            raise RuntimeError("RPP geometry has an unexpected shape")

        zero_mirrors = np.zeros(frame_count, dtype=np.uint32)
        global_started = time.perf_counter()
        self._resize(self._squashed, global_output, global_size, global_rois, zero_mirrors)
        global_rpp_ms = (time.perf_counter() - global_started) * 1_000
        local_started = time.perf_counter()
        for view, (rois, mirrors) in enumerate(zip(local_rois, local_mirrors)):
            self._resize(self._squashed, local_view_major[view], local_size, rois, mirrors)
        local_rpp_ms = (time.perf_counter() - local_started) * 1_000

        layout_started = time.perf_counter()
        if local_crops:
            with torch.cuda.stream(self._layout_stream):
                local_final.copy_(local_view_major.view(
                    local_crops, prepared.clips, prepared.frames, 3, local_size, local_size).permute(1, 0, 2, 3, 4, 5))
            self._layout_stream.synchronize()
        layout_ms = (time.perf_counter() - layout_started) * 1_000
        global_frame = global_output.view(prepared.clips, prepared.frames, 3, global_size, global_size)
        return ViewBatch(global_frame=global_frame, local_frames=local_final, global_rois=global_rois,
                         local_rois=local_rois, squash_filter=squash_filter,
                         timings_ms={"squash": squash_ms, "allocation": allocation_ms, "decode": decode_ms,
                                     "geometry": geometry_ms, "rpp_global": global_rpp_ms,
                                     "rpp_local": local_rpp_ms, "layout": layout_ms,
                                     "total": (time.perf_counter() - total_started) * 1_000})

    def _resize(self, source, destination, destination_size, rois, mirrors) -> None:
        self._require_open("RPP resize/crop/mirror")
        self._bind_device("RPP resize/crop/mirror")
        rois = np.ascontiguousarray(rois, dtype=np.int32)
        mirrors = np.ascontiguousarray(mirrors, dtype=np.uint32)
        self._check(self._library.jepa_rocdecode_rpp_resize_crop_mirror(
            self._handle, ctypes.c_void_p(source.data_ptr()), ctypes.c_void_p(destination.data_ptr()),
            destination_size, destination_size, rois.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            mirrors.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))), "RPP resize/crop/mirror")

    def copy_decoded_frame_for_validation(self, index: int) -> torch.Tensor:
        """CPU copy of one decoded canvas frame (tests only)."""
        self._require_open("decoded-frame validation copy")
        self._bind_device("decoded-frame validation copy")
        if self._decoded is None:
            raise RuntimeError("no decoded batch is available")
        if not 0 <= index < self._decoded.shape[0]:
            raise IndexError(index)
        return self._decoded[index].permute(2, 0, 1).contiguous().cpu()

    def synchronize(self) -> None:
        self._require_open("pipeline synchronize")
        self._bind_device("pipeline synchronize")
        self._check(self._library.jepa_rocdecode_rpp_synchronize(self._handle), "pipeline synchronize")


__all__ = ['BRIDGE_LIBRARY', 'CROP_GEOMETRY', 'Pipeline', 'PreparedBatch', 'ROCDECODE_LIBRARY',
           'SQUASH_SIZE', 'ViewBatch', 'geometry_seed', 'sample_squash_geometry', 'vaapi_library_dir',
           'verify_native_assets', 'verify_vaapi_bundle']

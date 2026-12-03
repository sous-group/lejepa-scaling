// Persistent rocDecode + RPP bridge for the video-Lance loader.
//
// 2026-09-24 (Tier 0 promotion): this is the formerly diagnostic "batched"
// variant made canonical.  Compared with the original bridge it (a) queues the
// per-frame NV12-to-RGB conversions on the worker-owned nonblocking stream and
// drains that stream once per clip instead of once per frame, and (b) splits
// every RPP resize/crop/mirror launch into calls of at most 2,048 frames.  The
// unsplit 4,096-frame RPP call produced grossly wrong views for 76-112 of 256
// clips per rank in mixed-resolution batches (jobs 31978/31979); the chunked
// call passed full-batch view parity (31981), async parity (31982) and
// PE-extreme/K710/SSv2 PyAV parity (31983).  rocdecode_rpp_batched.cpp is
// kept as an identical copy because existing launchers reference it by name.
//
// Python owns compressed Annex-B packet bytes and all large torch tensors.
// This bridge owns a pool of persistent rocDecode parser/decoder sessions,
// converts selected NV12 surfaces directly to RGB on the GPU, and applies
// batched RPP crop/resize operations without staging decoded pixels on CPU.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sys/types.h>
#include <unistd.h>

#include <hip/hip_runtime.h>
#include <rpp/rpp.h>
#include <rpp/rppt_tensor_geometric_augmentations.h>

#include "roc_video_dec.h"

namespace {

thread_local std::string global_error;

// Corpus manifests were scanned in full before launch.  PE contains a small
// 4024x384 tail and one 384x1644 source; K710 peaks at 2400x384 / 384x1328,
// and SSv2 at 790x384.  Use codec-aligned bounds that cover every retained
// PE/K710/SSv2 stream while preserving one fixed VA surface pool per worker.
constexpr uint32_t kPersistentDecoderWidth = 4096;
constexpr uint32_t kPersistentDecoderHeight = 1664;

// rocDecode 1.5 obtains a VA display from a process-global VaContext, then
// calls vaInitialize/vaTerminate for every decoder instance.  Independent
// decode contexts may submit concurrently, but racing those display lifetime
// calls from all worker threads eventually corrupts the VA driver state during
// mixed-resolution session turnover.  Keep only construction/destruction on
// a single lane; steady-state decode remains fully concurrent.
std::mutex decoder_lifecycle_mutex;

std::string hip_error(const char* operation, hipError_t status) {
    std::ostringstream message;
    message << operation << " failed: " << hipGetErrorName(status) << " ("
            << hipGetErrorString(status) << ")";
    return message.str();
}

void check_hip(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(hip_error(operation, status));
    }
}

void check_rpp(int status, const char* operation) {
    if (status != 0) {
        std::ostringstream message;
        message << operation << " failed with status " << status;
        throw std::runtime_error(message.str());
    }
}

uint32_t checked_u32(uint64_t value, const char* label) {
    if (value > std::numeric_limits<uint32_t>::max()) {
        std::ostringstream message;
        message << label << " exceeds RPP's uint32 stride limit: " << value;
        throw std::runtime_error(message.str());
    }
    return static_cast<uint32_t>(value);
}

// rocDecode's sample VideoPostProcess calls SetMatYuv2Rgb() for every frame.
// That performs a synchronous hipMemcpyToSymbol before each tiny conversion
// kernel (4,096 times for B=256,T=16).  These libx264 assets have unspecified
// H.264 matrix metadata; PyAV/libswscale uses its BT.601 fallback for those
// streams. Use that equivalent matrix directly and launch only the conversion.
__device__ __forceinline__ uint8_t clamp_u8(float value) {
    value = value < 0.0f ? 0.0f : value;
    value = value > 255.0f ? 255.0f : value;
    return static_cast<uint8_t>(value);
}

__global__ void nv12_bt601_to_rgb_kernel(
    const uint8_t* source,
    uint32_t source_pitch,
    uint32_t source_vstride,
    uint8_t* destination,
    uint32_t destination_pitch,
    uint32_t width,
    uint32_t height
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const uint8_t* luma = source + static_cast<uint64_t>(y) * source_pitch;
    const uint8_t* chroma = source +
        static_cast<uint64_t>(source_vstride + y / 2U) * source_pitch;
    const float fy = static_cast<float>(static_cast<int>(luma[x]) - 16);
    const float fu = static_cast<float>(static_cast<int>(chroma[x & ~1U]) - 128);
    const float fv = static_cast<float>(static_cast<int>(chroma[(x & ~1U) + 1U]) - 128);

    // Same coefficients produced by rocDecode's ColorSpaceStandard_BT601
    // matrix: 255/(235-16), with the standard BT.601 chroma multipliers.
    constexpr float scale = 255.0f / 219.0f;
    constexpr float red_v = scale * ((1.0f - 0.2990f) / 0.5f);
    constexpr float green_u =
        scale * (-0.1140f * (1.0f - 0.1140f) / 0.5f /
                 (1.0f - 0.1140f - 0.2990f));
    constexpr float green_v =
        scale * (-0.2990f * (1.0f - 0.2990f) / 0.5f /
                 (1.0f - 0.1140f - 0.2990f));
    constexpr float blue_u = scale * ((1.0f - 0.1140f) / 0.5f);
    const float scaled_y = scale * fy;
    uint8_t* output = destination +
        (static_cast<uint64_t>(y) * destination_pitch + x) * 3U;
    output[0] = clamp_u8(scaled_y + red_v * fv);
    output[1] = clamp_u8(scaled_y + green_u * fu + green_v * fv);
    output[2] = clamp_u8(scaled_y + blue_u * fu);
}

void launch_nv12_bt601_to_rgb(
    const uint8_t* source,
    const OutputSurfaceInfo& surface,
    uint8_t* destination,
    uint32_t destination_pitch,
    hipStream_t stream
) {
    const dim3 block(16, 16);
    const dim3 grid(
        (surface.output_width + block.x - 1U) / block.x,
        (surface.output_height + block.y - 1U) / block.y
    );
    hipLaunchKernelGGL(
        nv12_bt601_to_rgb_kernel,
        grid,
        block,
        0,
        stream,
        source,
        surface.output_pitch,
        surface.output_vstride,
        destination,
        destination_pitch,
        surface.output_width,
        surface.output_height
    );
}

// RPP's HIP implementation reads both ROI and mirror metadata from the device.
// The caller supplies one exact sampled ROI per clip; expand it over frames on
// RPP's stream so its in-place XYWH-to-LTRB conversion sees completed metadata.
__global__ void expand_compact_rpp_metadata_kernel(
    const RpptROI* clip_rois,
    const Rpp32u* clip_mirrors,
    RpptROIPtr frame_rois,
    Rpp32u* frame_mirrors,
    int first_frame,
    int frame_count,
    int frames_per_clip
) {
    const int frame = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (frame >= frame_count) {
        return;
    }
    const int clip = (first_frame + frame) / frames_per_clip;
    frame_rois[frame] = clip_rois[clip];
    frame_mirrors[frame] = clip_mirrors[clip];
}

struct DecoderWorker {
    explicit DecoderWorker(int device) : device_id(device) {}

    ~DecoderWorker() {
        hipSetDevice(device_id);
        {
            std::lock_guard<std::mutex> guard(decoder_lifecycle_mutex);
            decoder.reset();
        }
        if (color_stream != nullptr) {
            hipStreamDestroy(color_stream);
        }
    }

    void ensure_decoder() {
        if (decoder != nullptr) {
            return;
        }
        check_hip(hipSetDevice(device_id), "hipSetDevice(decoder create)");
        {
            std::lock_guard<std::mutex> guard(decoder_lifecycle_mutex);
            decoder = std::make_unique<RocVideoDecoder>(
                device_id,
                OUT_SURFACE_MEM_DEV_INTERNAL,
                rocDecVideoCodec_AVC,
                false,
                nullptr,
                false,
                0,
                kPersistentDecoderWidth,
                kPersistentDecoderHeight
            );
        }
        surface_info = nullptr;
    }

    void ensure_color_stream() {
        if (color_stream != nullptr) {
            return;
        }
        check_hip(hipSetDevice(device_id), "hipSetDevice(color stream create)");
        check_hip(
            hipStreamCreateWithFlags(&color_stream, hipStreamNonBlocking),
            "hipStreamCreateWithFlags(color)"
        );
    }

    void reset_decoder() noexcept {
        try {
            hipSetDevice(device_id);
            {
                std::lock_guard<std::mutex> guard(decoder_lifecycle_mutex);
                decoder.reset();
            }
            surface_info = nullptr;
            stream_width = 0;
            stream_height = 0;
        } catch (...) {
        }
    }

    int device_id;
    hipStream_t color_stream = nullptr;
    std::unique_ptr<RocVideoDecoder> decoder;
    OutputSurfaceInfo* surface_info = nullptr;
    uint32_t stream_width = 0;
    uint32_t stream_height = 0;
    bool fence_color_frames = false;
};

struct Pipeline {
    Pipeline(int device, int frame_capacity, int clip_capacity, int worker_count)
        : owner_pid(getpid()),
          device_id(device),
          max_frames(frame_capacity),
          max_clips(clip_capacity),
          decode_workers(worker_count) {
        if (max_frames <= 0 || max_clips <= 0 || decode_workers <= 0) {
            throw std::invalid_argument(
                "frame capacity, clip capacity, and decoder workers must be positive"
            );
        }
        if (decode_workers > max_clips) {
            decode_workers = max_clips;
        }

        check_hip(hipSetDevice(device_id), "hipSetDevice(pipeline create)");
        workers.reserve(static_cast<size_t>(decode_workers));
        for (int index = 0; index < decode_workers; ++index) {
            workers.emplace_back(std::make_unique<DecoderWorker>(device_id));
        }

        check_hip(
            hipStreamCreateWithFlags(&rpp_stream, hipStreamNonBlocking),
            "hipStreamCreateWithFlags(RPP)"
        );
        check_rpp(
            rppCreate(
                &rpp_handle,
                static_cast<size_t>(max_frames),
                0,
                reinterpret_cast<void*>(rpp_stream),
                RPP_HIP_BACKEND
            ),
            "rppCreate"
        );
        check_hip(
            hipHostMalloc(
                reinterpret_cast<void**>(&host_rois),
                sizeof(RpptROI) * static_cast<size_t>(max_frames),
                hipHostMallocDefault
            ),
            "hipHostMalloc(host_rois)"
        );
        check_hip(
            hipHostMalloc(
                reinterpret_cast<void**>(&dst_sizes),
                sizeof(RpptImagePatch) * static_cast<size_t>(max_frames),
                hipHostMallocDefault
            ),
            "hipHostMalloc(dst_sizes)"
        );
        check_hip(
            hipHostMalloc(
                reinterpret_cast<void**>(&mirrors),
                sizeof(Rpp32u) * static_cast<size_t>(max_frames),
                hipHostMallocDefault
            ),
            "hipHostMalloc(mirrors)"
        );
        check_hip(
            hipMalloc(
                reinterpret_cast<void**>(&device_rois),
                sizeof(RpptROI) * static_cast<size_t>(max_frames)
            ),
            "hipMalloc(device_rois)"
        );
    }

    ~Pipeline() {
        hipSetDevice(device_id);
        workers.clear();
        if (rpp_stream != nullptr) {
            hipStreamSynchronize(rpp_stream);
        }
        if (device_rois != nullptr) {
            hipFree(device_rois);
        }
        if (device_compact_rois != nullptr) {
            hipFree(device_compact_rois);
        }
        if (device_compact_mirrors != nullptr) {
            hipFree(device_compact_mirrors);
        }
        if (device_frame_mirrors != nullptr) {
            hipFree(device_frame_mirrors);
        }
        if (host_rois != nullptr) {
            hipHostFree(host_rois);
        }
        if (dst_sizes != nullptr) {
            hipHostFree(dst_sizes);
        }
        if (mirrors != nullptr) {
            hipHostFree(mirrors);
        }
        if (rpp_handle != nullptr) {
            rppDestroy(rpp_handle, RPP_HIP_BACKEND);
        }
        if (rpp_stream != nullptr) {
            hipStreamDestroy(rpp_stream);
        }
    }

    void set_error(const std::string& message) {
        last_error = message;
    }

    void require_owner(const char* operation) const {
        const pid_t current_pid = getpid();
        if (current_pid != owner_pid) {
            std::ostringstream message;
            message << "rocDecode/RPP pipeline process ownership violation during "
                    << operation << ": owner pid=" << owner_pid
                    << ", current pid=" << current_pid;
            throw std::runtime_error(message.str());
        }
    }

    void bind_device(const char* operation) const {
        require_owner(operation);
        check_hip(hipSetDevice(device_id), operation);
        int current_device = -1;
        check_hip(hipGetDevice(&current_device), "hipGetDevice");
        if (current_device != device_id) {
            std::ostringstream message;
            message << "HIP device binding mismatch during " << operation
                    << ": expected " << device_id << ", got " << current_device;
            throw std::runtime_error(message.str());
        }
    }

    void ensure_compact_buffers() {
        // Leave the established per-frame ABI's allocation and startup path
        // unchanged. These small buffers exist only for the opt-in compact ABI.
        if (device_compact_rois == nullptr) {
            check_hip(
                hipMalloc(
                    reinterpret_cast<void**>(&device_compact_rois),
                    sizeof(RpptROI) * static_cast<size_t>(max_clips)
                ),
                "hipMalloc(device_compact_rois)"
            );
        }
        if (device_compact_mirrors == nullptr) {
            check_hip(
                hipMalloc(
                    reinterpret_cast<void**>(&device_compact_mirrors),
                    sizeof(Rpp32u) * static_cast<size_t>(max_clips)
                ),
                "hipMalloc(device_compact_mirrors)"
            );
        }
        if (device_frame_mirrors == nullptr) {
            check_hip(
                hipMalloc(
                    reinterpret_cast<void**>(&device_frame_mirrors),
                    sizeof(Rpp32u) * static_cast<size_t>(max_frames)
                ),
                "hipMalloc(device_frame_mirrors)"
            );
        }
    }

    pid_t owner_pid;
    int device_id;
    int max_frames;
    int max_clips;
    int decode_workers;
    uint64_t decode_calls = 0;
    int active_frames = 0;
    int active_clips = 0;
    int active_frames_per_clip = 0;
    uint32_t source_width = 0;
    uint32_t source_height = 0;
    int squash_filter = 0;  // 0 untested, 1 TRIANGULAR, 2 BILINEAR
    std::string last_error;

    std::vector<std::unique_ptr<DecoderWorker>> workers;
    hipStream_t rpp_stream = nullptr;
    rppHandle_t rpp_handle = nullptr;
    RpptROI* host_rois = nullptr;
    RpptROIPtr device_rois = nullptr;
    RpptROIPtr device_compact_rois = nullptr;
    Rpp32u* device_compact_mirrors = nullptr;
    Rpp32u* device_frame_mirrors = nullptr;
    RpptImagePatch* dst_sizes = nullptr;
    Rpp32u* mirrors = nullptr;
};

template <typename Function>
int guarded(Pipeline* pipeline, Function&& function) {
    if (pipeline == nullptr) {
        global_error = "null pipeline handle";
        return -1;
    }
    try {
        pipeline->bind_device("native pipeline operation");
        pipeline->last_error.clear();
        function();
        return 0;
    } catch (const std::exception& error) {
        pipeline->set_error(error.what());
        return -1;
    } catch (...) {
        pipeline->set_error("unknown native exception");
        return -1;
    }
}

void validate_packet_layout(
    const uint8_t* const* packets,
    const size_t* packet_sizes,
    const int64_t* packet_pts,
    int packet_count,
    const int32_t* clip_packet_offsets,
    int clips
) {
    if (packets == nullptr || packet_sizes == nullptr || packet_pts == nullptr ||
        clip_packet_offsets == nullptr) {
        throw std::invalid_argument("decode received a null packet array");
    }
    if (packet_count <= 0) {
        throw std::invalid_argument("decode requires at least one packet");
    }
    if (clip_packet_offsets[0] != 0 || clip_packet_offsets[clips] != packet_count) {
        throw std::invalid_argument("clip packet offsets do not span packet array");
    }
    for (int clip = 0; clip < clips; ++clip) {
        const int begin = clip_packet_offsets[clip];
        const int end = clip_packet_offsets[clip + 1];
        if (begin < 0 || end <= begin || end > packet_count) {
            std::ostringstream message;
            message << "invalid packet range [" << begin << ", " << end
                    << ") for clip " << clip;
            throw std::invalid_argument(message.str());
        }
    }
    for (int packet = 0; packet < packet_count; ++packet) {
        if (packets[packet] == nullptr || packet_sizes[packet] == 0) {
            std::ostringstream message;
            message << "empty packet at index " << packet;
            throw std::invalid_argument(message.str());
        }
    }
}

void decode_one_clip(
    DecoderWorker& worker,
    int clip,
    const uint8_t* const* packets,
    const size_t* packet_sizes,
    const int64_t* packet_pts,
    int packet_begin,
    int packet_end,
    const int64_t* targets,
    int frames,
    uint8_t* destination,
    uint32_t width,
    uint32_t height,
    uint32_t canvas_width,
    uint32_t canvas_height
) {
    check_hip(hipSetDevice(worker.device_id), "hipSetDevice(decode worker)");
    // Create the conversion stream lazily on the actual decoder worker thread.
    // HIP device selection is thread-local, and these workers are constructed
    // by the rank main thread but used by short-lived std::threads.
    worker.ensure_color_stream();
    if (width > kPersistentDecoderWidth ||
        height > kPersistentDecoderHeight) {
        std::ostringstream message;
        message << "clip " << clip << " dimensions " << width << "x" << height
                << " exceed persistent decoder extent "
                << kPersistentDecoderWidth << "x" << kPersistentDecoderHeight;
        throw std::runtime_error(message.str());
    }
    const bool reuse_decoder = worker.decoder != nullptr;
    worker.ensure_decoder();
    // Every item is an independent MP4 bitstream.  Reset parser state between
    // clips, but retain the fixed VA decoder and its HIP-imported surfaces.
    if (reuse_decoder) {
        worker.decoder->ResetParser();
    }
    worker.stream_width = width;
    worker.stream_height = height;
    size_t target_index = 0;
    const uint64_t image_stride =
        static_cast<uint64_t>(canvas_width) * canvas_height *
        static_cast<uint64_t>(3);

    bool color_pending = false;
    auto consume = [&](int available) {
        for (int index = 0; index < available; ++index) {
            int64_t frame_pts = 0;
            uint8_t* frame = worker.decoder->GetFrame(&frame_pts);
            if (frame == nullptr) {
                throw std::runtime_error("rocDecode returned a null display frame");
            }
            if (!worker.decoder->GetOutputSurfaceInfo(&worker.surface_info)) {
                throw std::runtime_error("failed to query rocDecode output surface");
            }
            if (worker.surface_info == nullptr ||
                worker.surface_info->surface_format != rocDecVideoSurfaceFormat_NV12 ||
                worker.surface_info->bit_depth != 8 ||
                worker.surface_info->output_width != width ||
                worker.surface_info->output_height != height) {
                std::ostringstream message;
                message << "unexpected rocDecode surface for clip " << clip;
                if (worker.surface_info != nullptr) {
                    message << ": " << worker.surface_info->output_width << "x"
                            << worker.surface_info->output_height << " format="
                            << static_cast<int>(worker.surface_info->surface_format)
                            << " bit_depth=" << worker.surface_info->bit_depth;
                }
                throw std::runtime_error(message.str());
            }

            while (target_index < static_cast<size_t>(frames) &&
                   frame_pts > targets[target_index]) {
                std::ostringstream message;
                message << "rocDecode skipped target PTS " << targets[target_index]
                        << " before output PTS " << frame_pts << " in clip " << clip;
                throw std::runtime_error(message.str());
            }
            if (target_index < static_cast<size_t>(frames) &&
                frame_pts == targets[target_index]) {
                uint8_t* output = destination +
                    (static_cast<uint64_t>(clip) * frames + target_index) * image_stride;
                // rocDecode/VAAPI may enter HIP internally while exporting a
                // surface. Reassert the worker device immediately before using
                // the rank-owned stream and imported pointer.
                check_hip(
                    hipSetDevice(worker.device_id),
                    "hipSetDevice(NV12-to-RGB)"
                );
                launch_nv12_bt601_to_rgb(
                    frame,
                    *worker.surface_info,
                    output,
                    canvas_width,
                    worker.color_stream
                );
                check_hip(hipGetLastError(), "NV12-to-RGB kernel launch");
                color_pending = true;
                ++target_index;
            }
            if (worker.fence_color_frames && color_pending) {
                // Internal NV12 surfaces may be reused by a later DecodeFrame
                // while our nonblocking conversion kernel is still queued.
                // The matched path must finish reading before decoding again.
                check_hip(hipStreamSynchronize(worker.color_stream),
                          "hipStreamSynchronize(color frame)");
                color_pending = false;
            }
            if (!worker.decoder->ReleaseFrame(frame_pts)) {
                throw std::runtime_error("failed to release rocDecode display frame");
            }
        }
    };

    try {
        for (int packet = packet_begin; packet < packet_end; ++packet) {
            const int flags = packet == packet_begin ? ROCDEC_PKT_DISCONTINUITY : 0;
            consume(worker.decoder->DecodeFrame(
                packets[packet], packet_sizes[packet], flags, packet_pts[packet]
            ));
        }
        consume(worker.decoder->DecodeFrame(nullptr, 0, 0, 0));
        if (color_pending) {
            check_hip(
                hipStreamSynchronize(worker.color_stream),
                "hipStreamSynchronize(color clip)"
            );
            color_pending = false;
        }
        if (target_index != static_cast<size_t>(frames)) {
            std::ostringstream message;
            message << "rocDecode produced " << target_index << "/" << frames
                    << " requested frames for clip " << clip;
            throw std::runtime_error(message.str());
        }
    } catch (...) {
        if (color_pending) {
            hipStreamSynchronize(worker.color_stream);
        }
        throw;
    }
}

}  // namespace

extern "C" {

void* jepa_rocdecode_rpp_create(
    int device_id,
    int max_frames,
    int max_clips,
    int decode_workers
) {
    try {
        global_error.clear();
        return new Pipeline(device_id, max_frames, max_clips, decode_workers);
    } catch (const std::exception& error) {
        global_error = error.what();
        return nullptr;
    } catch (...) {
        global_error = "unknown native exception during pipeline creation";
        return nullptr;
    }
}

int jepa_rocdecode_rpp_destroy(void* opaque) {
    Pipeline* pipeline = static_cast<Pipeline*>(opaque);
    if (pipeline == nullptr) {
        return 0;
    }
    try {
        pipeline->bind_device("pipeline destruction");
        delete pipeline;
        return 0;
    } catch (const std::exception& error) {
        pipeline->set_error(error.what());
        global_error = error.what();
        return -1;
    } catch (...) {
        pipeline->set_error("unknown native exception during pipeline destruction");
        global_error = "unknown native exception during pipeline destruction";
        return -1;
    }
}

const char* jepa_rocdecode_rpp_error(void* opaque) {
    Pipeline* pipeline = static_cast<Pipeline*>(opaque);
    return pipeline == nullptr ? global_error.c_str() : pipeline->last_error.c_str();
}

int jepa_rocdecode_rpp_set_color_fence(void* opaque, int enabled) {
    Pipeline* pipeline = static_cast<Pipeline*>(opaque);
    return guarded(pipeline, [&] {
        for (auto& worker : pipeline->workers) {
            worker->fence_color_frames = enabled != 0;
        }
    });
}

int jepa_rocdecode_rpp_decode(
    void* opaque,
    const uint8_t* const* packets,
    const size_t* packet_sizes,
    const int64_t* packet_pts,
    int packet_count,
    const int32_t* clip_packet_offsets,
    const int64_t* target_pts,
    int clips,
    int frames,
    uint8_t* destination,
    const uint32_t* widths,
    const uint32_t* heights,
    uint32_t canvas_width,
    uint32_t canvas_height
) {
    Pipeline* pipeline = static_cast<Pipeline*>(opaque);
    return guarded(pipeline, [&] {
        if (target_pts == nullptr || destination == nullptr || widths == nullptr ||
            heights == nullptr) {
            throw std::invalid_argument("decode received a null target/destination");
        }
        if (clips <= 0 || clips > pipeline->max_clips || frames <= 0 ||
            static_cast<int64_t>(clips) * frames > pipeline->max_frames) {
            throw std::invalid_argument("decode clip/frame geometry exceeds capacity");
        }
        if (canvas_width == 0 || canvas_height == 0 ||
            (canvas_width & 1U) != 0 || (canvas_height & 1U) != 0) {
            throw std::invalid_argument("decode canvas dimensions must be positive/even");
        }
        validate_packet_layout(
            packets,
            packet_sizes,
            packet_pts,
            packet_count,
            clip_packet_offsets,
            clips
        );
        for (int clip = 0; clip < clips; ++clip) {
            if (widths[clip] == 0 || heights[clip] == 0 ||
                (widths[clip] & 1U) != 0 || (heights[clip] & 1U) != 0 ||
                widths[clip] > canvas_width || heights[clip] > canvas_height) {
                throw std::invalid_argument(
                    "per-clip decode dimensions must be positive, even, and fit the canvas"
                );
            }
            const int64_t* clip_targets = target_pts + static_cast<int64_t>(clip) * frames;
            for (int frame = 1; frame < frames; ++frame) {
                if (clip_targets[frame] <= clip_targets[frame - 1]) {
                    throw std::invalid_argument("target PTS values must increase per clip");
                }
            }
        }

        check_hip(hipSetDevice(pipeline->device_id), "hipSetDevice(decode)");
        // Group equal geometries so each persistent worker crosses as few
        // independent-stream reconfiguration boundaries as possible.
        std::vector<int> work_order(static_cast<size_t>(clips));
        for (int clip = 0; clip < clips; ++clip) {
            work_order[static_cast<size_t>(clip)] = clip;
        }
        std::stable_sort(
            work_order.begin(),
            work_order.end(),
            [&](int left, int right) {
                if (widths[left] != widths[right]) {
                    return widths[left] < widths[right];
                }
                return heights[left] < heights[right];
            }
        );
        std::atomic<bool> failed{false};
        std::mutex failure_mutex;
        std::string failure;
        const int thread_count = std::min(pipeline->decode_workers, clips);
        // Each pipeline slot sees every other training batch. Alternate the
        // direction of its per-worker geometry range so a worker begins near
        // the geometry where it ended on its preceding call. This preserves
        // the same partition/load while avoiding one needless reconfigure per
        // worker at most batch boundaries.
        const bool reverse_geometry_order = (pipeline->decode_calls++ & 1U) != 0U;
        // Do not feed the sorted list through one atomic cursor.  With mixed
        // geometries that makes every worker round-robin through nearly every
        // resolution group, multiplying expensive rocDecode reconfigurations
        // by the worker count.  Give each worker one contiguous geometry range
        // instead.  Pixel-weighted boundaries retain load balance for extreme
        // aspect ratios while each exact geometry reaches at most two workers.
        std::vector<uint64_t> cumulative_pixels(static_cast<size_t>(clips) + 1U, 0U);
        for (int job = 0; job < clips; ++job) {
            const int clip = work_order[static_cast<size_t>(job)];
            cumulative_pixels[static_cast<size_t>(job) + 1U] =
                cumulative_pixels[static_cast<size_t>(job)] +
                static_cast<uint64_t>(widths[clip]) * heights[clip];
        }
        std::vector<int> worker_boundaries(
            static_cast<size_t>(thread_count) + 1U,
            0
        );
        worker_boundaries[static_cast<size_t>(thread_count)] = clips;
        const uint64_t total_pixels = cumulative_pixels.back();
        for (int worker_index = 1; worker_index < thread_count; ++worker_index) {
            const uint64_t target =
                (total_pixels * static_cast<uint64_t>(worker_index)) /
                static_cast<uint64_t>(thread_count);
            const auto candidate = std::lower_bound(
                cumulative_pixels.begin(), cumulative_pixels.end(), target
            );
            int boundary = static_cast<int>(
                std::distance(cumulative_pixels.begin(), candidate)
            );
            const int minimum =
                worker_boundaries[static_cast<size_t>(worker_index) - 1U] + 1;
            const int maximum = clips - (thread_count - worker_index);
            boundary = std::max(minimum, std::min(boundary, maximum));
            worker_boundaries[static_cast<size_t>(worker_index)] = boundary;
        }
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(thread_count));

        for (int worker_index = 0; worker_index < thread_count; ++worker_index) {
            threads.emplace_back([&, worker_index] {
                DecoderWorker& worker = *pipeline->workers[worker_index];
                try {
                    check_hip(
                        hipSetDevice(pipeline->device_id),
                        "hipSetDevice(decode thread)"
                    );
                    const int begin =
                        worker_boundaries[static_cast<size_t>(worker_index)];
                    const int end =
                        worker_boundaries[static_cast<size_t>(worker_index) + 1U];
                    int job = reverse_geometry_order ? end - 1 : begin;
                    const int step = reverse_geometry_order ? -1 : 1;
                    while (job >= begin && job < end &&
                           !failed.load(std::memory_order_relaxed)) {
                        const int clip = work_order[static_cast<size_t>(job)];
                        decode_one_clip(
                            worker,
                            clip,
                            packets,
                            packet_sizes,
                            packet_pts,
                            clip_packet_offsets[clip],
                            clip_packet_offsets[clip + 1],
                            target_pts + static_cast<int64_t>(clip) * frames,
                            frames,
                            destination,
                            widths[clip],
                            heights[clip],
                            canvas_width,
                            canvas_height
                        );
                        job += step;
                    }
                } catch (const std::exception& error) {
                    worker.reset_decoder();
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> guard(failure_mutex);
                    if (failure.empty()) {
                        failure = error.what();
                    }
                } catch (...) {
                    worker.reset_decoder();
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> guard(failure_mutex);
                    if (failure.empty()) {
                        failure = "unknown decoder worker exception";
                    }
                }
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
        if (failed.load()) {
            throw std::runtime_error(failure);
        }
        pipeline->active_frames = clips * frames;
        pipeline->active_clips = clips;
        pipeline->active_frames_per_clip = frames;
        pipeline->source_width = canvas_width;
        pipeline->source_height = canvas_height;
    });
}

// Opt-in first stage. Preserve each frame's valid decoded region, then squash
// it to a square NHWC uint8 intermediate before the existing crop entrypoints.
int jepa_rocdecode_rpp_squash(
    void* opaque, const uint8_t* source, uint8_t* destination,
    const uint32_t* widths, const uint32_t* heights, uint32_t frame_size
) {
    Pipeline* pipeline = static_cast<Pipeline*>(opaque);
    return guarded(pipeline, [&] {
        if (!source || !destination || !widths || !heights || frame_size == 0 ||
            pipeline->active_frames <= 0 || pipeline->active_frames_per_clip <= 0) {
            throw std::invalid_argument("invalid squash input or decode not complete");
        }
        check_hip(hipSetDevice(pipeline->device_id), "hipSetDevice(squash)");
        const int count = pipeline->active_frames;
        for (int frame = 0; frame < count; ++frame) {
            const int clip = frame / pipeline->active_frames_per_clip;
            if (widths[clip] == 0 || heights[clip] == 0 ||
                widths[clip] > pipeline->source_width || heights[clip] > pipeline->source_height) {
                throw std::invalid_argument("squash valid region exceeds decoded canvas");
            }
            pipeline->host_rois[frame].xywhROI.xy.x = 0;
            pipeline->host_rois[frame].xywhROI.xy.y = 0;
            pipeline->host_rois[frame].xywhROI.roiWidth = widths[clip];
            pipeline->host_rois[frame].xywhROI.roiHeight = heights[clip];
            pipeline->dst_sizes[frame].width = frame_size;
            pipeline->dst_sizes[frame].height = frame_size;
        }
        RpptDesc src{};
        src.numDims = 4; src.offsetInBytes = 0; src.dataType = U8;
        src.c = 3; src.h = pipeline->source_height; src.w = pipeline->source_width;
        src.layout = NHWC;
        src.strides.nStride = checked_u32(static_cast<uint64_t>(src.h)*src.w*3U, "squash source stride");
        src.strides.hStride = checked_u32(static_cast<uint64_t>(src.w)*3U, "squash source row stride");
        src.strides.wStride = 3; src.strides.cStride = 1;
        RpptDesc dst = src;
        dst.h = frame_size; dst.w = frame_size;
        dst.strides.nStride = checked_u32(static_cast<uint64_t>(frame_size)*frame_size*3U, "squash destination stride");
        dst.strides.hStride = frame_size*3U;

        auto interpolation = BILINEAR;
#if defined(JEPA_RPP_HAS_TRIANGULAR) && JEPA_RPP_HAS_TRIANGULAR
        if (pipeline->squash_filter != 2) interpolation = TRIANGULAR;
#endif
        // RPP's resize kernels multiply frame index by nStride in uint32.
        // A mixed-resolution 2048-frame canvas can exceed 4 GiB. Offset the
        // base pointers in size_t here and keep each kernel's span in range.
        const uint64_t max_stride = std::max(src.strides.nStride, dst.strides.nStride);
        const int chunk_frames = static_cast<int>(std::min<uint64_t>(
            2048, std::numeric_limits<uint32_t>::max() / max_stride));
        if (chunk_frames < 1) throw std::invalid_argument("RPP frame exceeds uint32 span");
        for (int first = 0; first < count; first += chunk_frames) {
            const int chunk = std::min(chunk_frames, count-first);
            src.n = dst.n = static_cast<uint32_t>(chunk);
            check_rpp(rppSetBatchSize(pipeline->rpp_handle, static_cast<size_t>(chunk)), "rppSetBatchSize(squash)");
            auto resize = [&] {
                // RPP may rewrite ROI metadata, so restore it on every attempt.
                check_hip(hipMemcpyAsync(pipeline->device_rois, pipeline->host_rois+first,
                    sizeof(RpptROI)*chunk, hipMemcpyHostToDevice, pipeline->rpp_stream), "squash ROIs");
                return rppt_resize_gpu(const_cast<uint8_t*>(source)+static_cast<size_t>(first)*src.strides.nStride,
                    &src, destination+static_cast<size_t>(first)*dst.strides.nStride, &dst,
                    pipeline->dst_sizes+first, interpolation, pipeline->device_rois, XYWH, pipeline->rpp_handle);
            };
            int status = resize();
            if (status != 0 && interpolation != BILINEAR && first == 0) {
                interpolation = BILINEAR;
                status = resize();
            }
            check_rpp(status, "rppt_resize_gpu(squash)");
            check_hip(hipGetLastError(), "squash RPP kernel launch");
            check_hip(hipStreamSynchronize(pipeline->rpp_stream), "squash RPP synchronize");
        }
        pipeline->squash_filter = interpolation == BILINEAR ? 2 : 1;
        pipeline->source_width = pipeline->source_height = frame_size;
    });
}

int jepa_rocdecode_rpp_squash_filter(void* opaque) {
    return opaque ? static_cast<Pipeline*>(opaque)->squash_filter : 0;
}

int jepa_rocdecode_rpp_resize_crop_mirror(
    void* opaque,
    const uint8_t* source,
    uint8_t* destination,
    uint32_t destination_width,
    uint32_t destination_height,
    const int32_t* xywh,
    const uint32_t* mirror_flags
) {
    Pipeline* pipeline = static_cast<Pipeline*>(opaque);
    return guarded(pipeline, [&] {
        if (source == nullptr || destination == nullptr || xywh == nullptr ||
            mirror_flags == nullptr) {
            throw std::invalid_argument("RPP received a null pointer");
        }
        const int count = pipeline->active_frames;
        if (count <= 0 || pipeline->source_width == 0 ||
            pipeline->source_height == 0) {
            throw std::runtime_error("RPP called before a successful decode");
        }
        if (destination_width == 0 || destination_height == 0) {
            throw std::invalid_argument("RPP destination dimensions must be positive");
        }

        check_hip(hipSetDevice(pipeline->device_id), "hipSetDevice(RPP)");
        for (int index = 0; index < count; ++index) {
            const int32_t x = xywh[index * 4 + 0];
            const int32_t y = xywh[index * 4 + 1];
            const int32_t width = xywh[index * 4 + 2];
            const int32_t height = xywh[index * 4 + 3];
            if (x < 0 || y < 0 || width <= 0 || height <= 0 ||
                static_cast<uint64_t>(x) + width > pipeline->source_width ||
                static_cast<uint64_t>(y) + height > pipeline->source_height) {
                std::ostringstream message;
                message << "invalid RPP ROI (" << x << "," << y << ","
                        << width << "," << height << ") for "
                        << pipeline->source_width << "x" << pipeline->source_height
                        << " at frame " << index;
                throw std::invalid_argument(message.str());
            }
            pipeline->host_rois[index].xywhROI.xy.x = x;
            pipeline->host_rois[index].xywhROI.xy.y = y;
            pipeline->host_rois[index].xywhROI.roiWidth = width;
            pipeline->host_rois[index].xywhROI.roiHeight = height;
            pipeline->dst_sizes[index].width = destination_width;
            pipeline->dst_sizes[index].height = destination_height;
            pipeline->mirrors[index] = mirror_flags[index] ? 1U : 0U;
        }

        RpptDesc source_desc{};
        source_desc.numDims = 4;
        source_desc.offsetInBytes = 0;
        source_desc.dataType = U8;
        source_desc.n = static_cast<uint32_t>(count);
        source_desc.c = 3;
        source_desc.h = pipeline->source_height;
        source_desc.w = pipeline->source_width;
        source_desc.layout = NHWC;
        source_desc.strides.nStride = checked_u32(
            static_cast<uint64_t>(pipeline->source_height) *
                pipeline->source_width * 3U,
            "source nStride"
        );
        source_desc.strides.cStride = 1;
        source_desc.strides.hStride = checked_u32(
            static_cast<uint64_t>(pipeline->source_width) * 3U,
            "source hStride"
        );
        source_desc.strides.wStride = 3;

        RpptDesc destination_desc{};
        destination_desc.numDims = 4;
        destination_desc.offsetInBytes = 0;
        destination_desc.dataType = U8;
        destination_desc.n = static_cast<uint32_t>(count);
        destination_desc.c = 3;
        destination_desc.h = destination_height;
        destination_desc.w = destination_width;
        destination_desc.layout = NCHW;
        destination_desc.strides.nStride = checked_u32(
            static_cast<uint64_t>(3U) * destination_height * destination_width,
            "destination nStride"
        );
        destination_desc.strides.cStride = checked_u32(
            static_cast<uint64_t>(destination_height) * destination_width,
            "destination cStride"
        );
        destination_desc.strides.hStride = destination_width;
        destination_desc.strides.wStride = 1;

        // RPP produces severely corrupted crops for a heterogeneous 4096-frame
        // call although the identical frames/ROIs are correct at <=2048. Keep
        // the contiguous tensor layout and split only the RPP launch. The ROI
        // and destination metadata are reused after each stream sync.
        constexpr int kRppChunkFrames = 2048;
        for (int first = 0; first < count; first += kRppChunkFrames) {
            const int chunk = std::min(kRppChunkFrames, count - first);
            source_desc.n = static_cast<uint32_t>(chunk);
            destination_desc.n = static_cast<uint32_t>(chunk);
            check_rpp(
                rppSetBatchSize(pipeline->rpp_handle, static_cast<size_t>(chunk)),
                "rppSetBatchSize"
            );
            check_hip(
                hipMemcpyAsync(
                    pipeline->device_rois,
                    pipeline->host_rois + first,
                    sizeof(RpptROI) * static_cast<size_t>(chunk),
                    hipMemcpyHostToDevice,
                    pipeline->rpp_stream
                ),
                "hipMemcpyAsync(ROIs)"
            );
            check_rpp(
                rppt_resize_crop_mirror_gpu(
                    const_cast<uint8_t*>(source) +
                        static_cast<size_t>(first) * source_desc.strides.nStride,
                    &source_desc,
                    destination +
                        static_cast<size_t>(first) * destination_desc.strides.nStride,
                    &destination_desc,
                    pipeline->dst_sizes + first,
                    BILINEAR,
                    pipeline->mirrors + first,
                    pipeline->device_rois,
                    XYWH,
                    pipeline->rpp_handle
                ),
                "rppt_resize_crop_mirror_gpu"
            );
            check_hip(hipGetLastError(), "RPP kernel launch");
            check_hip(
                hipStreamSynchronize(pipeline->rpp_stream),
                "hipStreamSynchronize(RPP)"
            );
        }
    });
}

int jepa_rocdecode_rpp_resize_crop_mirror_compact(
    void* opaque,
    const uint8_t* source,
    uint8_t* destination,
    uint32_t destination_width,
    uint32_t destination_height,
    const int32_t* clip_xywh,
    const uint32_t* clip_mirror,
    int frames_per_clip
) {
    Pipeline* pipeline = static_cast<Pipeline*>(opaque);
    return guarded(pipeline, [&] {
        if (source == nullptr || destination == nullptr || clip_xywh == nullptr ||
            clip_mirror == nullptr) {
            throw std::invalid_argument("compact RPP received a null pointer");
        }
        const int count = pipeline->active_frames;
        const int clips = pipeline->active_clips;
        if (count <= 0 || clips <= 0 || pipeline->source_width == 0 ||
            pipeline->source_height == 0) {
            throw std::runtime_error("compact RPP called before a successful decode");
        }
        if (frames_per_clip <= 0 ||
            frames_per_clip != pipeline->active_frames_per_clip ||
            static_cast<int64_t>(clips) * frames_per_clip != count) {
            throw std::invalid_argument("compact RPP frames_per_clip does not match decode");
        }
        if (destination_width == 0 || destination_height == 0) {
            throw std::invalid_argument("compact RPP destination dimensions must be positive");
        }

        check_hip(hipSetDevice(pipeline->device_id), "hipSetDevice(compact RPP)");
        pipeline->ensure_compact_buffers();
        for (int clip = 0; clip < clips; ++clip) {
            const int32_t x = clip_xywh[clip * 4 + 0];
            const int32_t y = clip_xywh[clip * 4 + 1];
            const int32_t width = clip_xywh[clip * 4 + 2];
            const int32_t height = clip_xywh[clip * 4 + 3];
            if (x < 0 || y < 0 || width <= 0 || height <= 0 ||
                static_cast<uint64_t>(x) + width > pipeline->source_width ||
                static_cast<uint64_t>(y) + height > pipeline->source_height) {
                std::ostringstream message;
                message << "invalid compact RPP ROI (" << x << "," << y << ","
                        << width << "," << height << ") for "
                        << pipeline->source_width << "x" << pipeline->source_height
                        << " at clip " << clip;
                throw std::invalid_argument(message.str());
            }
            pipeline->host_rois[clip].xywhROI.xy.x = x;
            pipeline->host_rois[clip].xywhROI.xy.y = y;
            pipeline->host_rois[clip].xywhROI.roiWidth = width;
            pipeline->host_rois[clip].xywhROI.roiHeight = height;
            pipeline->mirrors[clip] = clip_mirror[clip] ? 1U : 0U;
        }
        for (int frame = 0; frame < count; ++frame) {
            pipeline->dst_sizes[frame].width = destination_width;
            pipeline->dst_sizes[frame].height = destination_height;
        }
        check_hip(
            hipMemcpyAsync(
                pipeline->device_compact_rois,
                pipeline->host_rois,
                sizeof(RpptROI) * static_cast<size_t>(clips),
                hipMemcpyHostToDevice,
                pipeline->rpp_stream
            ),
            "hipMemcpyAsync(compact ROIs)"
        );
        check_hip(
            hipMemcpyAsync(
                pipeline->device_compact_mirrors,
                pipeline->mirrors,
                sizeof(Rpp32u) * static_cast<size_t>(clips),
                hipMemcpyHostToDevice,
                pipeline->rpp_stream
            ),
            "hipMemcpyAsync(compact mirrors)"
        );

        RpptDesc source_desc{};
        source_desc.numDims = 4;
        source_desc.offsetInBytes = 0;
        source_desc.dataType = U8;
        source_desc.c = 3;
        source_desc.h = pipeline->source_height;
        source_desc.w = pipeline->source_width;
        source_desc.layout = NHWC;
        source_desc.strides.nStride = checked_u32(
            static_cast<uint64_t>(pipeline->source_height) *
                pipeline->source_width * 3U,
            "source nStride"
        );
        source_desc.strides.cStride = 1;
        source_desc.strides.hStride = checked_u32(
            static_cast<uint64_t>(pipeline->source_width) * 3U,
            "source hStride"
        );
        source_desc.strides.wStride = 3;

        RpptDesc destination_desc{};
        destination_desc.numDims = 4;
        destination_desc.offsetInBytes = 0;
        destination_desc.dataType = U8;
        destination_desc.c = 3;
        destination_desc.h = destination_height;
        destination_desc.w = destination_width;
        destination_desc.layout = NCHW;
        destination_desc.strides.nStride = checked_u32(
            static_cast<uint64_t>(3U) * destination_height * destination_width,
            "destination nStride"
        );
        destination_desc.strides.cStride = checked_u32(
            static_cast<uint64_t>(destination_height) * destination_width,
            "destination cStride"
        );
        destination_desc.strides.hStride = destination_width;
        destination_desc.strides.wStride = 1;

        // Keep the proven <=2048-frame RPP launch limit. Each chunk sync also
        // protects the ROI buffer and RPP handle before they are reused.
        constexpr int kRppChunkFrames = 2048;
        constexpr int kExpandThreads = 256;
        for (int first = 0; first < count; first += kRppChunkFrames) {
            const int chunk = std::min(kRppChunkFrames, count - first);
            source_desc.n = static_cast<uint32_t>(chunk);
            destination_desc.n = static_cast<uint32_t>(chunk);
            check_rpp(
                rppSetBatchSize(pipeline->rpp_handle, static_cast<size_t>(chunk)),
                "rppSetBatchSize(compact)"
            );
            hipLaunchKernelGGL(
                expand_compact_rpp_metadata_kernel,
                dim3((chunk + kExpandThreads - 1) / kExpandThreads),
                dim3(kExpandThreads),
                0,
                pipeline->rpp_stream,
                pipeline->device_compact_rois,
                pipeline->device_compact_mirrors,
                pipeline->device_rois,
                pipeline->device_frame_mirrors,
                first,
                chunk,
                frames_per_clip
            );
            check_hip(hipGetLastError(), "compact RPP metadata kernel launch");
            check_rpp(
                rppt_resize_crop_mirror_gpu(
                    const_cast<uint8_t*>(source) +
                        static_cast<size_t>(first) * source_desc.strides.nStride,
                    &source_desc,
                    destination +
                        static_cast<size_t>(first) * destination_desc.strides.nStride,
                    &destination_desc,
                    pipeline->dst_sizes + first,
                    BILINEAR,
                    pipeline->device_frame_mirrors,
                    pipeline->device_rois,
                    XYWH,
                    pipeline->rpp_handle
                ),
                "rppt_resize_crop_mirror_gpu(compact)"
            );
            check_hip(hipGetLastError(), "compact RPP kernel launch");
            check_hip(
                hipStreamSynchronize(pipeline->rpp_stream),
                "hipStreamSynchronize(compact RPP)"
            );
        }
    });
}

int jepa_rocdecode_rpp_synchronize(void* opaque) {
    Pipeline* pipeline = static_cast<Pipeline*>(opaque);
    return guarded(pipeline, [&] {
        check_hip(hipSetDevice(pipeline->device_id), "hipSetDevice(sync)");
        check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize");
    });
}

}  // extern "C"

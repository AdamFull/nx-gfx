#pragma once

#if !defined(__OBJC__)
#error "mtl_internal.h is Objective-C++ only"
#endif

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include "core/foundation/containers/hash_map.h"
#include "core/foundation/containers/slot_map.h"
#include "core/foundation/containers/small_vector.h"
#include "core/foundation/containers/sync_slot_map.h"
#include "core/foundation/diagnostics/log.h"
#include "core/foundation/threading/sync.h"
#include "core/foundation/threading/thread.h"
#include "src/constant_buffers.h"
#include "src/metal/mtl_device.h"

#include <atomic>

namespace nx::gfx::detail {

extern const nx::log::Category log_rhi;

/// gfx::format translation. gfx::format::Unknown maps to MTLPixelFormatInvalid, as does
/// any format Metal has no equivalent for (the BC set on Apple silicon, ASTC on
/// Intel); callers must check before using the result.
[[nodiscard]] MTLPixelFormat to_mtl_format(gfx::format format) noexcept;
[[nodiscard]] gfx::format from_mtl_format(MTLPixelFormat format) noexcept;

[[nodiscard]] MTLTextureType to_mtl_texture_type(gfx::texture_dimension dimension,
                                                 u32 layers,
                                                 u32 sample_count) noexcept;
[[nodiscard]] MTLTextureUsage to_mtl_texture_usage(gfx::texture_usage_flags usage) noexcept;
[[nodiscard]] MTLStorageMode to_mtl_storage_mode(gfx::memory_usage memory,
                                                 bool transient) noexcept;
[[nodiscard]] MTLSamplerMinMagFilter to_mtl_filter(gfx::filter_mode filter) noexcept;
[[nodiscard]] MTLSamplerMipFilter to_mtl_mip_filter(gfx::filter_mode filter) noexcept;
[[nodiscard]] MTLSamplerAddressMode to_mtl_address(gfx::address_mode mode) noexcept;
[[nodiscard]] MTLCompareFunction to_mtl_compare(gfx::compare_op op) noexcept;
[[nodiscard]] MTLLoadAction to_mtl_load_action(gfx::load_op op) noexcept;
[[nodiscard]] MTLStoreAction to_mtl_store_action(gfx::store_op op) noexcept;

[[nodiscard]] NSString *to_ns_string(nx::string_view text) noexcept;

/// A bindless view of part of a texture.
struct MetalPartView {
  bool storage = false;
  gfx::texture_part part;
  id<MTLTexture> view = nil;
  u32 slot = BINDLESS_INVALID_INDEX;
};

struct MetalTexture {
  id<MTLTexture> texture = nil;
  /// One view per mip for the storage-image table; empty unless Storage. nx::vector, not
  /// small_vector: ARC cannot cast the latter's inline std::byte storage to a __strong id*. Same
  /// for every container of `id` here.
  nx::vector<id<MTLTexture>> uavs;
  nx::small_vector<u32, 12> uav_slots;
  /// Made as they are asked for; under MetalDeviceState's parts_lock.
  nx::vector<MetalPartView> parts;
  gfx::format format = gfx::format::Unknown;
  gfx::texture_dimension dimension = gfx::texture_dimension::Tex2D;
  u32 width = 0;
  u32 height = 0;
  u32 mip_levels = 1;
  u32 layers = 1;
  u32 sample_count = 1;
  gfx::texture_usage_flags usage = gfx::texture_usage::None;
  gfx::resource_state state = gfx::resource_state::Undefined;
  u32 bindless_slot = BINDLESS_INVALID_INDEX;
  bool in_bindless_heap = false;
  bool owns_texture = true;
};

struct MetalBuffer {
  id<MTLBuffer> buffer = nil;
  u64 size = 0;
  gfx::buffer_usage_flags usage = gfx::buffer_usage::None;
  void *mapped = nullptr;
  bool in_bindless_heap = false;
  bool bindless_visible = false;
};

struct MetalSampler {
  id<MTLSamplerState> sampler = nil;
  u32 bindless_slot = BINDLESS_INVALID_INDEX;
};

struct MetalHeap {
  id<MTLHeap> heap = nil;
  u64 size = 0;
};

struct MetalShader {
  id<MTLLibrary> library = nil;
  gfx::shader_reflection reflection;
};

struct MetalPipeline {
  id<MTLRenderPipelineState> render = nil;
  id<MTLComputePipelineState> compute = nil;
  id<MTLDepthStencilState> depth_stencil = nil;
  MTLPrimitiveType topology = MTLPrimitiveTypeTriangle;
  MTLCullMode cull = MTLCullModeNone;
  MTLWinding winding = MTLWindingCounterClockwise;
  MTLSize threads_per_group = {1, 1, 1};
  bool is_compute = false;
};

/// Resources an encoder is told about one by one, each once.
struct ResidentSet {
  nx::vector<id<MTLResource>> list;
  nx::hash_map<const void *, u32> place;
};

/// The bindless argument buffer: texture[], rwTexture[] and sampler[] back to
/// back, 8 bytes per entry. Texture and sampler slots are handle indices;
/// rwTexture slots come from a free list, since a texture owns one per mip.
struct BindlessHeap {
  id<MTLBuffer> argument_buffer = nil;
  /// Byte offsets of each table within the buffer, in the declaration order of
  /// BindlessTables in shaders/nxg_core.slang.
  u64 textures_offset = 0;
  u64 uint_textures_offset = 0;
  u64 rw_textures_offset = 0;
  u64 rw_uint_textures_offset = 0;
  u64 samplers_offset = 0;
  u64 null_address_offset = 0;
  /// Zeroed bytes a shader's read through a null device address lands on.
  id<MTLBuffer> null_page = nil;
  u32 max_textures = 0;
  u32 max_rw_textures = 0;
  u32 max_samplers = 0;
  /// Guards the rest, which any thread creating or destroying a resource
  /// changes while a pass names them.
  nx::mutex lock;
  nx::small_vector<u32, 64> free_rw_slots;
  u32 rw_high_water = 0;
  /// Views of part of a texture take slots from the end of the array, and
  /// handles from its start.
  nx::small_vector<u32, 64> free_part_slots;
  u32 part_high_water = 0;
  u32 texture_high_water = 0;

  // Residency: naming a resource in an argument buffer does not make it
  // reachable, so every encoder must be told. Per-resource is O(live) per pass,
  // hence heaps - one useHeaps: covers everything inside.

  nx::vector<id<MTLHeap>> heaps;
  /// Resources outside these heaps (shared or memoryless storage, an
  /// allocation they refused, or one placed in a caller's heap), named
  /// individually: those shaders only read, and those they may write.
  ResidentSet resident_read;
  ResidentSet resident_write;
  u64 heap_bytes = 0;
};

/// Everything one recording thread owns while a frame is open. Sized for one
/// context today (see MetalDeviceState::MAX_CONTEXTS) - not per-device state,
/// so encoder and bound state stay clear of whichever thread records.
struct MetalContextSlot {
  id<MTLCommandBuffer> cmd = nil;
  id<MTLRenderCommandEncoder> encoder = nil;
  id<MTLComputeCommandEncoder> compute_encoder = nil;

  /// Metal takes the index buffer on the draw call rather than from a bind, so
  /// bind_index_buffer only records what the next draw_indexed should use.
  id<MTLBuffer> index_buffer = nil;
  MTLIndexType index_type = MTLIndexTypeUInt16;
  u64 index_buffer_offset = 0;
  /// Size of one index in bytes, for turning first_index into a byte offset.
  u32 index_stride = 2;

  /// Shadow copy of the push block. Metal's setBytes replaces the whole
  /// binding, so a partial push_constants() call has to re-send the rest.
  alignas(16) u8 push_constants[PUSH_CONSTANT_SIZE] = {};
  MTLPrimitiveType bound_topology = MTLPrimitiveTypeTriangle;
  MTLSize bound_threads_per_group = {1, 1, 1};
  bool has_bound_pipeline = false;

  /// A fence may only be waited on after it has been updated in the *same*
  /// command buffer, so this resets with each new one.
  bool fence_written = false;
  /// Set while the slot holds a command buffer that end_frame must commit.
  bool in_use = false;
  /// The last upload batch this command buffer waits for.
  u64 uploads_waited = 0;
};

/// Much smaller than the Vulkan uploader because uploads share the frame's queue and are committed
/// before it: in-order execution replaces the semaphores, queue-ownership transfers and acquire
/// barriers vk_upload.cpp needs.
struct MetalUploadState {
  /// Pooled by size rather than sub-allocated from a ring: no wraparound to
  /// reason about, and a returned buffer is reused verbatim.
  struct Staging {
    id<MTLBuffer> buffer = nil;
    u64 capacity = 0;
    /// Readback uses the default cache mode; upload staging is write-combined,
    /// where a CPU read costs an uncached fetch per byte. Hence separate pools.
    bool host_read = false;
    nx::shared_ptr<gfx::staging_pin> pin;
    u32 idle_reclaims = 0;

    [[nodiscard]] bool pinned() const noexcept { return pin.use_count() > 1; }
  };

  /// One committed batch and the staging it borrowed, held until the GPU is
  /// done so the buffers can go back to the pool.
  struct InFlight {
    u64 value = 0;
    id<MTLCommandBuffer> cmd = nil;
    nx::vector<Staging> staging;
  };

  /// Any thread uploads; everything here but `completed` is under it.
  nx::mutex lock;
  id<MTLCommandBuffer> batch = nil;
  id<MTLBlitCommandEncoder> blit = nil;
  /// The batch is its own command buffer, so it needs its own fence
  /// bookkeeping - a fence may only be waited on in the buffer that updated it.
  MetalContextSlot batch_slot;
  /// Staging borrowed by the batch that is still open.
  nx::vector<Staging> batch_staging;
  nx::vector<Staging> free_staging;
  nx::vector<InFlight> in_flight;

  /// Ticket timeline. `submitted` is bumped when a batch is committed;
  /// `completed` is bumped from the command buffer's completion handler, which
  /// runs on an arbitrary thread - hence the atomic.
  u64 submitted = 0;
  std::atomic<u64> completed{0};
  u64 bytes_staged = 0;
  u64 bytes_uploaded = 0;
};

/// One window's layer, or a texture of the device's own that nothing presents.
struct MetalSwapchain {
  // The layer is owned by the window's view once attached; we keep a strong
  // reference so a resize can still reach it.
  CAMetalLayer *layer = nil;
  /// The NSView the layer was attached to, so destroy_swapchain can detach it
  /// again. Typed as `id` rather than NSView* to keep AppKit out of this
  /// header; nil on iOS, where the layer is handed to us already attached.
  id layer_host = nil;
  id<CAMetalDrawable> drawable = nil;
  gfx::extent2d extent = {};
  gfx::present_mode present_mode = gfx::present_mode::Fifo;
  gfx::surface_alpha alpha = gfx::surface_alpha::Opaque;
  /// One handle for the swapchain's lifetime; the MTLTexture behind it is the
  /// frame's drawable, or the device's own texture offscreen.
  gfx::texture_handle backbuffer;
  /// The backbuffer is a texture this device made rather than a layer's
  /// drawable, so there is nothing to acquire and nothing to present.
  bool offscreen = false;
  /// Acquired by the frame being recorded.
  bool acquired = false;
};

struct MetalDeviceState {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id gpu_crash_observer = nil;
  bool gpu_crash_detailed = false;

  nx::slot_map<MetalSwapchain, gfx::swapchain_handle> swapchains;
  /// The swapchains the frame being recorded acquired, in acquire order.
  nx::small_vector<gfx::swapchain_handle, 4> acquired;
  /// Every swapchain's; see MetalDevice::swapchain_format.
  gfx::format swapchain_format = gfx::format::Unknown;

  dispatch_semaphore_t frame_semaphore = nil;
  u32 frames_in_flight = 2;
  u64 frames_submitted = 0;

  bool frame_active = false;
  bool headless_frame = false;

  static constexpr usize MAX_CONTEXTS = 1;
  nx::vector<MetalContextSlot> contexts;
  usize used_contexts = 0;

  BindlessHeap bindless;
  id<MTLFence> pass_fence = nil;
  id<MTLEvent> upload_event = nil;

  id<MTLBinaryArchive> pipeline_archive = nil;
  nx::string pipeline_archive_path;
  u64 pipeline_archive_limit = 0;
  u64 pipeline_archive_loaded_size = 0;
  /// Compiles on any worker share it; adding to or writing the archive
  /// takes it alone.
  nx::rw_lock pipeline_archive_lock;

  nx::sync_slot_map<MetalTexture, gfx::texture_handle> textures;
  nx::sync_slot_map<MetalBuffer, gfx::buffer_handle> buffers;
  ConstantBuffers constant_buffers;
  nx::slot_map<MetalSampler, gfx::sampler_handle> samplers;
  nx::slot_map<MetalHeap, gfx::heap_handle> heaps;
  nx::sync_slot_map<MetalShader, gfx::shader_handle> shaders;
  nx::sync_slot_map<MetalPipeline, gfx::pipeline_handle> pipelines;

  /// A resource freed during frame N stays alive - handle and bindless slot
  /// included - until the GPU passes N, so a recycled index cannot stomp a slot
  /// still being read.
  struct PendingDelete {
    u64 frame = 0;
    gfx::texture_handle texture;
    gfx::buffer_handle buffer;
    gfx::sampler_handle sampler;
    gfx::pipeline_handle pipeline;
    gfx::shader_handle shader;
    gfx::heap_handle heap;
    /// The held frame work it waits on first; 0 once only frames are left.
    u64 hold = 0;
  };
  /// The producer holds and the render job releases, so the list and the hold
  /// are shared between them.
  nx::mutex retire_lock;
  nx::vector<PendingDelete> pending_deletes;
  u64 retire_hold = 0;

  /// MetalTexture::parts, which recording threads add to.
  nx::mutex parts_lock;
  u64 retire_released = 0;
  struct PendingReplace {
    gfx::texture_handle target;
    gfx::texture_handle replacement;
    /// The last held frame work that may name the target's old image.
    u64 after = 0;
  };
  nx::vector<PendingReplace> pending_replaces;

  MetalUploadState upload;
  /// The device owns the uploader's lifetime but not its code; these live in
  /// mtl_upload.mm.
  MetalDevice *owner = nullptr;
};

inline constexpr u32 PUSH_CONSTANT_BUFFER_INDEX = 0;
inline constexpr u32 BINDLESS_BUFFER_INDEX = 1;
/// NX_CONSTANTS_REGISTER's.
inline constexpr u32 CONSTANTS_BUFFER_INDEX = 2;

[[nodiscard]] bool create_bindless_heap(MetalDeviceState &state,
                                        const gfx::device_caps &caps);
void write_texture_descriptor(MetalDeviceState &state, u32 slot,
                              id<MTLTexture> texture) noexcept;
void write_rw_texture_descriptor(MetalDeviceState &state, u32 slot,
                                 id<MTLTexture> texture) noexcept;
void write_sampler_descriptor(MetalDeviceState &state, u32 slot,
                              id<MTLSamplerState> sampler) noexcept;
[[nodiscard]] u32 alloc_rw_slot(MetalDeviceState &state) noexcept;
void free_rw_slot(MetalDeviceState &state, u32 slot) noexcept;
/// False when a handle's index has no sampled slot of its own.
[[nodiscard]] bool claim_texture_slot(MetalDeviceState &state,
                                      u32 slot) noexcept;
[[nodiscard]] u32 alloc_part_slot(MetalDeviceState &state) noexcept;
void free_part_slot(MetalDeviceState &state, u32 slot) noexcept;
void track_resident(MetalDeviceState &state, id<MTLResource> resource,
                    bool writable) noexcept;
void forget_resident(MetalDeviceState &state, id<MTLResource> resource) noexcept;

/// Allocates a bindless-visible resource from a heap, growing the heap set if none has room.
/// Returns nil when the resource cannot live in a heap at all, in which case the caller allocates
/// from the device and tracks it individually.
[[nodiscard]] id<MTLTexture>
alloc_bindless_texture(MetalDeviceState &state,
                       MTLTextureDescriptor *descriptor) noexcept;
[[nodiscard]] id<MTLBuffer>
alloc_bindless_buffer(MetalDeviceState &state, u64 length,
                      MTLResourceOptions options) noexcept;
void bind_bindless(MetalDeviceState &state,
                   id<MTLRenderCommandEncoder> encoder) noexcept;
void bind_bindless_compute(MetalDeviceState &state,
                           id<MTLComputeCommandEncoder> encoder) noexcept;

void create_pipeline_archive(MetalDeviceState &state, nx::string_view path,
                             u64 max_size);
bool save_pipeline_archive(MetalDeviceState &state) noexcept;

// Pass-granularity ordering within one command buffer (mtl_bindless.mm). A fence cannot reach
// across command buffers. Cross-encoder hazards are left to Metal's own tracking, which is why the
// heaps are created tracked.

void encoder_wait_fence(MetalDeviceState &state, MetalContextSlot &slot,
                        id<MTLRenderCommandEncoder> encoder) noexcept;
void encoder_wait_fence(MetalDeviceState &state, MetalContextSlot &slot,
                        id<MTLComputeCommandEncoder> encoder) noexcept;
void encoder_wait_fence(MetalDeviceState &state, MetalContextSlot &slot,
                        id<MTLBlitCommandEncoder> encoder) noexcept;

void encoder_update_fence(MetalDeviceState &state, MetalContextSlot &slot,
                          id<MTLRenderCommandEncoder> encoder) noexcept;
void encoder_update_fence(MetalDeviceState &state, MetalContextSlot &slot,
                          id<MTLComputeCommandEncoder> encoder) noexcept;
void encoder_update_fence(MetalDeviceState &state, MetalContextSlot &slot,
                          id<MTLBlitCommandEncoder> encoder) noexcept;

void begin_command_buffer(MetalContextSlot &slot) noexcept;

void retire(MetalDeviceState &state,
            const MetalDeviceState::PendingDelete &pending);
void collect_garbage(MetalDeviceState &state, u64 completed_frame);

void uploader_shutdown(MetalDeviceState &state) noexcept;
/// Returns staging borrowed by batches the GPU has finished with.
void uploader_reclaim(MetalDeviceState &state) noexcept;
/// Submits any open upload batch and makes the slot's command buffer wait for
/// every batch submitted so far. Call it outside an encoder.
void wait_new_uploads(MetalDeviceState &state, MetalContextSlot &slot) noexcept;

}

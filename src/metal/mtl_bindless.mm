
#include "src/metal/mtl_internal.h"

namespace nx::gfx::detail {
namespace {

constexpr u64 SLOT_SIZE = sizeof(MTLResourceID);
static_assert(SLOT_SIZE == 8, "argument buffer slot size changed");

void write_slot(const MetalDeviceState &state, const u64 offset, const u32 slot,
                const u32 max_slots, const MTLResourceID id) noexcept {
  if (slot >= max_slots || state.bindless.argument_buffer == nil)
    return;
  auto *base = static_cast<u8 *>([state.bindless.argument_buffer contents]);
  std::memcpy(base + offset + nx::cast<u64>(slot) * SLOT_SIZE, &id,
              sizeof(id));
}

constexpr u64 DEFAULT_HEAP_BYTES = 64ull << 20;

/// Adds a heap big enough for @p required bytes and returns it, or nil.
id<MTLHeap> grow_heaps(MetalDeviceState &state, const u64 required) noexcept {
  MTLHeapDescriptor *info = [[MTLHeapDescriptor alloc] init];
  info.size = nx::max<u64>(DEFAULT_HEAP_BYTES, required);
  info.storageMode = MTLStorageModePrivate;
  info.type = MTLHeapTypeAutomatic;
  info.hazardTrackingMode = MTLHazardTrackingModeTracked;

  id<MTLHeap> heap = [state.device newHeapWithDescriptor:info];
  if (heap == nil) {
    nx::logw(log_rhi, "bindless: could not allocate a {} MiB heap; falling "
                      "back to per-resource residency",
             info.size >> 20);
    return nil;
  }
  heap.label = @"bindless";

  state.bindless.heaps.push_back(heap);
  state.bindless.heap_bytes += info.size;
  nx::logd(log_rhi, "bindless: heap {} added ({} MiB, {} MiB total)",
           state.bindless.heaps.size(), info.size >> 20,
           state.bindless.heap_bytes >> 20);
  return heap;
}

void clear_slot(const MetalDeviceState &state, const u64 offset, const u32 slot,
                const u32 max_slots) noexcept {
  if (slot >= max_slots || state.bindless.argument_buffer == nil)
    return;
  auto *base = static_cast<u8 *>([state.bindless.argument_buffer contents]);
  std::memset(base + offset + nx::cast<u64>(slot) * SLOT_SIZE, 0, SLOT_SIZE);
}

}

bool create_bindless_heap(MetalDeviceState &state, const gfx::device_caps &caps) {
  if (!caps.descriptor_indexing)
    return false;

  BindlessHeap &heap = state.bindless;

  // These must match the array bounds in shaders/nxg_core.slang: the shader's
  // struct layout is what fixes the offsets, and nothing at run time can
  // discover them.
  heap.max_textures = MAX_BINDLESS_TEXTURES;
  heap.max_rw_textures = MAX_BINDLESS_RW_TEXTURES;
  heap.max_samplers = MAX_BINDLESS_SAMPLERS;

  // Order must match the declaration order of BindlessTables.
  heap.textures_offset = 0;
  heap.uint_textures_offset =
      heap.textures_offset + nx::cast<u64>(heap.max_textures) * SLOT_SIZE;
  heap.rw_textures_offset =
      heap.uint_textures_offset + nx::cast<u64>(heap.max_textures) * SLOT_SIZE;
  heap.rw_uint_textures_offset =
      heap.rw_textures_offset +
      nx::cast<u64>(heap.max_rw_textures) * SLOT_SIZE;
  heap.samplers_offset =
      heap.rw_uint_textures_offset +
      nx::cast<u64>(heap.max_rw_textures) * SLOT_SIZE;
  heap.null_address_offset =
      heap.samplers_offset + nx::cast<u64>(heap.max_samplers) * SLOT_SIZE;
  const u64 total = heap.null_address_offset + sizeof(u64);

  @autoreleasepool {
    heap.argument_buffer =
        [state.device newBufferWithLength:total
                                  options:MTLResourceStorageModeShared];
    if (heap.argument_buffer == nil) {
      nx::loge(log_rhi, "bindless: could not allocate a {} byte argument buffer",
               total);
      return false;
    }
    heap.argument_buffer.label = @"bindless";
    std::memset([heap.argument_buffer contents], 0, nx::cast<usize>(total));

    heap.null_page =
        [state.device newBufferWithLength:NULL_PAGE_BYTES
                                  options:MTLResourceStorageModeShared];
    if (heap.null_page == nil) {
      nx::loge(log_rhi, "bindless: could not allocate the null page");
      return false;
    }
    heap.null_page.label = @"null page";
    std::memset([heap.null_page contents], 0, NULL_PAGE_BYTES);
    const u64 null_address = [heap.null_page gpuAddress];
    std::memcpy(static_cast<u8 *>([heap.argument_buffer contents]) +
                    heap.null_address_offset,
                &null_address, sizeof(null_address));
    track_resident(state, heap.null_page, false);
  }

  nx::logd(log_rhi,
           "bindless heap: {} textures / {} rw textures / {} samplers "
           "({} KiB)",
           heap.max_textures, heap.max_rw_textures, heap.max_samplers,
           total / 1024);
  return true;
}

void write_texture_descriptor(MetalDeviceState &state, const u32 slot,
                              id<MTLTexture> texture) noexcept {
  const BindlessHeap &heap = state.bindless;
  if (texture == nil) {
    clear_slot(state, heap.textures_offset, slot, heap.max_textures);
    clear_slot(state, heap.uint_textures_offset, slot, heap.max_textures);
    return;
  }
  write_slot(state, heap.textures_offset, slot, heap.max_textures,
             texture.gpuResourceID);
  write_slot(state, heap.uint_textures_offset, slot, heap.max_textures,
             texture.gpuResourceID);
}

void write_rw_texture_descriptor(MetalDeviceState &state, const u32 slot,
                                 id<MTLTexture> texture) noexcept {
  const BindlessHeap &heap = state.bindless;
  if (texture == nil) {
    clear_slot(state, heap.rw_textures_offset, slot, heap.max_rw_textures);
    clear_slot(state, heap.rw_uint_textures_offset, slot,
               heap.max_rw_textures);
    return;
  }
  write_slot(state, heap.rw_textures_offset, slot, heap.max_rw_textures,
             texture.gpuResourceID);
  write_slot(state, heap.rw_uint_textures_offset, slot, heap.max_rw_textures,
             texture.gpuResourceID);
}

void write_sampler_descriptor(MetalDeviceState &state, const u32 slot,
                              id<MTLSamplerState> sampler) noexcept {
  const BindlessHeap &heap = state.bindless;
  if (sampler == nil) {
    clear_slot(state, heap.samplers_offset, slot, heap.max_samplers);
    return;
  }
  // Only valid when the sampler was created with supportArgumentBuffers set,
  // which create_sampler does whenever bindless is available.
  write_slot(state, heap.samplers_offset, slot, heap.max_samplers,
             sampler.gpuResourceID);
}

u32 alloc_rw_slot(MetalDeviceState &state) noexcept {
  BindlessHeap &heap = state.bindless;
  const nx::scoped_lock<nx::mutex> held(heap.lock);
  if (!heap.free_rw_slots.empty()) {
    const u32 slot = heap.free_rw_slots.back();
    heap.free_rw_slots.pop_back();
    return slot;
  }
  if (heap.rw_high_water >= heap.max_rw_textures) {
    nx::loge(log_rhi, "bindless: out of storage-image slots ({} in use)",
             heap.max_rw_textures);
    return BINDLESS_INVALID_INDEX;
  }
  return heap.rw_high_water++;
}

void free_rw_slot(MetalDeviceState &state, const u32 slot) noexcept {
  if (slot == BINDLESS_INVALID_INDEX)
    return;
  write_rw_texture_descriptor(state, slot, nil);
  const nx::scoped_lock<nx::mutex> held(state.bindless.lock);
  state.bindless.free_rw_slots.push_back(slot);
}

bool claim_texture_slot(MetalDeviceState &state, const u32 slot) noexcept {
  BindlessHeap &heap = state.bindless;
  const nx::scoped_lock<nx::mutex> held(heap.lock);
  if (slot >= heap.max_textures - heap.part_high_water)
    return false;
  heap.texture_high_water = nx::max(heap.texture_high_water, slot + 1u);
  return true;
}

u32 alloc_part_slot(MetalDeviceState &state) noexcept {
  BindlessHeap &heap = state.bindless;
  const nx::scoped_lock<nx::mutex> held(heap.lock);
  if (!heap.free_part_slots.empty()) {
    const u32 slot = heap.free_part_slots.back();
    heap.free_part_slots.pop_back();
    return slot;
  }
  if (heap.texture_high_water + heap.part_high_water >= heap.max_textures) {
    nx::loge(log_rhi, "bindless: all {} texture slots taken",
             heap.max_textures);
    return BINDLESS_INVALID_INDEX;
  }
  return heap.max_textures - ++heap.part_high_water;
}

void free_part_slot(MetalDeviceState &state, const u32 slot) noexcept {
  if (slot == BINDLESS_INVALID_INDEX)
    return;
  write_texture_descriptor(state, slot, nil);
  const nx::scoped_lock<nx::mutex> held(state.bindless.lock);
  state.bindless.free_part_slots.push_back(slot);
}

id<MTLTexture>
alloc_bindless_texture(MetalDeviceState &state,
                       MTLTextureDescriptor *descriptor) noexcept {
  if (descriptor.storageMode != MTLStorageModePrivate)
    return nil;

  const nx::scoped_lock<nx::mutex> held(state.bindless.lock);
  for (id<MTLHeap> heap : state.bindless.heaps) {
    if (id<MTLTexture> texture = [heap newTextureWithDescriptor:descriptor])
      return texture;
  }

  // Every heap is full or too fragmented. Size the new one so this allocation
  // certainly fits, alignment included.
  const MTLSizeAndAlign need =
      [state.device heapTextureSizeAndAlignWithDescriptor:descriptor];
  id<MTLHeap> heap = grow_heaps(state, need.size + need.align);
  return heap != nil ? [heap newTextureWithDescriptor:descriptor] : nil;
}

id<MTLBuffer> alloc_bindless_buffer(MetalDeviceState &state, const u64 length,
                                    const MTLResourceOptions options) noexcept {
  if ((options & MTLResourceStorageModeMask) != MTLResourceStorageModePrivate)
    return nil;

  const nx::scoped_lock<nx::mutex> held(state.bindless.lock);
  for (id<MTLHeap> heap : state.bindless.heaps) {
    if (id<MTLBuffer> buffer = [heap newBufferWithLength:length
                                                 options:options])
      return buffer;
  }

  const MTLSizeAndAlign need =
      [state.device heapBufferSizeAndAlignWithLength:length options:options];
  id<MTLHeap> heap = grow_heaps(state, need.size + need.align);
  return heap != nil ? [heap newBufferWithLength:length options:options] : nil;
}

void begin_command_buffer(MetalContextSlot &slot) noexcept {
  slot.fence_written = false;
}

void encoder_wait_fence(MetalDeviceState &state, MetalContextSlot &slot,
                        id<MTLRenderCommandEncoder> encoder) noexcept {
  if (encoder == nil || state.pass_fence == nil || !slot.fence_written)
    return;
  [encoder waitForFence:state.pass_fence beforeStages:MTLRenderStageVertex];
}

void encoder_wait_fence(MetalDeviceState &state, MetalContextSlot &slot,
                        id<MTLComputeCommandEncoder> encoder) noexcept {
  if (encoder == nil || state.pass_fence == nil || !slot.fence_written)
    return;
  [encoder waitForFence:state.pass_fence];
}

void encoder_wait_fence(MetalDeviceState &state, MetalContextSlot &slot,
                        id<MTLBlitCommandEncoder> encoder) noexcept {
  if (encoder == nil || state.pass_fence == nil || !slot.fence_written)
    return;
  [encoder waitForFence:state.pass_fence];
}

void encoder_update_fence(MetalDeviceState &state, MetalContextSlot &slot,
                          id<MTLRenderCommandEncoder> encoder) noexcept {
  if (encoder == nil || state.pass_fence == nil)
    return;
  [encoder updateFence:state.pass_fence afterStages:MTLRenderStageFragment];
  slot.fence_written = true;
}

void encoder_update_fence(MetalDeviceState &state, MetalContextSlot &slot,
                          id<MTLComputeCommandEncoder> encoder) noexcept {
  if (encoder == nil || state.pass_fence == nil)
    return;
  [encoder updateFence:state.pass_fence];
  slot.fence_written = true;
}

void encoder_update_fence(MetalDeviceState &state, MetalContextSlot &slot,
                          id<MTLBlitCommandEncoder> encoder) noexcept {
  if (encoder == nil || state.pass_fence == nil)
    return;
  [encoder updateFence:state.pass_fence];
  slot.fence_written = true;
}

void track_resident(MetalDeviceState &state, id<MTLResource> resource,
                    const bool writable) noexcept {
  if (resource == nil)
    return;
  const nx::scoped_lock<nx::mutex> held(state.bindless.lock);
  ResidentSet &set =
      writable ? state.bindless.resident_write : state.bindless.resident_read;
  if (set.place
          .try_emplace((__bridge const void *)resource,
                       nx::cast<u32>(set.list.size()))
          .second)
    set.list.push_back(resource);
}

void forget_resident(MetalDeviceState &state,
                     id<MTLResource> resource) noexcept {
  if (resource == nil)
    return;
  const nx::scoped_lock<nx::mutex> held(state.bindless.lock);
  for (ResidentSet *const set :
       {&state.bindless.resident_read, &state.bindless.resident_write}) {
    const auto found = set->place.find((__bridge const void *)resource);
    if (found == set->place.end())
      continue;
    const u32 at = found->second;
    set->place.erase(found);
    if (at + 1 != set->list.size()) {
      set->list[at] = set->list.back();
      set->place[(__bridge const void *)set->list[at]] = at;
    }
    set->list.pop_back();
  }
}

void bind_bindless(MetalDeviceState &state,
                   id<MTLRenderCommandEncoder> encoder) noexcept {
  if (encoder == nil || state.bindless.argument_buffer == nil)
    return;

  [encoder setVertexBuffer:state.bindless.argument_buffer
                    offset:0
                   atIndex:BINDLESS_BUFFER_INDEX];
  [encoder setFragmentBuffer:state.bindless.argument_buffer
                      offset:0
                     atIndex:BINDLESS_BUFFER_INDEX];

  const nx::scoped_lock<nx::mutex> held(state.bindless.lock);
  if (!state.bindless.heaps.empty()) {
    [encoder useHeaps:state.bindless.heaps.data()
                count:state.bindless.heaps.size()
               stages:MTLRenderStageVertex | MTLRenderStageFragment];
  }

  const ResidentSet &reads = state.bindless.resident_read;
  if (!reads.list.empty())
    [encoder useResources:reads.list.data()
                    count:reads.list.size()
                    usage:MTLResourceUsageRead
                   stages:MTLRenderStageVertex | MTLRenderStageFragment];
  const ResidentSet &writes = state.bindless.resident_write;
  if (!writes.list.empty())
    [encoder useResources:writes.list.data()
                    count:writes.list.size()
                    usage:MTLResourceUsageRead | MTLResourceUsageWrite
                   stages:MTLRenderStageVertex | MTLRenderStageFragment];
}

void bind_bindless_compute(MetalDeviceState &state,
                           id<MTLComputeCommandEncoder> encoder) noexcept {
  if (encoder == nil || state.bindless.argument_buffer == nil)
    return;

  [encoder setBuffer:state.bindless.argument_buffer
              offset:0
             atIndex:BINDLESS_BUFFER_INDEX];

  const nx::scoped_lock<nx::mutex> held(state.bindless.lock);
  if (!state.bindless.heaps.empty()) {
    [encoder useHeaps:state.bindless.heaps.data()
                count:state.bindless.heaps.size()];
  }

  const ResidentSet &reads = state.bindless.resident_read;
  if (!reads.list.empty())
    [encoder useResources:reads.list.data()
                    count:reads.list.size()
                    usage:MTLResourceUsageRead];
  const ResidentSet &writes = state.bindless.resident_write;
  if (!writes.list.empty())
    [encoder useResources:writes.list.data()
                    count:writes.list.size()
                    usage:MTLResourceUsageRead | MTLResourceUsageWrite];
}

}

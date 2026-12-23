
#include "src/vulkan/vk_upload.h"

#include "src/vulkan/vk_device.h"

#include "core/foundation/diagnostics/log.h"
#include "core/foundation/diagnostics/profiler.h"
#include "core/foundation/fibers/scheduler.h"

#include <cstring>
#include <limits>

namespace nx::gfx::detail {
namespace {

const nx::log::Category log_up = nx::log::category("upload");

constexpr u64 RING_CAPACITY = 32ull * 1024 * 1024;
/// Reclaims, about one a frame, a staging chunk stays idle before it is freed.
constexpr u32 CHUNK_IDLE_RECLAIMS = 240;
constexpr u64 DEDICATED_UPLOAD_THRESHOLD = RING_CAPACITY / 2;
/// What any copy's staging offset may have to be a multiple of.
constexpr u64 WIDEST_COPY_ALIGNMENT = 16;

/// Buffer-copy offset must be a multiple of both 4 and the format's block size;
/// every gfx::format's block size is a power of two, so max(4, size) satisfies
/// both.
[[nodiscard]] u64 copy_alignment(const gfx::format format) noexcept {
  const u32 texel = format_texel_size(format);
  return texel < 4u ? 4u : texel;
}

VkImageMemoryBarrier2
whole_image_barrier(const VkImage image,
                    const VkImageAspectFlags aspect) noexcept {
  VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image;
  barrier.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0,
                              VK_REMAINING_ARRAY_LAYERS};
  return barrier;
}

} // namespace

VulkanUploader::~VulkanUploader() { shutdown(); }

bool VulkanUploader::init(VulkanDevice *device) {
  m_device = device;
  m_vk = device->m_device;
  m_allocator = device->m_allocator;
  m_copy_family =
      device->m_queue_families[nx::cast<usize>(gfx::queue_type::Copy)];
  m_graphics_family =
      device->m_queue_families[nx::cast<usize>(gfx::queue_type::Graphics)];
  m_queue = device->m_queues[nx::cast<usize>(gfx::queue_type::Copy)];

  VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool_info.queueFamilyIndex = m_copy_family;
  if (NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkCreateCommandPool(
                                        m_vk, &pool_info, nullptr, &m_pool)) !=
      VK_SUCCESS)
    return false;
  m_device->set_object_name(vk_handle_value(m_pool),
                            VK_OBJECT_TYPE_COMMAND_POOL, "upload command pool");

  VkSemaphoreTypeCreateInfo type_info{
      VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo sem_info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  sem_info.pNext = &type_info;
  if (NX_VK_DEVICE_CHECK(
          *m_device, m_device->vk().vkCreateSemaphore(
                         m_vk, &sem_info, nullptr, &m_timeline)) != VK_SUCCESS)
    return false;
  m_device->set_object_name(vk_handle_value(m_timeline),
                            VK_OBJECT_TYPE_SEMAPHORE, "upload timeline");

  if (needs_ownership_transfer()) {
    m_graphics_queue =
        device->m_queues[nx::cast<usize>(gfx::queue_type::Graphics)];
    pool_info.queueFamilyIndex = m_graphics_family;
    if (NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkCreateCommandPool(
                                          m_vk, &pool_info, nullptr,
                                          &m_graphics_pool)) != VK_SUCCESS)
      return false;
    m_device->set_object_name(vk_handle_value(m_graphics_pool),
                              VK_OBJECT_TYPE_COMMAND_POOL,
                              "graphics readback command pool");
    if (NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkCreateSemaphore(
                                          m_vk, &sem_info, nullptr,
                                          &m_graphics_reads)) != VK_SUCCESS)
      return false;
    m_device->set_object_name(vk_handle_value(m_graphics_reads),
                              VK_OBJECT_TYPE_SEMAPHORE,
                              "graphics readback timeline");
  }

  VkBufferCreateInfo buf_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  buf_info.size = RING_CAPACITY;
  buf_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VmaAllocationCreateInfo ring_ci{};
  ring_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
  ring_ci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
  VmaAllocationInfo ring_info{};
  if (NX_VK_DEVICE_CHECK(*m_device,
                         vmaCreateBuffer(m_allocator, &buf_info, &ring_ci,
                                         &m_ring, &m_ring_alloc, &ring_info)) !=
      VK_SUCCESS) {
    nx::loge(log_up, "staging ring ({} MiB) allocation failed",
             RING_CAPACITY / (1024 * 1024));
    return false;
  }
  m_ring_mapped = nx::cast<u8 *>(ring_info.pMappedData);
  m_ring_capacity = RING_CAPACITY;
  vmaSetAllocationName(m_allocator, m_ring_alloc, "upload ring");
  m_device->set_object_name(vk_handle_value(m_ring), VK_OBJECT_TYPE_BUFFER,
                            "upload ring");

  nx::logd(log_up,
           "uploader: transfer queue family {} ({}), {} MiB ring",
           m_copy_family,
           needs_ownership_transfer() ? "dedicated" : "shared with graphics",
           RING_CAPACITY / (1024 * 1024));
  return true;
}

void VulkanUploader::shutdown() noexcept {
  if (m_vk == VK_NULL_HANDLE)
    return;

  if (m_ring != VK_NULL_HANDLE)
    vmaDestroyBuffer(m_allocator, m_ring, m_ring_alloc);
  m_ring = VK_NULL_HANDLE;

  for (Chunk &chunk : m_chunks)
    if (chunk.buffer != VK_NULL_HANDLE)
      vmaDestroyBuffer(m_allocator, chunk.buffer, chunk.alloc);
  m_chunks.clear();

  if (m_pool != VK_NULL_HANDLE)
    m_device->vk().vkDestroyCommandPool(m_vk, m_pool, nullptr);
  m_pool = VK_NULL_HANDLE;
  if (m_graphics_pool != VK_NULL_HANDLE)
    m_device->vk().vkDestroyCommandPool(m_vk, m_graphics_pool, nullptr);
  m_graphics_pool = VK_NULL_HANDLE;
  m_free_cmds.clear();
  m_free_graphics_cmds.clear();
  m_inflight.clear();
  m_markers.clear();

  if (m_timeline != VK_NULL_HANDLE)
    m_device->vk().vkDestroySemaphore(m_vk, m_timeline, nullptr);
  m_timeline = VK_NULL_HANDLE;
  if (m_graphics_reads != VK_NULL_HANDLE)
    m_device->vk().vkDestroySemaphore(m_vk, m_graphics_reads, nullptr);
  m_graphics_reads = VK_NULL_HANDLE;
  m_graphics_read_value = 0;
  m_graphics_queue = VK_NULL_HANDLE;

  m_image_acquires.clear();
  m_image_releases.clear();
  m_buffer_acquires.clear();
  m_buffer_releases.clear();
  m_graphics_copies.clear();
  m_graphics_buffer_writes.clear();
  m_graphics_hold = 0;
  m_vk = VK_NULL_HANDLE;
}

u64 VulkanUploader::completed_value() const noexcept {
  u64 value = 0;
  if (m_timeline != VK_NULL_HANDLE && m_device != nullptr &&
      m_device->device_status() == gfx::gpu_device_status::Ready)
    NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkGetSemaphoreCounterValueKHR(
                                      m_vk, m_timeline, &value));
  return value;
}

u64 VulkanUploader::graphics_completed() const noexcept {
  u64 value = 0;
  if (m_device != nullptr && m_device->m_timeline != VK_NULL_HANDLE &&
      m_device->device_status() == gfx::gpu_device_status::Ready)
    NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkGetSemaphoreCounterValueKHR(
                                      m_vk, m_device->m_timeline, &value));
  return value;
}

void VulkanUploader::wait_value(const u64 value) noexcept {
  if (value == 0 || m_device == nullptr ||
      m_device->device_status() == gfx::gpu_device_status::Lost)
    return;
  u64 v = value;
  VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wait.semaphoreCount = 1;
  wait.pSemaphores = &m_timeline;
  wait.pValues = &v;
  VkResult result = VK_SUCCESS;
  nx::fiber::run_blocking([&] {
    result = m_device->vk().vkWaitSemaphoresKHR(m_vk, &wait, UINT64_MAX);
  });
  NX_VK_DEVICE_CHECK(*m_device, result);
}

void VulkanUploader::wait_graphics(const u64 value) noexcept {
  if (value == 0 || m_device == nullptr ||
      m_device->device_status() == gfx::gpu_device_status::Lost ||
      m_device->m_timeline == VK_NULL_HANDLE)
    return;
  NX_VK_DEVICE_CHECK(*m_device, m_device->wait_timeline(value));
}

void VulkanUploader::wait_for(const Marker &held) noexcept {
  wait_value(held.value);
  wait_graphics(held.gfx_value);
}

VkCommandBuffer VulkanUploader::begin_cmd() {
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  if (!m_free_cmds.empty()) {
    cmd = m_free_cmds.back();
    m_free_cmds.pop_back();
  } else {
    VkCommandBufferAllocateInfo alloc{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = m_pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    if (NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkAllocateCommandBuffers(
                                          m_vk, &alloc, &cmd)) != VK_SUCCESS)
      return VK_NULL_HANDLE;
    m_device->set_object_name(vk_handle_value(cmd),
                              VK_OBJECT_TYPE_COMMAND_BUFFER,
                              "upload command buffer");
  }

  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkBeginCommandBuffer(
                                        cmd, &begin)) != VK_SUCCESS)
    return VK_NULL_HANDLE;
  return cmd;
}

VkCommandBuffer VulkanUploader::ensure_batch() {
  if (m_batch_open)
    return m_batch_cmd;
  m_batch_value = m_value + 1;
  m_batch_cmd = begin_cmd();
  m_batch_open = m_batch_cmd != VK_NULL_HANDLE;
  return m_batch_cmd;
}

VkCommandBuffer VulkanUploader::begin_graphics_cmd() {
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  if (!m_free_graphics_cmds.empty()) {
    cmd = m_free_graphics_cmds.back();
    m_free_graphics_cmds.pop_back();
  } else {
    VkCommandBufferAllocateInfo alloc{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = m_graphics_pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    if (NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkAllocateCommandBuffers(
                                          m_vk, &alloc, &cmd)) != VK_SUCCESS)
      return VK_NULL_HANDLE;
    m_device->set_object_name(vk_handle_value(cmd),
                              VK_OBJECT_TYPE_COMMAND_BUFFER,
                              "graphics readback command buffer");
  }

  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkBeginCommandBuffer(
                                        cmd, &begin)) != VK_SUCCESS)
    return VK_NULL_HANDLE;
  return cmd;
}

VkSemaphoreSubmitInfo VulkanUploader::frames_wait() const noexcept {
  VkSemaphoreSubmitInfo frames{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  frames.semaphore = m_device->m_timeline;
  frames.value = m_device->m_timeline_value;
  frames.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  return frames;
}

void VulkanUploader::submit_graphics_read(const VkCommandBuffer cmd,
                                          const u64 value) {
  // No wait on the frame timeline: a frame takes its value before it submits,
  // so a wait here could name a later submit on this same queue. Queue order
  // and the read's own barrier already put it behind every earlier frame.
  VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  signal.semaphore = m_graphics_reads;
  signal.value = ++m_graphics_read_value;
  signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

  VkCommandBufferSubmitInfo cmd_info{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  cmd_info.commandBuffer = cmd;

  VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  submit.commandBufferInfoCount = 1;
  submit.pCommandBufferInfos = &cmd_info;
  submit.signalSemaphoreInfoCount = 1;
  submit.pSignalSemaphoreInfos = &signal;
  {
    const nx::scoped_lock<nx::mutex> held(
        m_device->queue_lock(gfx::queue_type::Graphics));
    (void)NX_VK_DEVICE_CHECK(
        *m_device, m_device->vk().vkQueueSubmit2KHR(m_graphics_queue, 1,
                                                    &submit, VK_NULL_HANDLE));
  }
  m_inflight.push_back({cmd, value, true});

  submit_signal(VK_NULL_HANDLE, value, &signal);
}

bool VulkanUploader::read_on_graphics(const VulkanTexture &texture) const {
  return needs_ownership_transfer() && texture.owner != QueueOwner::Copy;
}

bool VulkanUploader::read_on_graphics(const VkBuffer buffer, const u64 offset,
                                      const u64 size) const {
  if (!needs_ownership_transfer())
    return false;
  // Buffers carry no owner: one the copy queue has written and not yet handed
  // to a frame is the copy queue's, any other the frames'.
  for (const BufferRelease &release : m_buffer_releases)
    if (release.buffer == buffer && offset < release.offset + release.size &&
        release.offset < offset + size)
      return false;
  return true;
}

void VulkanUploader::submit_signal(const VkCommandBuffer cmd, const u64 value,
                                   const VkSemaphoreSubmitInfo *const wait) {
  const bool waits = wait != nullptr && wait->value > 0;

  VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  signal.semaphore = m_timeline;
  signal.value = value;
  signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

  VkCommandBufferSubmitInfo cmd_info{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  cmd_info.commandBuffer = cmd;

  VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  submit.waitSemaphoreInfoCount = waits ? 1u : 0u;
  submit.pWaitSemaphoreInfos = waits ? wait : nullptr;
  submit.commandBufferInfoCount = cmd != VK_NULL_HANDLE ? 1u : 0u;
  submit.pCommandBufferInfos = cmd != VK_NULL_HANDLE ? &cmd_info : nullptr;
  submit.signalSemaphoreInfoCount = 1;
  submit.pSignalSemaphoreInfos = &signal;
  {
    const nx::scoped_lock<nx::mutex> held(
        m_device->queue_lock(gfx::queue_type::Copy));
    (void)NX_VK_DEVICE_CHECK(
        *m_device,
        m_device->vk().vkQueueSubmit2KHR(m_queue, 1, &submit, VK_NULL_HANDLE));
  }

  if (cmd != VK_NULL_HANDLE)
    m_inflight.push_back({cmd, value});
}

void VulkanUploader::flush_locked() {
  if (!m_batch_open)
    return;
  NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkEndCommandBuffer(m_batch_cmd));
  m_value = m_batch_value;
  submit_signal(m_batch_cmd, m_batch_value);
  m_markers.push_back({m_ring_head, m_batch_value, m_graphics_hold});
  m_batch_open = false;
  m_batch_cmd = VK_NULL_HANDLE;
}

void VulkanUploader::reclaim_locked() {
  const u64 completed = completed_value();
  const u64 gfx_completed = graphics_completed();

  while (!m_markers.empty() && m_markers.front().value <= completed &&
         m_markers.front().gfx_value <= gfx_completed) {
    m_ring_tail = m_markers.front().head;
    m_markers.erase(m_markers.begin());
  }

  for (Chunk &chunk : m_chunks)
    if (chunk.value <= completed && chunk.gfx_value <= gfx_completed) {
      chunk.value = 0;
      chunk.gfx_value = 0;
    }

  for (usize i = m_inflight.size(); i > 0; --i) {
    if (m_inflight[i - 1].value <= completed) {
      const Inflight &done = m_inflight[i - 1];
      if (done.graphics)
        m_free_graphics_cmds.push_back(done.cmd);
      else
        m_free_cmds.push_back(done.cmd);
      m_inflight.erase(m_inflight.begin() + nx::cast<isize>(i - 1));
    }
  }

  m_device->copy_profiler().collect_host(m_inflight.empty() && !m_batch_open);
}

std::optional<u64>
VulkanUploader::ring_fit(const u64 size, const u64 alignment) const noexcept {
  u64 base = nx::align_up(m_ring_head, alignment);
  const u64 offset = base % m_ring_capacity;
  if (offset + size > m_ring_capacity)
    base = (base - offset) + m_ring_capacity;
  if ((base + size) - m_ring_tail > m_ring_capacity)
    return std::nullopt;
  return base;
}

bool VulkanUploader::ready(const u64 bytes) noexcept {
  if (bytes >= DEDICATED_UPLOAD_THRESHOLD)
    return true;
  const nx::scoped_lock lock(m_command_mutex);
  if (ring_fit(bytes, WIDEST_COPY_ALIGNMENT).has_value())
    return true;
  reclaim_locked();
  if (ring_fit(bytes, WIDEST_COPY_ALIGNMENT).has_value())
    return true;
  // What the open batch holds comes back only once it is submitted.
  if (m_batch_open)
    flush_locked();
  return false;
}

u8 *VulkanUploader::ring_alloc(const u64 size, const u64 alignment,
                               u64 *out_offset, Marker &held) {
  if (size > m_ring_capacity)
    return nullptr;

  const auto try_alloc = [&](u64 &offset) -> bool {
    const std::optional<u64> base = ring_fit(size, alignment);
    if (!base.has_value())
      return false;
    m_ring_head = *base + size;
    offset = *base % m_ring_capacity;
    return true;
  };

  u64 offset = 0;
  if (try_alloc(offset)) {
    *out_offset = offset;
    return m_ring_mapped + offset;
  }

  reclaim_locked();
  if (try_alloc(offset)) {
    *out_offset = offset;
    return m_ring_mapped + offset;
  }

  if (m_batch_open)
    flush_locked();
  if (m_markers.empty())
    return nullptr;

  // The oldest bytes can be held by a frame that is still being recorded.
  // Waiting on a value nothing has submitted yet would hang the render
  // thread against itself, so let the caller fall back to dedicated staging.
  const Marker oldest = m_markers.front();
  if (m_device != nullptr && oldest.gfx_value > m_device->m_timeline_value)
    return nullptr;
  held = oldest;
  return nullptr;
}

VulkanUploader::Chunk *VulkanUploader::acquire_chunk(const u64 size,
                                                     const bool host_read) {
  for (Chunk &chunk : m_chunks) {
    if (chunk.idle() && chunk.host_read == host_read &&
        chunk.capacity >= size) {
      chunk.idle_reclaims = 0;
      return &chunk;
    }
  }

  Chunk chunk;
  chunk.capacity = size;
  chunk.host_read = host_read;

  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  info.size = chunk.capacity;
  info.usage = host_read ? VK_BUFFER_USAGE_TRANSFER_DST_BIT
                         : VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo alloc{};
  alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
  alloc.flags =
      VMA_ALLOCATION_CREATE_MAPPED_BIT |
      (host_read ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                 : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);

  VmaAllocationInfo alloc_info{};
  if (NX_VK_DEVICE_CHECK(*m_device, vmaCreateBuffer(m_allocator, &info, &alloc,
                                                    &chunk.buffer, &chunk.alloc,
                                                    &alloc_info)) !=
      VK_SUCCESS) {
    nx::loge(log_up, "dedicated staging of {} bytes failed", chunk.capacity);
    return nullptr;
  }
  chunk.mapped = nx::cast<u8 *>(alloc_info.pMappedData);
  vmaSetAllocationName(m_allocator, chunk.alloc,
                       host_read ? "readback staging" : "oversized upload");
  m_device->set_object_name(
      vk_handle_value(chunk.buffer), VK_OBJECT_TYPE_BUFFER,
      host_read ? "readback staging" : "oversized upload");

  m_chunks.push_back(chunk);
  return &m_chunks.back();
}

u8 *VulkanUploader::acquire_upload_staging(const u64 size, const u64 alignment,
                                           VkBuffer &buffer, u64 &offset,
                                           Chunk *&dedicated, Marker &held) {
  buffer = VK_NULL_HANDLE;
  offset = 0;
  dedicated = nullptr;

  // Large transfers should not monopolise the shared ring. This also avoids
  // the impossible case where a ring-sized upload is requested after its
  // monotonic head has advanced away from the physical buffer boundary.
  if (size < DEDICATED_UPLOAD_THRESHOLD) {
    if (u8 *const staging = ring_alloc(size, alignment, &offset, held)) {
      buffer = m_ring;
      return staging;
    }
    if (held.value != 0 || held.gfx_value != 0)
      return nullptr;
  }

  dedicated = acquire_chunk(size, false);
  if (dedicated == nullptr)
    return nullptr;
  buffer = dedicated->buffer;
  return dedicated->mapped;
}

bool VulkanUploader::flush_upload_staging(const Chunk *const dedicated,
                                          const u64 offset,
                                          const u64 size) const noexcept {
  const VmaAllocation allocation =
      dedicated != nullptr ? dedicated->alloc : m_ring_alloc;
  const u64 allocation_offset = dedicated != nullptr ? 0u : offset;
  return NX_VK_DEVICE_CHECK(*m_device,
                            vmaFlushAllocation(m_allocator, allocation,
                                               allocation_offset, size)) ==
         VK_SUCCESS;
}

gfx::upload_ticket VulkanUploader::upload_texture(
    const gfx::texture_handle handle, const std::span<const u8> src,
    const std::span<const gfx::image_subresource> layout,
    const gfx::resource_state final_state) {
  NX_PROFILE_ZONE("vk::upload_texture");
  for (;;) {
    Marker held;
    const gfx::upload_ticket ticket =
        try_upload_texture(handle, src, layout, final_state, held);
    if (held.value == 0 && held.gfx_value == 0)
      return ticket;
    wait_for(held);
  }
}

gfx::upload_ticket VulkanUploader::try_upload_texture(
    const gfx::texture_handle handle, const std::span<const u8> src,
    const std::span<const gfx::image_subresource> layout,
    const gfx::resource_state final_state, Marker &held) {
  const nx::scoped_lock lock(m_command_mutex);
  VulkanTexture *tex = m_device->m_textures.try_get(handle);
  if (tex == nullptr || tex->image == VK_NULL_HANDLE ||
      !(tex->usage & gfx::texture_usage::CopyDst)) {
    nx::loge(log_up, "upload_texture: nothing to upload into");
    return gfx::upload_ticket::failure();
  }
  if (!validate_image_upload({tex->format, tex->width, tex->height, tex->depth,
                              tex->mip_levels, tex->layers},
                             src, layout)) {
    nx::loge(log_up, "upload_texture: malformed upload layout");
    return gfx::upload_ticket::failure();
  }

  const VkImageAspectFlags aspect = to_vk_aspect(tex->format);
  const u64 align = copy_alignment(tex->format);
  const bool qfot = needs_ownership_transfer();
  // The copy queue cannot write an image the graphics family owns: keeping the
  // untouched parts - the whole point of a partial upload - would need an
  // acquire, and its matching release can only come from a graphics submit.
  const bool on_graphics = qfot && tex->owner == QueueOwner::Graphics;

  u64 staging_size = 0;
  for (const gfx::image_subresource &sr : layout) {
    if (staging_size > std::numeric_limits<u64>::max() - (align - 1u)) {
      nx::loge(log_up, "upload_texture: staging size overflow");
      return gfx::upload_ticket::failure();
    }
    const u64 aligned = nx::align_up(staging_size, align);
    if (sr.size > std::numeric_limits<u64>::max() - aligned) {
      nx::loge(log_up, "upload_texture: staging size overflow");
      return gfx::upload_ticket::failure();
    }
    staging_size = aligned + sr.size;
  }

  VkBuffer staging_buf = VK_NULL_HANDLE;
  u64 base_offset = 0;
  Chunk *dedicated = nullptr;
  u8 *const staging = acquire_upload_staging(staging_size, align, staging_buf,
                                             base_offset, dedicated, held);
  if (staging == nullptr) {
    if (held.value != 0 || held.gfx_value != 0)
      return {};
    nx::loge(log_up, "upload_texture: no staging for {} bytes", staging_size);
    return gfx::upload_ticket::failure();
  }

  const VkCommandBuffer cmd = on_graphics ? VK_NULL_HANDLE : ensure_batch();
  if (!on_graphics && cmd == VK_NULL_HANDLE) {
    nx::loge(log_up, "upload_texture: no command batch to record into");
    return gfx::upload_ticket::failure();
  }
  const VulkanGpuProfiler::Scope zone(m_device->copy_profiler(), cmd,
                                      "upload texture");
  const VulkanGpuMarkers::CopyScope marker(m_device->gpu_markers(), cmd,
                                           "upload texture");

  m_bytes_uploaded.fetch_add(staging_size, std::memory_order_relaxed);
  nx::small_vector<VkBufferImageCopy, 16> copies;
  u64 offset = 0;
  for (const gfx::image_subresource &sr : layout) {
    offset = nx::align_up(offset, align);
    std::memcpy(staging + offset, src.data() + sr.offset,
                nx::cast<usize>(sr.size));

    VkBufferImageCopy copy{};
    copy.bufferOffset = base_offset + offset;
    const u64 tight_pitch = format_row_pitch(tex->format, sr.width);
    if (sr.row_pitch != tight_pitch) {
      u32 block_width = 1;
      u32 block_height = 1;
      format_block_extent(tex->format, block_width, block_height);
      (void)block_height;
      copy.bufferRowLength = nx::cast<u32>(
          sr.row_pitch / format_texel_size(tex->format) * block_width);
    }
    copy.imageSubresource = {aspect, sr.mip, sr.layer, 1};
    copy.imageOffset = {nx::cast<i32>(sr.x), nx::cast<i32>(sr.y),
                        nx::cast<i32>(sr.z)};
    copy.imageExtent = {sr.width, sr.height, sr.depth == 0 ? 1u : sr.depth};
    copies.push_back(copy);
    offset += sr.size;
  }

  // HOST_ACCESS_* asks VMA for a suitable mapped memory type but does not
  // guarantee HOST_COHERENT memory. Make every CPU write visible before the
  // copy command can consume it. This matters especially for successive mip
  // uploads, where a non-coherent cache line could otherwise present a mix of
  // old staging bytes as a brief block artifact while streaming.
  if (!flush_upload_staging(dedicated, base_offset, staging_size)) {
    nx::loge(log_up, "upload_texture: could not flush staging memory");
    return gfx::upload_ticket::failure();
  }

  if (on_graphics) {
    GraphicsCopy *pending = nullptr;
    for (GraphicsCopy &gc : m_graphics_copies)
      if (gc.image == tex->image && gc.buffer == staging_buf)
        pending = &gc;
    if (pending == nullptr) {
      m_graphics_copies.push_back({handle,
                                   tex->image,
                                   aspect,
                                   tex->state,
                                   final_state,
                                   staging_buf,
                                   {}});
      pending = &m_graphics_copies.back();
    }
    pending->old_state = tex->state;
    pending->new_state = final_state;
    for (const VkBufferImageCopy &copy : copies)
      pending->regions.push_back(copy);

    hold_for_next_frame(dedicated);
    tex->state = final_state;
    return {};
  }

  const VkStateInfo from = m_device->state_info(tex->state);
  // nothing is lost, since a stage mask cannot order work on another queue
  // anyway - the release/acquire pair carries that dependency.
  const bool copy_to_copy = tex->state == gfx::resource_state::CopyDst;
  VkImageMemoryBarrier2 pre = whole_image_barrier(tex->image, aspect);
  pre.srcStageMask =
      (qfot && !copy_to_copy) ? VK_PIPELINE_STAGE_2_NONE : from.stage;
  pre.srcAccessMask =
      copy_to_copy ? VK_ACCESS_2_TRANSFER_WRITE_BIT : VK_ACCESS_2_NONE;
  pre.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
  pre.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  pre.oldLayout = from.layout;
  pre.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  pre_dep.imageMemoryBarrierCount = 1;
  pre_dep.pImageMemoryBarriers = &pre;
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &pre_dep);

  m_device->vk().vkCmdCopyBufferToImage(
      cmd, staging_buf, tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      nx::cast<u32>(copies.size()), copies.data());

  if (!qfot) {
    const VkStateInfo fin = m_device->state_info(final_state);
    VkImageMemoryBarrier2 post = whole_image_barrier(tex->image, aspect);
    post.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    post.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    post.dstStageMask = fin.stage;
    post.dstAccessMask = fin.access;
    post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post.newLayout = fin.layout;
    VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    post_dep.imageMemoryBarrierCount = 1;
    post_dep.pImageMemoryBarriers = &post;
    m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &post_dep);
  }

  if (dedicated != nullptr)
    dedicated->value = m_batch_value;
  if (m_batch_value > m_pending_wait)
    m_pending_wait = m_batch_value;

  if (qfot) {
    tex->state = gfx::resource_state::CopyDst;
    tex->owner = QueueOwner::Copy;
    ImageRelease &release =
        pending_release(handle, tex->image, aspect, final_state);
    release.old_state = gfx::resource_state::CopyDst;
    release.new_state = final_state;
  } else {
    tex->state = final_state;
  }

  return {m_batch_value};
}

gfx::upload_ticket
VulkanUploader::upload_texture(const gfx::texture_handle handle,
                               const gfx::texture_data &data,
                               const gfx::resource_state final_state) {
  const VulkanTexture *const texture = m_device->m_textures.try_get(handle);
  if (texture == nullptr || data.format != texture->format) {
    nx::loge(log_up, "upload_texture: data format does not match texture");
    return gfx::upload_ticket::failure();
  }
  return upload_texture(handle, data.bytes, data.subresources, final_state);
}

gfx::upload_ticket VulkanUploader::upload_buffer(
    const gfx::buffer_handle handle, const u64 dst_offset,
    const std::span<const u8> src, const gfx::resource_state final_state) {
  NX_PROFILE_ZONE("vk::upload_buffer");
  for (;;) {
    Marker held;
    const gfx::upload_ticket ticket =
        try_upload_buffer(handle, dst_offset, src, final_state, held);
    if (held.value == 0 && held.gfx_value == 0)
      return ticket;
    wait_for(held);
  }
}

gfx::upload_ticket VulkanUploader::try_upload_buffer(
    const gfx::buffer_handle handle, const u64 dst_offset,
    const std::span<const u8> src, const gfx::resource_state final_state,
    Marker &held) {
  const nx::scoped_lock lock(m_command_mutex);
  VulkanBuffer *buf = m_device->m_buffers.try_get(handle);
  if (src.empty())
    return {};
  if (buf == nullptr || buf->buffer == VK_NULL_HANDLE ||
      !(buf->usage & gfx::buffer_usage::CopyDst)) {
    nx::loge(log_up, "upload_buffer: nothing to upload into");
    return gfx::upload_ticket::failure();
  }
  if (dst_offset > buf->size || src.size() > buf->size - dst_offset) {
    nx::loge(log_up,
             "upload_buffer: {} bytes at offset {} overruns a {} byte buffer",
             src.size(), dst_offset, buf->size);
    return gfx::upload_ticket::failure();
  }

  VkBuffer staging_buf = VK_NULL_HANDLE;
  u64 base_offset = 0;
  Chunk *dedicated = nullptr;
  u8 *const staging = acquire_upload_staging(src.size(), 16, staging_buf,
                                             base_offset, dedicated, held);
  if (staging == nullptr) {
    if (held.value != 0 || held.gfx_value != 0)
      return {};
    nx::loge(log_up, "upload_buffer: no staging for {} bytes", src.size());
    return gfx::upload_ticket::failure();
  }
  std::memcpy(staging, src.data(), src.size());
  m_bytes_uploaded.fetch_add(src.size(), std::memory_order_relaxed);

  if (!flush_upload_staging(dedicated, base_offset, src.size())) {
    nx::loge(log_up, "upload_buffer: could not flush staging memory");
    return gfx::upload_ticket::failure();
  }

  // The copy queue would write it with nothing ordering it after the frames
  // that read it, and without taking it back from them.
  const bool qfot = needs_ownership_transfer();
  if (qfot && buf->owner == QueueOwner::Graphics) {
    m_graphics_buffer_writes.push_back({handle,
                                        buf->buffer,
                                        staging_buf,
                                        {base_offset, dst_offset, src.size()},
                                        final_state});
    hold_for_next_frame(dedicated);
    return {};
  }

  const VkCommandBuffer cmd = ensure_batch();
  if (cmd == VK_NULL_HANDLE) {
    nx::loge(log_up, "upload_buffer: no command batch to record into");
    return gfx::upload_ticket::failure();
  }
  const VulkanGpuProfiler::Scope zone(m_device->copy_profiler(), cmd,
                                      "upload buffer");
  const VulkanGpuMarkers::CopyScope marker(m_device->gpu_markers(), cmd,
                                           "upload buffer");

  VkBufferCopy region{};
  region.srcOffset = base_offset;
  region.dstOffset = dst_offset;
  region.size = src.size();

  VkBufferMemoryBarrier2 before_copy{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
  before_copy.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  before_copy.srcAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
  before_copy.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  before_copy.dstAccessMask =
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
  before_copy.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  before_copy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  before_copy.buffer = buf->buffer;
  before_copy.offset = dst_offset;
  before_copy.size = src.size();
  VkDependencyInfo before_copy_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  before_copy_dep.bufferMemoryBarrierCount = 1;
  before_copy_dep.pBufferMemoryBarriers = &before_copy;
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &before_copy_dep);

  m_device->vk().vkCmdCopyBuffer(cmd, staging_buf, buf->buffer, 1, &region);

  if (qfot) {
    buf->owner = QueueOwner::Copy;
    // Do not release ownership after every patch: a later upload in this batch
    // still belongs to the copy queue. record_releases() emits one hand-off
    // after all copies have been recorded.
    (void)pending_release(handle, buf->buffer, dst_offset, src.size(),
                          final_state);
  } else {
    const VkStateInfo fin = m_device->state_info(final_state);
    VkBufferMemoryBarrier2 bar{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    bar.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    bar.srcAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
    bar.dstStageMask = fin.stage;
    bar.dstAccessMask = to_memory_access(fin.access);
    bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.buffer = buf->buffer;
    bar.offset = dst_offset;
    bar.size = src.size();
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.bufferMemoryBarrierCount = 1;
    dep.pBufferMemoryBarriers = &bar;
    m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &dep);
  }

  if (dedicated != nullptr)
    dedicated->value = m_batch_value;
  if (m_batch_value > m_pending_wait)
    m_pending_wait = m_batch_value;
  return {m_batch_value};
}

gfx::upload_ticket
VulkanUploader::clear_buffer(const gfx::buffer_handle handle,
                             const gfx::resource_state final_state) {
  NX_PROFILE_ZONE("vk::clear_buffer");
  const nx::scoped_lock lock(m_command_mutex);
  VulkanBuffer *buf = m_device->m_buffers.try_get(handle);
  if (buf == nullptr || buf->buffer == VK_NULL_HANDLE) {
    nx::loge(log_up, "clear_buffer: handle is not live");
    return gfx::upload_ticket::failure();
  }
  if (!(buf->usage & gfx::buffer_usage::CopyDst)) {
    nx::loge(log_up, "clear_buffer: buffer has no copy-destination usage");
    return gfx::upload_ticket::failure();
  }

  const bool qfot = needs_ownership_transfer();
  if (qfot && buf->owner == QueueOwner::Graphics) {
    m_graphics_buffer_writes.push_back(
        {handle, buf->buffer, VK_NULL_HANDLE, {0, 0, buf->size}, final_state});
    return {};
  }

  const VkCommandBuffer cmd = ensure_batch();
  if (cmd == VK_NULL_HANDLE) {
    nx::loge(log_up, "clear_buffer: no command batch to record into");
    return gfx::upload_ticket::failure();
  }
  const VulkanGpuProfiler::Scope zone(m_device->copy_profiler(), cmd,
                                      "clear buffer");
  const VulkanGpuMarkers::CopyScope marker(m_device->gpu_markers(), cmd,
                                           "clear buffer");

  VkBufferMemoryBarrier2 before_fill{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
  before_fill.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  before_fill.srcAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
  before_fill.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
  before_fill.dstAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
  before_fill.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  before_fill.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  before_fill.buffer = buf->buffer;
  before_fill.offset = 0;
  before_fill.size = buf->size;
  VkDependencyInfo before_fill_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  before_fill_dep.bufferMemoryBarrierCount = 1;
  before_fill_dep.pBufferMemoryBarriers = &before_fill;
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &before_fill_dep);

  m_device->vk().vkCmdFillBuffer(cmd, buf->buffer, 0, VK_WHOLE_SIZE, 0);

  if (qfot) {
    buf->owner = QueueOwner::Copy;
    (void)pending_release(handle, buf->buffer, 0, buf->size, final_state);
  } else {
    const VkStateInfo fin = m_device->state_info(final_state);
    VkBufferMemoryBarrier2 after_fill{
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    after_fill.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    after_fill.srcAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
    after_fill.dstStageMask = fin.stage;
    after_fill.dstAccessMask = to_memory_access(fin.access);
    after_fill.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    after_fill.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    after_fill.buffer = buf->buffer;
    after_fill.offset = 0;
    after_fill.size = buf->size;
    VkDependencyInfo after_fill_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    after_fill_dep.bufferMemoryBarrierCount = 1;
    after_fill_dep.pBufferMemoryBarriers = &after_fill;
    m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &after_fill_dep);
  }

  if (m_batch_value > m_pending_wait)
    m_pending_wait = m_batch_value;
  return {m_batch_value};
}

gfx::readback_result
VulkanUploader::read_buffer(const gfx::buffer_handle handle, const u64 offset,
                            const u64 size) {
  const nx::scoped_lock lock(m_command_mutex);
  VulkanBuffer *buf = m_device->m_buffers.try_get(handle);
  if (buf == nullptr || buf->buffer == VK_NULL_HANDLE || size == 0)
    return {};

  if (!(buf->usage & gfx::buffer_usage::CopySrc)) {
    nx::loge(log_up, "read_buffer: buffer was not created with CopySrc");
    return {};
  }

  if (offset > buf->size || size > buf->size - offset) {
    nx::logw(log_up, "read_buffer: {}..{} is outside the {}-byte buffer",
             offset, offset + size, buf->size);
    return {};
  }

  flush_locked();

  Chunk *chunk = acquire_chunk(size, true);
  if (chunk == nullptr)
    return {};

  const bool on_graphics = read_on_graphics(buf->buffer, offset, size);
  const VkCommandBuffer cmd = on_graphics ? begin_graphics_cmd() : begin_cmd();
  if (cmd == VK_NULL_HANDLE)
    return {};
  u32 marker = 0;
  if (!on_graphics) {
    m_device->copy_profiler().begin_zone(cmd, "read buffer");
    marker = m_device->gpu_markers().copy_begin(cmd, "read buffer");
  }

  // On the graphics queue the frames before it wrote the source, at any stage.
  VkBufferMemoryBarrier2 before_read{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
  before_read.srcStageMask = on_graphics ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
                                         : VK_PIPELINE_STAGE_2_COPY_BIT;
  before_read.srcAccessMask =
      on_graphics ? VK_ACCESS_2_MEMORY_WRITE_BIT
                  : to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
  before_read.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
  before_read.dstAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_READ_BIT);
  before_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  before_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  before_read.buffer = buf->buffer;
  before_read.offset = offset;
  before_read.size = size;
  VkDependencyInfo before_read_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  before_read_dep.bufferMemoryBarrierCount = 1;
  before_read_dep.pBufferMemoryBarriers = &before_read;
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &before_read_dep);

  VkBufferCopy region{};
  region.srcOffset = offset;
  region.dstOffset = 0;
  region.size = size;
  m_device->vk().vkCmdCopyBuffer(cmd, buf->buffer, chunk->buffer, 1, &region);

  VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
  host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.memoryBarrierCount = 1;
  dep.pMemoryBarriers = &host;
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &dep);

  if (!on_graphics) {
    m_device->copy_profiler().end_zone();
    m_device->gpu_markers().copy_end(cmd, marker);
  }
  NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkEndCommandBuffer(cmd));
  const u64 value = ++m_value;
  if (on_graphics) {
    submit_graphics_read(cmd, value);
  } else {
    const VkSemaphoreSubmitInfo frames = frames_wait();
    submit_signal(cmd, value, &frames);
  }
  chunk->value = value;
  if (!chunk->pin)
    chunk->pin = nx::make_shared<gfx::staging_pin>();
  return {{value}, chunk->mapped, size, chunk->pin};
}

gfx::readback_result
VulkanUploader::read_texture(const gfx::texture_handle handle, const u32 mip,
                             const u32 layer) {
  const nx::scoped_lock lock(m_command_mutex);
  VulkanTexture *tex = m_device->m_textures.try_get(handle);
  if (tex == nullptr || tex->image == VK_NULL_HANDLE)
    return {};
  if (mip >= tex->mip_levels || layer >= tex->layers) {
    nx::logw(log_up,
             "read_texture: mip {} / layer {} is outside the {}-mip, "
             "{}-layer texture",
             mip, layer, tex->mip_levels, tex->layers);
    return {};
  }

  const u32 w = (tex->width >> mip) == 0 ? 1u : (tex->width >> mip);
  const u32 h = (tex->height >> mip) == 0 ? 1u : (tex->height >> mip);
  const u64 size = format_subresource_size(tex->format, w, h, 1);
  const VkImageAspectFlags aspect = to_vk_aspect(tex->format);

  flush_locked();

  Chunk *chunk = acquire_chunk(size, true);
  if (chunk == nullptr)
    return {};

  const bool on_graphics = read_on_graphics(*tex);
  const VkCommandBuffer cmd = on_graphics ? begin_graphics_cmd() : begin_cmd();
  if (cmd == VK_NULL_HANDLE)
    return {};
  u32 marker = 0;
  if (!on_graphics) {
    m_device->copy_profiler().begin_zone(cmd, "read texture");
    marker = m_device->gpu_markers().copy_begin(cmd, "read texture");
  }

  const VkStateInfo from = m_device->state_info(tex->state);
  const bool qfot = needs_ownership_transfer();
  const bool copy_state = tex->state == gfx::resource_state::CopyDst ||
                          tex->state == gfx::resource_state::CopySrc;
  const bool foreign = qfot && !on_graphics && !copy_state;
  VkImageMemoryBarrier2 to_src = whole_image_barrier(tex->image, aspect);
  to_src.srcStageMask = foreign ? VK_PIPELINE_STAGE_2_NONE : from.stage;
  to_src.srcAccessMask = foreign ? VK_ACCESS_2_NONE : from.access;
  to_src.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
  to_src.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
  to_src.oldLayout = from.layout;
  to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.imageMemoryBarrierCount = 1;
  dep.pImageMemoryBarriers = &to_src;
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &dep);

  VkBufferImageCopy copy{};
  copy.imageSubresource = {aspect, mip, layer, 1};
  copy.imageExtent = {w, h, 1};
  m_device->vk().vkCmdCopyImageToBuffer(cmd, tex->image,
                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        chunk->buffer, 1, &copy);
  tex->state = gfx::resource_state::CopySrc;
  for (GraphicsCopy &pending : m_graphics_copies)
    if (pending.image == tex->image)
      pending.old_state = gfx::resource_state::CopySrc;
  if (on_graphics)
    tex->owner = QueueOwner::Graphics;
  // Anything graphics does with it afterwards needs an acquire, and the only
  // barrier that can pair with one is the release the next frame hand-off emits
  // - so book it now rather than leaving the image stranded on this queue.
  if (qfot && tex->owner == QueueOwner::Copy) {
    ImageRelease &release = pending_release(handle, tex->image, aspect,
                                            gfx::resource_state::CopySrc);
    release.old_state = gfx::resource_state::CopySrc;
  }

  VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
  host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo host_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  host_dep.memoryBarrierCount = 1;
  host_dep.pMemoryBarriers = &host;
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &host_dep);

  if (!on_graphics) {
    m_device->copy_profiler().end_zone();
    m_device->gpu_markers().copy_end(cmd, marker);
  }
  NX_VK_DEVICE_CHECK(*m_device, m_device->vk().vkEndCommandBuffer(cmd));
  const u64 value = ++m_value;
  if (on_graphics) {
    submit_graphics_read(cmd, value);
  } else {
    const VkSemaphoreSubmitInfo frames = frames_wait();
    submit_signal(cmd, value, &frames);
  }
  chunk->value = value;
  if (!chunk->pin)
    chunk->pin = nx::make_shared<gfx::staging_pin>();
  return {{value}, chunk->mapped, size, chunk->pin};
}

bool VulkanUploader::is_complete(
    const gfx::upload_ticket ticket) const noexcept {
  return !ticket.valid() || completed_value() >= ticket.value;
}

void VulkanUploader::wait(const gfx::upload_ticket ticket) noexcept {
  if (!ticket.valid())
    return;
  {
    const nx::scoped_lock lock(m_command_mutex);
    if (ticket.value > m_value)
      flush_locked();
  }
  wait_value(ticket.value);
}

void VulkanUploader::flush() noexcept {
  NX_PROFILE_ZONE("vk::upload_flush");
  u64 value = 0;
  {
    const nx::scoped_lock lock(m_command_mutex);
    flush_locked();
    value = m_value;
  }
  wait_value(value);
  const nx::scoped_lock lock(m_command_mutex);
  reclaim_locked();
}

void VulkanUploader::forget(const VkImage image) noexcept {
  const nx::scoped_lock lock(m_command_mutex);
  nx::erase_if(m_image_acquires,
               [&](const ImageAcquire &acq) { return acq.image == image; });
  nx::erase_if(m_image_releases,
               [&](const ImageRelease &rel) { return rel.image == image; });
  nx::erase_if(m_graphics_copies,
               [&](const GraphicsCopy &copy) { return copy.image == image; });
}

void VulkanUploader::forget(const VkBuffer buffer) noexcept {
  const nx::scoped_lock lock(m_command_mutex);
  nx::erase_if(m_buffer_acquires,
               [&](const BufferAcquire &acq) { return acq.buffer == buffer; });
  nx::erase_if(m_buffer_releases,
               [&](const BufferRelease &rel) { return rel.buffer == buffer; });
  nx::erase_if(m_graphics_buffer_writes, [&](const GraphicsBufferWrite &write) {
    return write.buffer == buffer;
  });
}

void VulkanUploader::flush_batch() noexcept {
  const nx::scoped_lock lock(m_command_mutex);
  // The frame boundary is the one point where the graphics queue is about to
  // record the matching acquires, so it is the only place a release may go.
  record_releases();
  flush_locked();
}

gfx::uploader_stats VulkanUploader::stats() const noexcept {
  const nx::scoped_lock lock(m_command_mutex);
  gfx::uploader_stats s;
  s.total_submits = m_value;
  s.completed_submits = completed_value();
  s.ring_used = m_ring_head - m_ring_tail;
  s.ring_capacity = m_ring_capacity;
  s.bytes_uploaded = m_bytes_uploaded.load(std::memory_order_relaxed);
  s.extra_buffers = m_chunks.size();
  s.inflight_submits = m_inflight.size();
  return s;
}

VulkanUploader::ImageRelease &VulkanUploader::pending_release(
    const gfx::texture_handle handle, const VkImage image,
    const VkImageAspectFlags aspect, const gfx::resource_state state) {
  for (ImageRelease &release : m_image_releases)
    if (release.image == image)
      return release;
  m_image_releases.push_back({handle, image, aspect, state, state});
  return m_image_releases.back();
}

VulkanUploader::BufferRelease &VulkanUploader::pending_release(
    const gfx::buffer_handle handle, const VkBuffer buffer, const u64 offset,
    const u64 size, const gfx::resource_state state) {
  for (BufferRelease &release : m_buffer_releases) {
    if (release.buffer != buffer)
      continue;

    const u64 begin = release.offset < offset ? release.offset : offset;
    const u64 old_end = release.offset + release.size;
    const u64 new_end = offset + size;
    release.offset = begin;
    release.size = (old_end > new_end ? old_end : new_end) - begin;
    release.new_state = state;
    return release;
  }

  m_buffer_releases.push_back({handle, buffer, offset, size, state});
  return m_buffer_releases.back();
}

void VulkanUploader::record_releases() {
  if (m_image_releases.empty() && m_buffer_releases.empty())
    return;

  const VkCommandBuffer cmd = ensure_batch();
  if (cmd == VK_NULL_HANDLE)
    return;

  nx::small_vector<VkImageMemoryBarrier2, 32> barriers;
  for (const ImageRelease &release : m_image_releases) {
    // Destroying a texture the same frame it was uploaded is legal, and
    // collect_garbage has already run by the time we get here: no texture
    // means no VkImage to name in a barrier.
    VulkanTexture *tex = m_device->m_textures.try_get(release.handle);
    if (tex == nullptr)
      continue;

    const VkStateInfo from = m_device->state_info(release.old_state);
    const VkStateInfo to = m_device->state_info(release.new_state);
    VkImageMemoryBarrier2 barrier =
        whole_image_barrier(release.image, release.aspect);
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = release.old_state == gfx::resource_state::CopySrc
                                ? VK_ACCESS_2_TRANSFER_READ_BIT
                                : VK_ACCESS_2_TRANSFER_WRITE_BIT;
    // The destination half belongs to the acquire on the other queue; a
    // release names no stages of its own.
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
    barrier.dstAccessMask = VK_ACCESS_2_NONE;
    barrier.oldLayout = from.layout;
    barrier.newLayout = to.layout;
    barrier.srcQueueFamilyIndex = m_copy_family;
    barrier.dstQueueFamilyIndex = m_graphics_family;
    barriers.push_back(barrier);

    // The acquire has to repeat this transition verbatim, so it is built from
    // the same pair rather than from whatever the texture says later.
    m_image_acquires.push_back(
        {release.image, release.aspect, from.layout, release.new_state});
    tex->state = release.new_state;
    tex->owner = QueueOwner::Graphics;
  }

  nx::small_vector<VkBufferMemoryBarrier2, 16> buffer_barriers;
  for (const BufferRelease &release : m_buffer_releases) {
    VulkanBuffer *const buf = m_device->m_buffers.try_get(release.handle);
    if (buf == nullptr || buf->buffer != release.buffer)
      continue;

    VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    barrier.srcAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
    barrier.dstAccessMask = VK_ACCESS_2_NONE;
    barrier.srcQueueFamilyIndex = m_copy_family;
    barrier.dstQueueFamilyIndex = m_graphics_family;
    barrier.buffer = release.buffer;
    barrier.offset = release.offset;
    barrier.size = release.size;
    buffer_barriers.push_back(barrier);

    m_buffer_acquires.push_back(
        {release.buffer, release.offset, release.size, release.new_state});
    buf->owner = QueueOwner::Graphics;
  }

  if (!barriers.empty() || !buffer_barriers.empty()) {
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = nx::cast<u32>(barriers.size());
    dep.pImageMemoryBarriers = barriers.data();
    dep.bufferMemoryBarrierCount = nx::cast<u32>(buffer_barriers.size());
    dep.pBufferMemoryBarriers = buffer_barriers.data();
    m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &dep);
  }

  m_image_releases.clear();
  m_buffer_releases.clear();
  if (m_batch_value > m_pending_wait)
    m_pending_wait = m_batch_value;
}

void VulkanUploader::hold_for_next_frame(Chunk *const dedicated) noexcept {
  // A lower bound - the frame that gets it is not known until
  // replay_graphics_copies() - but enough to stop the ring reclaiming the
  // bytes off the copy timeline alone.
  const u64 hold = m_device->m_timeline_value + 1;
  if (hold > m_graphics_hold)
    m_graphics_hold = hold;
  if (dedicated != nullptr)
    dedicated->gfx_value = hold;
}

void VulkanUploader::replay_graphics_copies(const VkCommandBuffer cmd) {
  if (m_graphics_copies.empty() && m_graphics_buffer_writes.empty())
    return;

  // Raise the hold to the frame about to be recorded and carry it to everything
  // already stamped with the guess, or the ring could hand those bytes out
  // before this frame has read them.
  const u64 hold = m_device->m_timeline_value + 1;
  if (hold > m_graphics_hold)
    m_graphics_hold = hold;
  for (Marker &marker : m_markers)
    if (marker.gfx_value != 0 && marker.gfx_value < m_graphics_hold)
      marker.gfx_value = m_graphics_hold;
  for (Chunk &chunk : m_chunks)
    if (chunk.gfx_value != 0 && chunk.gfx_value < m_graphics_hold)
      chunk.gfx_value = m_graphics_hold;

  // One transition per image, not per record: the first barrier moves it out
  // of its shader-read layout, so a second claiming the same oldLayout would
  // be describing a layout the image is no longer in.
  nx::small_vector<VkImageMemoryBarrier2, 8> pre;
  nx::small_vector<VkImageMemoryBarrier2, 8> post;
  for (const GraphicsCopy &copy : m_graphics_copies) {
    if (m_device->m_textures.try_get(copy.handle) == nullptr)
      continue;
    bool seen = false;
    for (const VkImageMemoryBarrier2 &barrier : pre)
      seen = seen || barrier.image == copy.image;
    if (seen)
      continue;

    const VkStateInfo from = m_device->state_info(copy.old_state);
    const VkStateInfo to = m_device->state_info(copy.new_state);
    // Everything here is one family's, so no ownership changes hands. The
    // first scope reaches back over every graphics submit before this one,
    // which is what keeps an earlier frame's sampling off these texels.
    VkImageMemoryBarrier2 in = whole_image_barrier(copy.image, copy.aspect);
    in.srcStageMask = from.stage;
    in.srcAccessMask = from.access;
    in.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    in.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    in.oldLayout = from.layout;
    in.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre.push_back(in);

    VkImageMemoryBarrier2 out = whole_image_barrier(copy.image, copy.aspect);
    out.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    out.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    out.dstStageMask = to.stage;
    out.dstAccessMask = to.access;
    out.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    out.newLayout = to.layout;
    post.push_back(out);
  }

  if (!pre.empty()) {
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = nx::cast<u32>(pre.size());
    dep.pImageMemoryBarriers = pre.data();
    m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &dep);

    for (const GraphicsCopy &copy : m_graphics_copies)
      if (m_device->m_textures.try_get(copy.handle) != nullptr)
        m_device->vk().vkCmdCopyBufferToImage(
            cmd, copy.buffer, copy.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            nx::cast<u32>(copy.regions.size()), copy.regions.data());

    dep.imageMemoryBarrierCount = nx::cast<u32>(post.size());
    dep.pImageMemoryBarriers = post.data();
    m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &dep);
  }
  replay_buffer_writes(cmd);

  if (m_markers.empty() || m_markers.back().head != m_ring_head)
    m_markers.push_back({m_ring_head, m_value, m_graphics_hold});
  else if (m_graphics_hold > m_markers.back().gfx_value)
    m_markers.back().gfx_value = m_graphics_hold;

  m_graphics_copies.clear();
  m_graphics_buffer_writes.clear();
  m_graphics_hold = 0;
}

void VulkanUploader::replay_buffer_writes(const VkCommandBuffer cmd) {
  nx::small_vector<const GraphicsBufferWrite *, 8> live;
  for (const GraphicsBufferWrite &write : m_graphics_buffer_writes) {
    const VulkanBuffer *const buf = m_device->m_buffers.try_get(write.handle);
    if (buf != nullptr && buf->buffer == write.buffer)
      live.push_back(&write);
  }
  if (live.empty())
    return;

  // Reaches back over every graphics submit before this one, which is what
  // keeps an earlier frame's reads and writes off these bytes.
  VkMemoryBarrier2 order{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  order.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  order.srcAccessMask = to_memory_access(VK_ACCESS_2_MEMORY_WRITE_BIT);
  order.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  order.dstAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
  VkDependencyInfo order_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  order_dep.memoryBarrierCount = 1;
  order_dep.pMemoryBarriers = &order;
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &order_dep);

  VkMemoryBarrier2 in_turn{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  in_turn.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  in_turn.srcAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
  in_turn.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  in_turn.dstAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
  VkDependencyInfo in_turn_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  in_turn_dep.memoryBarrierCount = 1;
  in_turn_dep.pMemoryBarriers = &in_turn;

  nx::small_vector<VkBufferMemoryBarrier2, 8> after;
  usize since = 0;
  for (usize i = 0; i < live.size(); ++i) {
    const GraphicsBufferWrite &write = *live[i];
    const u64 begin = write.region.dstOffset;
    const u64 end = begin + write.region.size;
    for (usize j = since; j < i; ++j) {
      const VkBufferCopy &earlier = live[j]->region;
      if (live[j]->buffer == write.buffer &&
          begin < earlier.dstOffset + earlier.size && earlier.dstOffset < end) {
        m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &in_turn_dep);
        since = i;
        break;
      }
    }

    if (write.staging != VK_NULL_HANDLE)
      m_device->vk().vkCmdCopyBuffer(cmd, write.staging, write.buffer, 1,
                                     &write.region);
    else
      m_device->vk().vkCmdFillBuffer(cmd, write.buffer, 0, VK_WHOLE_SIZE, 0);

    const VkStateInfo to = m_device->state_info(write.new_state);
    VkBufferMemoryBarrier2 out{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    out.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    out.srcAccessMask = to_memory_access(VK_ACCESS_2_TRANSFER_WRITE_BIT);
    out.dstStageMask = to.stage;
    out.dstAccessMask = to_memory_access(to.access);
    out.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    out.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    out.buffer = write.buffer;
    out.offset = begin;
    out.size = write.region.size;
    after.push_back(out);
  }

  VkDependencyInfo after_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  after_dep.bufferMemoryBarrierCount = nx::cast<u32>(after.size());
  after_dep.pBufferMemoryBarriers = after.data();
  m_device->vk().vkCmdPipelineBarrier2KHR(cmd, &after_dep);
}

u64 VulkanUploader::record_acquires(const VkCommandBuffer graphics_cmd) {
  const nx::scoped_lock lock(m_command_mutex);
  // flush_batch() and this call used to be separate critical sections. An
  // update-thread upload could then open a new batch and publish its future
  // timeline value between them, making the graphics queue wait on work that
  // had not been submitted. Fold any such upload into this hand-off.
  record_releases();
  flush_locked();
  if (m_pending_wait == 0 && m_graphics_copies.empty() &&
      m_graphics_buffer_writes.empty())
    return 0;

  nx::small_vector<VkImageMemoryBarrier2, 32> images;
  for (const ImageAcquire &acq : m_image_acquires) {
    const VkStateInfo dst = m_device->state_info(acq.new_state);
    VkImageMemoryBarrier2 barrier = whole_image_barrier(acq.image, acq.aspect);
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
    barrier.srcAccessMask = VK_ACCESS_2_NONE;
    barrier.dstStageMask = dst.stage;
    barrier.dstAccessMask = dst.access;
    barrier.oldLayout = acq.old_layout;
    barrier.newLayout = dst.layout;
    barrier.srcQueueFamilyIndex = m_copy_family;
    barrier.dstQueueFamilyIndex = m_graphics_family;
    images.push_back(barrier);
  }

  nx::small_vector<VkBufferMemoryBarrier2, 16> buffers;
  for (const BufferAcquire &acq : m_buffer_acquires) {
    const VkStateInfo dst = m_device->state_info(acq.new_state);
    VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
    barrier.srcAccessMask = VK_ACCESS_2_NONE;
    barrier.dstStageMask = dst.stage;
    barrier.dstAccessMask = to_memory_access(dst.access);
    barrier.srcQueueFamilyIndex = m_copy_family;
    barrier.dstQueueFamilyIndex = m_graphics_family;
    barrier.buffer = acq.buffer;
    barrier.offset = acq.offset;
    barrier.size = acq.size;
    buffers.push_back(barrier);
  }

  if (!images.empty() || !buffers.empty()) {
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = nx::cast<u32>(images.size());
    dep.pImageMemoryBarriers = images.data();
    dep.bufferMemoryBarrierCount = nx::cast<u32>(buffers.size());
    dep.pBufferMemoryBarriers = buffers.data();
    m_device->vk().vkCmdPipelineBarrier2KHR(graphics_cmd, &dep);
  }

  // After the acquires, so an image this frame is taking ownership of is not
  // also being patched here - a texture is only ever in one of the two lists.
  replay_graphics_copies(graphics_cmd);

  const u64 wait = m_pending_wait;
  m_image_acquires.clear();
  m_buffer_acquires.clear();
  m_pending_wait = 0;
  return wait;
}

void VulkanUploader::reclaim() noexcept {
  const nx::scoped_lock lock(m_command_mutex);
  reclaim_locked();
  // Only here: every other caller of reclaim_locked may hold a Chunk pointer.
  usize kept = 0;
  for (usize i = 0; i < m_chunks.size(); ++i) {
    Chunk &chunk = m_chunks[i];
    chunk.idle_reclaims = chunk.idle() ? chunk.idle_reclaims + 1 : 0;
    if (chunk.idle_reclaims >= CHUNK_IDLE_RECLAIMS) {
      vmaDestroyBuffer(m_allocator, chunk.buffer, chunk.alloc);
      continue;
    }
    if (kept != i)
      m_chunks[kept] = std::move(chunk);
    ++kept;
  }
  m_chunks.resize(kept);
}

} // namespace nx::gfx::detail

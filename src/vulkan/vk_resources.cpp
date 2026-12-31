
#include "src/barrier_range.h"
#include "src/texture_part.h"
#include "src/vulkan/vk_device.h"

#include "core/foundation/diagnostics/diagnostic.h"
#include "core/foundation/diagnostics/log.h"
#include "core/foundation/diagnostics/profiler.h"

#include <cstring>

namespace nx::gfx::detail {
namespace {

VmaMemoryUsage to_vma_usage(const gfx::memory_usage usage) noexcept {
  switch (usage) {
  case gfx::memory_usage::Upload:
  case gfx::memory_usage::Readback:
    return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
  default:
    return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  }
}

VmaAllocationCreateFlags to_vma_flags(const gfx::memory_usage usage,
                                      const bool persistently_mapped) noexcept {
  VmaAllocationCreateFlags flags = 0;
  if (usage == gfx::memory_usage::Upload)
    flags |= VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
  else if (usage == gfx::memory_usage::Readback)
    flags |= VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
  if (persistently_mapped)
    flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT;
  return flags;
}

} // namespace

namespace {

/// Attachment and storage views cannot use a CUBE type; they address the
/// faces as an array instead.
[[nodiscard]] VkImageViewCreateInfo flat_view_info(const VulkanTexture &texture,
                                                   const u32 mip) noexcept {
  VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  info.image = texture.image;
  info.viewType = texture.dimension == gfx::texture_dimension::Tex3D
                      ? VK_IMAGE_VIEW_TYPE_3D
                  : texture.layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                       : VK_IMAGE_VIEW_TYPE_2D;
  info.format = to_vk_format(texture.format);
  info.subresourceRange.aspectMask = to_vk_aspect(texture.format);
  info.subresourceRange.baseMipLevel = mip;
  info.subresourceRange.levelCount = 1;
  info.subresourceRange.layerCount = texture.layers;
  return info;
}

} // namespace

VkImageViewCreateInfo sampled_view_info(const VulkanTexture &texture,
                                        const u32 base_mip) noexcept {
  VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  info.image = texture.image;
  info.viewType = to_vk_view_type(texture.dimension);
  info.format = to_vk_format(texture.format);
  info.subresourceRange.aspectMask = to_vk_aspect(texture.format);
  info.subresourceRange.baseMipLevel = base_mip;
  info.subresourceRange.levelCount = texture.mip_levels - base_mip;
  info.subresourceRange.layerCount = texture.layers;
  return info;
}

VkImageViewCreateInfo storage_view_info(const VulkanTexture &texture,
                                        const u32 mip) noexcept {
  return flat_view_info(texture, mip);
}

namespace {

/// @p part of @p texture as a view of @p kind, one layer of it being 2D.
[[nodiscard]] VkImageViewCreateInfo
part_view_info(const VulkanTexture &texture, const ViewKind kind,
               const gfx::texture_part part) noexcept {
  VkImageViewCreateInfo info = kind == ViewKind::Sampled
                                   ? sampled_view_info(texture, 0)
                                   : flat_view_info(texture, 0);
  if (part.mip != gfx::texture_part::ALL) {
    info.subresourceRange.baseMipLevel = part.mip;
    info.subresourceRange.levelCount = 1;
  }
  if (part.layer != gfx::texture_part::ALL) {
    info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    info.subresourceRange.baseArrayLayer = part.layer;
    info.subresourceRange.layerCount = 1;
  }
  return info;
}

} // namespace

const VulkanPartView *
VulkanDevice::part_view(VulkanTexture &texture, const ViewKind kind,
                        const gfx::texture_part part) noexcept {
  for (const VulkanPartView &made : texture.parts)
    if (made.kind == kind && made.part == part)
      return &made;

  const VkImageViewCreateInfo info = part_view_info(texture, kind, part);
  VulkanPartView made{.kind = kind, .part = part};
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateImageView(m_device, &info, nullptr,
                                                       &made.view)) !=
      VK_SUCCESS)
    return nullptr;
  if (kind != ViewKind::Attachment) {
    made.slot = kind == ViewKind::Storage ? alloc_rw_slot() : alloc_part_slot();
    if (made.slot == BINDLESS_INVALID_INDEX) {
      m_vk.vkDestroyImageView(m_device, made.view, nullptr);
      return nullptr;
    }
    write_image_descriptor(kind, made.slot, info, made.view);
  }
  set_object_name(vk_handle_value(made.view), VK_OBJECT_TYPE_IMAGE_VIEW,
                  nx::format("{}.mip{}.layer{}", texture.name,
                             nx::cast<i32>(part.mip),
                             nx::cast<i32>(part.layer)));
  texture.parts.push_back(made);
  return &texture.parts.back();
}

bool VulkanDevice::create_texture_views(VulkanTexture &texture,
                                        const nx::string_view name) {
  const auto make_view = [&](const VkImageViewCreateInfo &info,
                             VkImageView &out) -> bool {
    return NX_VK_DEVICE_CHECK(
               *this, m_vk.vkCreateImageView(m_device, &info, nullptr, &out)) ==
           VK_SUCCESS;
  };

  if (texture.usage & gfx::texture_usage::Sampled) {
    if (texture.mip_levels == 0)
      return false;
    const u32 base_mip =
        nx::min(texture.sampled_base_mip, texture.mip_levels - 1u);
    if (!make_view(sampled_view_info(texture, base_mip), texture.srv))
      return false;
    set_object_name(vk_handle_value(texture.srv), VK_OBJECT_TYPE_IMAGE_VIEW,
                    nx::format("{}.sampled", name));
  }

  if (texture.usage &
      (gfx::texture_usage::RenderTarget | gfx::texture_usage::DepthStencil |
       gfx::texture_usage::Transient)) {
    if (!make_view(flat_view_info(texture, 0), texture.rtv))
      return false;
    set_object_name(vk_handle_value(texture.rtv), VK_OBJECT_TYPE_IMAGE_VIEW,
                    nx::format("{}.attachment", name));
  }

  if (texture.usage & gfx::texture_usage::Storage) {
    for (u32 mip = 0; mip < texture.mip_levels; ++mip) {
      VkImageView uav = VK_NULL_HANDLE;
      if (!make_view(storage_view_info(texture, mip), uav))
        return false;
      texture.uavs.push_back(uav);
      set_object_name(vk_handle_value(uav), VK_OBJECT_TYPE_IMAGE_VIEW,
                      nx::format("{}.storage.mip{}", name, mip));
    }
  }

  return true;
}

namespace {

[[nodiscard]] VkImageCreateInfo
to_image_create_info(const gfx::texture_desc &desc) noexcept {
  const bool is_cube = desc.dimension == gfx::texture_dimension::TexCube;
  const bool is_3d = desc.dimension == gfx::texture_dimension::Tex3D;

  VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  info.imageType = to_vk_image_type(desc.dimension);
  info.format = to_vk_format(desc.format);
  info.extent = {desc.width, desc.height, is_3d ? desc.depth_or_layers : 1};
  info.mipLevels = desc.mip_levels;
  info.arrayLayers = is_3d ? 1 : desc.depth_or_layers;
  info.samples = nx::cast<VkSampleCountFlagBits>(
      desc.sample_count == 0 ? 1 : desc.sample_count);
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = to_vk_image_usage(desc.usage, desc.format);
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (is_cube)
    info.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  return info;
}

} // namespace

gfx::texture_handle
VulkanDevice::create_texture(const gfx::texture_desc &desc) {
  NX_PROFILE_ZONE("vk::create_texture");
  if (desc.format == gfx::format::Unknown || desc.width == 0 ||
      desc.height == 0) {
    nx::loge(nx::log::rhi, "create_texture('{}'): invalid format or extent",
             desc.name);
    return {};
  }

  const VkImageCreateInfo info = to_image_create_info(desc);

  VmaAllocationCreateInfo alloc_info{};
  alloc_info.usage = to_vma_usage(desc.memory);
  alloc_info.flags = to_vma_flags(desc.memory, false);
  if (desc.usage & gfx::texture_usage::Transient)
    alloc_info.preferredFlags = VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;

  VulkanTexture texture;
  if (NX_VK_DEVICE_CHECK(
          *this, vmaCreateImage(m_allocator, &info, &alloc_info, &texture.image,
                                &texture.allocation, nullptr)) != VK_SUCCESS) {
    nx::loge(nx::log::rhi, "create_texture('{}'): allocation failed",
             desc.name);
    return {};
  }
  {
    const nx::string allocation_name(desc.name);
    vmaSetAllocationName(m_allocator, texture.allocation,
                         allocation_name.c_str());
  }

  texture.format = desc.format;
  texture.dimension = desc.dimension;
  texture.width = desc.width;
  texture.height = desc.height;
  texture.depth = info.extent.depth;
  texture.mip_levels = desc.mip_levels;
  texture.sampled_base_mip =
      desc.mip_levels > 0 ? nx::min(desc.sampled_base_mip, desc.mip_levels - 1u)
                          : 0u;
  texture.layers = info.arrayLayers;
  texture.usage = desc.usage;
  texture.image_usage = info.usage;
  texture.image_flags = info.flags;
  texture.samples = nx::cast<u32>(info.samples);
  texture.state = gfx::resource_state::Undefined;
  texture.owns_image = true;

  if (!create_texture_views(texture, desc.name)) {
    for (const VkImageView view : texture.uavs)
      m_vk.vkDestroyImageView(m_device, view, nullptr);
    if (texture.srv != VK_NULL_HANDLE)
      m_vk.vkDestroyImageView(m_device, texture.srv, nullptr);
    if (texture.rtv != VK_NULL_HANDLE)
      m_vk.vkDestroyImageView(m_device, texture.rtv, nullptr);
    vmaDestroyImage(m_allocator, texture.image, texture.allocation);
    return {};
  }

  texture.name = nx::string(desc.name);
  VmaAllocationInfo allocation_info{};
  vmaGetAllocationInfo(m_allocator, texture.allocation, &allocation_info);
  const gfx::texture_handle handle = m_textures.insert(std::move(texture));
  VulkanTexture &stored = *m_textures.try_get(handle);
  if (!claim_texture_slot(handle, stored))
    return {};
  m_ledger.created(gfx::gpu_resource_kind::Texture, handle.raw(),
                   allocation_info.size, desc.name);
  set_object_name(vk_handle_value(stored.image), VK_OBJECT_TYPE_IMAGE,
                  desc.name);

  if (stored.srv != VK_NULL_HANDLE)
    write_texture_descriptor(nx::cast<u32>(handle.index()), stored);
  for (u32 mip = 0; mip < stored.uavs.size(); ++mip) {
    const u32 slot = alloc_rw_slot();
    if (slot == BINDLESS_INVALID_INDEX) {
      nx::loge(nx::log::rhi, "'{}': out of rw-texture slots, destroying",
               desc.name);
      destroy_texture_now(stored);
      m_textures.erase(handle);
      return {};
    }
    stored.uav_indices.push_back(slot);
    write_rw_texture_descriptor(slot, stored, mip);
  }

  return handle;
}

gfx::texture_handle
VulkanDevice::wrap_texture(const gfx::vk::wrapped_image &image) {
  // Uploads hand images between the copy and graphics families; an image
  // shared with both must never take part.
  constexpr gfx::texture_usage_flags wrappable =
      gfx::texture_usage::Sampled | gfx::texture_usage::CopySrc;
  if (image.image == VK_NULL_HANDLE || image.format == gfx::format::Unknown ||
      image.width == 0 || image.height == 0 ||
      !image.usage.has(gfx::texture_usage::Sampled) ||
      (image.usage & ~wrappable).any()) {
    nx::loge(nx::log::rhi,
             "wrap('{}'): needs an image, a format, an extent and sampled "
             "usage, and takes only sampled and copy-source usage",
             image.name);
    return {};
  }

  VulkanTexture texture;
  texture.image = image.image;
  texture.format = image.format;
  texture.width = image.width;
  texture.height = image.height;
  texture.usage = image.usage;
  texture.image_usage = to_vk_image_usage(image.usage, image.format);
  texture.state = image.state;
  texture.owns_image = false;
  if (!create_texture_views(texture, image.name)) {
    if (texture.srv != VK_NULL_HANDLE)
      m_vk.vkDestroyImageView(m_device, texture.srv, nullptr);
    return {};
  }
  texture.release = image.release;
  texture.release_user = image.user;

  texture.name = nx::string(image.name);
  const gfx::texture_handle handle = m_textures.insert(std::move(texture));
  VulkanTexture &stored = *m_textures.try_get(handle);
  if (!claim_texture_slot(handle, stored))
    return {};
  m_ledger.created(gfx::gpu_resource_kind::Texture, handle.raw(), 0,
                   image.name);
  set_object_name(vk_handle_value(stored.image), VK_OBJECT_TYPE_IMAGE,
                  image.name);
  write_texture_descriptor(nx::cast<u32>(handle.index()), stored);
  return handle;
}

gfx::memory_requirements
VulkanDevice::texture_requirements(const gfx::texture_desc &desc) const {
  const VkImageCreateInfo info = to_image_create_info(desc);

  VkImage image = VK_NULL_HANDLE;
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateImage(m_device, &info, nullptr,
                                                   &image)) != VK_SUCCESS)
    return {};

  VkMemoryRequirements result{};
  m_vk.vkGetImageMemoryRequirements(m_device, image, &result);
  m_vk.vkDestroyImage(m_device, image, nullptr);

  return gfx::memory_requirements{
      .size = result.size,
      .alignment = result.alignment,
      .memory_type_bits = result.memoryTypeBits,
  };
}

gfx::heap_handle VulkanDevice::create_heap(const gfx::heap_desc &desc) {
  NX_PROFILE_ZONE("vk::create_heap");
  if (desc.size == 0) {
    nx::loge(nx::log::rhi, "create_heap('{}'): zero size", desc.name);
    return {};
  }

  VkMemoryRequirements requirements{};
  requirements.size = desc.size;
  requirements.alignment = desc.alignment < 1 ? 1 : desc.alignment;
  requirements.memoryTypeBits = desc.memory_type_bits;

  VmaAllocationCreateInfo alloc_info{};
  alloc_info.usage = VMA_MEMORY_USAGE_UNKNOWN;
  alloc_info.flags = to_vma_flags(desc.memory, false);
  switch (desc.memory) {
  case gfx::memory_usage::Upload:
    alloc_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    break;
  case gfx::memory_usage::Readback:
    alloc_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    break;
  default:
    alloc_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    break;
  }

  VulkanHeap heap;
  heap.size = desc.size;
  if (NX_VK_DEVICE_CHECK(*this, vmaAllocateMemory(m_allocator, &requirements,
                                                  &alloc_info, &heap.allocation,
                                                  nullptr)) != VK_SUCCESS) {
    nx::loge(nx::log::rhi, "create_heap('{}'): {} KiB allocation failed",
             desc.name, desc.size / 1024);
    return {};
  }
  {
    const nx::string allocation_name(desc.name);
    vmaSetAllocationName(m_allocator, heap.allocation, allocation_name.c_str());
  }
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  const gfx::heap_handle handle = m_heaps.insert(std::move(heap));
  m_ledger.created(gfx::gpu_resource_kind::MemoryHeap, handle.raw(), desc.size,
                   desc.name);
  return handle;
}

void VulkanDevice::destroy_heap(const gfx::heap_handle handle) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  if (!m_heaps.contains(handle))
    return;
  retire({.heap = handle});
}

gfx::texture_handle
VulkanDevice::create_texture_in_heap(const gfx::texture_desc &desc,
                                     const gfx::heap_handle heap_handle,
                                     const u64 offset) {
  NX_PROFILE_ZONE("vk::create_texture_in_heap");
  const VulkanHeap *heap = m_heaps.try_get(heap_handle);
  if (heap == nullptr || desc.format == gfx::format::Unknown ||
      desc.width == 0 || desc.height == 0) {
    nx::loge(nx::log::rhi,
             "create_texture_in_heap('{}'): invalid heap or extent", desc.name);
    return {};
  }

  const VkImageCreateInfo info = to_image_create_info(desc);

  VulkanTexture texture;
  if (NX_VK_DEVICE_CHECK(*this, vmaCreateAliasingImage2(
                                    m_allocator, heap->allocation, offset,
                                    &info, &texture.image)) != VK_SUCCESS) {
    nx::loge(nx::log::rhi,
             "create_texture_in_heap('{}'): binding at offset {} failed",
             desc.name, offset);
    return {};
  }

  texture.format = desc.format;
  texture.dimension = desc.dimension;
  texture.width = desc.width;
  texture.height = desc.height;
  texture.depth = info.extent.depth;
  texture.mip_levels = desc.mip_levels;
  texture.sampled_base_mip =
      desc.mip_levels > 0 ? nx::min(desc.sampled_base_mip, desc.mip_levels - 1u)
                          : 0u;
  texture.layers = info.arrayLayers;
  texture.usage = desc.usage;
  texture.image_usage = info.usage;
  texture.image_flags = info.flags;
  texture.samples = nx::cast<u32>(info.samples);
  texture.state = gfx::resource_state::Undefined;
  texture.owns_image = true;
  texture.allocation = VK_NULL_HANDLE;

  if (!create_texture_views(texture, desc.name)) {
    for (const VkImageView view : texture.uavs)
      m_vk.vkDestroyImageView(m_device, view, nullptr);
    if (texture.srv != VK_NULL_HANDLE)
      m_vk.vkDestroyImageView(m_device, texture.srv, nullptr);
    if (texture.rtv != VK_NULL_HANDLE)
      m_vk.vkDestroyImageView(m_device, texture.rtv, nullptr);
    m_vk.vkDestroyImage(m_device, texture.image, nullptr);
    return {};
  }

  texture.name = nx::string(desc.name);
  const gfx::texture_handle handle = m_textures.insert(std::move(texture));
  VulkanTexture &stored = *m_textures.try_get(handle);
  if (!claim_texture_slot(handle, stored))
    return {};
  m_ledger.created(gfx::gpu_resource_kind::Texture, handle.raw(), 0, desc.name);
  set_object_name(vk_handle_value(stored.image), VK_OBJECT_TYPE_IMAGE,
                  desc.name);

  if (stored.srv != VK_NULL_HANDLE)
    write_texture_descriptor(nx::cast<u32>(handle.index()), stored);
  for (u32 mip = 0; mip < stored.uavs.size(); ++mip) {
    const u32 slot = alloc_rw_slot();
    if (slot == BINDLESS_INVALID_INDEX) {
      nx::loge(nx::log::rhi, "'{}': out of rw-texture slots, destroying",
               desc.name);
      destroy_texture_now(stored);
      m_textures.erase(handle);
      return {};
    }
    stored.uav_indices.push_back(slot);
    write_rw_texture_descriptor(slot, stored, mip);
  }

  return handle;
}

void VulkanDevice::destroy_texture(const gfx::texture_handle handle) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  if (!m_textures.contains(handle))
    return;
  retire({.texture = handle});
}

bool VulkanDevice::replace_texture(const gfx::texture_handle target,
                                   const gfx::texture_handle replacement) {
  if (!target.valid() || !replacement.valid() || target == replacement ||
      !m_textures.contains(target) || !m_textures.contains(replacement))
    return false;

  const VulkanTexture *const held = m_textures.try_get(target);
  const VulkanTexture *const fresh = m_textures.try_get(replacement);
  if (held == nullptr || fresh == nullptr || held->usage != fresh->usage ||
      held->usage.has(gfx::texture_usage::Storage))
    return false;

  {
    const nx::scoped_lock<nx::mutex> collecting(m_garbage_lock);
    if (!m_pending_replaces.empty() || m_retire_hold > m_retire_released + 1) {
      m_pending_replaces.push_back(
          {.target = target,
           .replacement = replacement,
           .after = m_retire_hold == 0 ? 0 : m_retire_hold - 1});
      return true;
    }
  }
  return swap_texture(target, replacement);
}

bool VulkanDevice::swap_texture(
    const gfx::texture_handle target,
    const gfx::texture_handle replacement) noexcept {
  // Submitted frames may sample target's slot, which is about to name an
  // image they never waited for.
  wait_submitted();
  const nx::scoped_lock<nx::mutex> collecting(m_garbage_lock);
  VulkanTexture *const held = m_textures.try_get(target);
  VulkanTexture *const fresh = m_textures.try_get(replacement);
  if (held == nullptr || fresh == nullptr ||
      device_status() == gfx::gpu_device_status::Lost)
    return false;
  std::swap(*held, *fresh);
  for (PendingTextureView &pending : m_pending_texture_views)
    if (pending.texture == target)
      pending.texture = replacement;
    else if (pending.texture == replacement)
      pending.texture = target;
  if (held->srv != VK_NULL_HANDLE)
    write_texture_descriptor(nx::cast<u32>(target.index()), *held);

  // replacement now owns the old target allocation. Its handle was never
  // published, so it is safe to consume through the normal deferred path.
  retire({.texture = replacement});
  return true;
}

void VulkanDevice::apply_replacements() noexcept {
  nx::small_vector<PendingReplace, 4> due;
  {
    const nx::scoped_lock<nx::mutex> collecting(m_garbage_lock);
    while (!m_pending_replaces.empty() &&
           m_pending_replaces.front().after <= m_retire_released) {
      due.push_back(m_pending_replaces.front());
      m_pending_replaces.erase(m_pending_replaces.begin());
    }
  }
  for (const PendingReplace &pending : due)
    if (!swap_texture(pending.target, pending.replacement))
      destroy_texture(pending.replacement);
}

bool VulkanDevice::set_texture_view_base_mip(const gfx::texture_handle handle,
                                             u32 base_mip) {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  VulkanTexture *const tex = m_textures.try_get(handle);
  if (tex == nullptr || !(tex->usage & gfx::texture_usage::Sampled) ||
      tex->image == VK_NULL_HANDLE)
    return false;
  if (tex->mip_levels == 0)
    return false;
  if (base_mip >= tex->mip_levels)
    base_mip = tex->mip_levels - 1u;
  bool has_pending = false;
  for (auto pending = m_pending_texture_views.rbegin();
       pending != m_pending_texture_views.rend(); ++pending) {
    if (pending->texture != handle)
      continue;
    has_pending = true;
    if (pending->base_mip == base_mip)
      return true;
    break;
  }
  if (!has_pending && tex->sampled_base_mip == base_mip)
    return true;

  const VkImageViewCreateInfo info = sampled_view_info(*tex, base_mip);
  VkImageView view = VK_NULL_HANDLE;
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateImageView(m_device, &info, nullptr,
                                                       &view)) != VK_SUCCESS)
    return false;
  set_object_name(
      vk_handle_value(view), VK_OBJECT_TYPE_IMAGE_VIEW,
      nx::format("texture {} sampled mip {}", handle.raw(), base_mip));

  // The bindless set is update-after-bind: an already submitted frame may see
  // an in-place descriptor update. Publishing a view that exposes the mip just
  // queued for upload would therefore let that older frame sample undefined
  // texels. Retain the new view until the graphics frame containing the upload
  // has completed; collect_garbage publishes it at that safe boundary.
  m_pending_texture_views.push_back(
      {handle, view,
       m_timeline_value == ~u64{0} ? ~u64{0} : m_timeline_value + 1u,
       base_mip});
  return true;
}

const VulkanTexture *
VulkanDevice::texture(const gfx::texture_handle handle) const noexcept {
  return m_textures.try_get(handle);
}

gfx::texture_usage_flags
VulkanDevice::texture_usage(const gfx::texture_handle handle) const noexcept {
  const VulkanTexture *texture = m_textures.try_get(handle);
  return texture != nullptr ? texture->usage : gfx::texture_usage::None;
}

VulkanTexture *
VulkanDevice::texture_mut(const gfx::texture_handle handle) noexcept {
  return m_textures.try_get(handle);
}

gfx::resource_state
VulkanDevice::texture_state(const gfx::texture_handle handle) const noexcept {
  const VulkanTexture *texture = m_textures.try_get(handle);
  return texture != nullptr ? texture->state : gfx::resource_state::Undefined;
}

gfx::texture_part_counts
VulkanDevice::part_counts(const gfx::texture_handle handle) const noexcept {
  const VulkanTexture *texture = m_textures.try_get(handle);
  return texture != nullptr
             ? gfx::texture_part_counts{texture->mip_levels, texture->layers}
             : gfx::texture_part_counts{};
}

void VulkanDevice::set_texture_state(const gfx::texture_handle handle,
                                     const gfx::resource_state state) noexcept {
  if (VulkanTexture *texture = m_textures.try_get(handle))
    texture->state = state;
}

gfx::buffer_handle VulkanDevice::create_buffer(const gfx::buffer_desc &desc) {
  if ((desc.usage & gfx::buffer_usage::AccelerationStructureInput) &&
      !m_caps.acceleration_structures) {
    nx::loge(nx::log::rhi,
             "create_buffer('{}'): the device has no acceleration structures",
             desc.name);
    return {};
  }
  return create_buffer(desc, 0);
}

gfx::buffer_handle
VulkanDevice::create_buffer(const gfx::buffer_desc &desc,
                            const VkBufferUsageFlags extra_usage) {
  if (desc.size == 0) {
    nx::loge(nx::log::rhi, "create_buffer('{}'): zero size", desc.name);
    return {};
  }

  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  gfx::buffer_usage_flags usage = desc.usage;
  const bool constants = (usage & gfx::buffer_usage::Uniform) &&
                         (usage & gfx::buffer_usage::DeviceAddress);
  // The constants' descriptor spans CONSTANTS_BYTES from wherever it is put,
  // and may not run past the buffer.
  info.size = desc.size + (constants ? CONSTANTS_BYTES : 0u);
  if (m_indirect_bounce != VK_NULL_HANDLE &&
      (usage & gfx::buffer_usage::Indirect))
    usage |= gfx::buffer_usage::CopySrc | gfx::buffer_usage::CopyDst;
  info.usage = to_vk_buffer_usage(usage) | extra_usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo alloc_info{};
  alloc_info.usage = to_vma_usage(desc.memory);
  alloc_info.flags = to_vma_flags(desc.memory, desc.persistently_mapped);

  VulkanBuffer buffer;
  VmaAllocationInfo allocation_info{};
  if (NX_VK_DEVICE_CHECK(*this,
                         vmaCreateBuffer(m_allocator, &info, &alloc_info,
                                         &buffer.buffer, &buffer.allocation,
                                         &allocation_info)) != VK_SUCCESS) {
    nx::loge(nx::log::rhi, "create_buffer('{}'): allocation failed ({} bytes)",
             desc.name, desc.size);
    return {};
  }
  {
    const nx::string allocation_name(desc.name);
    vmaSetAllocationName(m_allocator, buffer.allocation,
                         allocation_name.c_str());
  }

  buffer.size = desc.size;
  buffer.usage = usage;
  buffer.mapped =
      desc.persistently_mapped ? allocation_info.pMappedData : nullptr;

  if (desc.usage & gfx::buffer_usage::DeviceAddress) {
    VkBufferDeviceAddressInfo address_info{
        VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address_info.buffer = buffer.buffer;
    buffer.device_address =
        m_vk.vkGetBufferDeviceAddressKHR(m_device, &address_info);
  }
  if (constants && !create_constants_set(buffer)) {
    nx::loge(nx::log::rhi, "create_buffer('{}'): no set for its constants",
             desc.name);
    destroy_constants_set(buffer);
    vmaDestroyBuffer(m_allocator, buffer.buffer, buffer.allocation);
    return {};
  }

  gfx::buffer_handle handle;
  {
    const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
    handle = m_buffers.insert(VulkanBuffer(buffer));
  }
  if (constants)
    m_constant_buffers.add(buffer.device_address, desc.size, handle);
  m_ledger.created(gfx::gpu_resource_kind::Buffer, handle.raw(),
                   allocation_info.size, desc.name);
  set_object_name(vk_handle_value(buffer.buffer), VK_OBJECT_TYPE_BUFFER,
                  desc.name);
  return handle;
}

bool VulkanDevice::create_constants_set(VulkanBuffer &buffer) {
  if (m_routes.descriptor_heap)
    return true;
  const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1};
  VkDescriptorPoolCreateInfo pool{
      VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool.maxSets = 1;
  pool.poolSizeCount = 1;
  pool.pPoolSizes = &size;
  NX_VK_DEVICE_TRY(*this, m_vk.vkCreateDescriptorPool(m_device, &pool, nullptr,
                                                      &buffer.constants_pool));
  VkDescriptorSetAllocateInfo set{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  set.descriptorPool = buffer.constants_pool;
  set.descriptorSetCount = 1;
  set.pSetLayouts = &m_bindless.constants_layout;
  NX_VK_DEVICE_TRY(
      *this, m_vk.vkAllocateDescriptorSets(m_device, &set, &buffer.constants));
  const VkDescriptorBufferInfo range{buffer.buffer, 0, CONSTANTS_BYTES};
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = buffer.constants;
  write.dstBinding = CONSTANTS_BINDING;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
  write.pBufferInfo = &range;
  m_vk.vkUpdateDescriptorSets(m_device, 1, &write, 0, nullptr);
  return true;
}

void VulkanDevice::destroy_constants_set(const VulkanBuffer &buffer) noexcept {
  if (buffer.constants_pool != VK_NULL_HANDLE)
    m_vk.vkDestroyDescriptorPool(m_device, buffer.constants_pool, nullptr);
}

void VulkanDevice::destroy_buffer(const gfx::buffer_handle handle) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  if (!m_buffers.contains(handle))
    return;
  retire({.buffer = handle});
}

const VulkanBuffer *
VulkanDevice::buffer(const gfx::buffer_handle handle) const noexcept {
  return m_buffers.try_get(handle);
}

gfx::sampler_handle
VulkanDevice::create_sampler(const gfx::sampler_desc &desc) {
  VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  info.magFilter = to_vk_filter(desc.mag_filter);
  info.minFilter = to_vk_filter(desc.min_filter);
  info.mipmapMode = to_vk_mip_mode(desc.mip_filter);
  info.addressModeU = to_vk_address_mode(desc.address_u);
  info.addressModeV = to_vk_address_mode(desc.address_v);
  info.addressModeW = to_vk_address_mode(desc.address_w);
  info.mipLodBias = desc.mip_lod_bias;
  info.anisotropyEnable = desc.max_anisotropy > 1.f ? VK_TRUE : VK_FALSE;
  info.maxAnisotropy = desc.max_anisotropy;
  info.compareEnable =
      desc.compare != gfx::compare_op::Never ? VK_TRUE : VK_FALSE;
  info.compareOp = to_vk_compare_op(desc.compare);
  info.minLod = desc.min_lod;
  info.maxLod = desc.max_lod;
  info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;

  VulkanSampler sampler;
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateSampler(m_device, &info, nullptr,
                                                     &sampler.sampler)) !=
      VK_SUCCESS) {
    nx::loge(nx::log::rhi, "create_sampler('{}') failed", desc.name);
    return {};
  }

  gfx::sampler_handle handle;
  bool fits = false;
  {
    const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
    handle = m_samplers.insert(std::move(sampler));
    fits = handle.index() < m_bindless.max_samplers;
    if (!fits)
      m_samplers.erase(handle);
  }
  if (!fits) {
    nx::loge(nx::log::rhi, "create_sampler('{}'): all {} sampler slots taken",
             desc.name, m_bindless.max_samplers);
    m_vk.vkDestroySampler(m_device, sampler.sampler, nullptr);
    return {};
  }
  set_object_name(vk_handle_value(sampler.sampler), VK_OBJECT_TYPE_SAMPLER,
                  desc.name);
  write_sampler_descriptor(nx::cast<u32>(handle.index()), sampler.sampler,
                           info);
  return handle;
}

void VulkanDevice::destroy_sampler(const gfx::sampler_handle handle) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  if (!m_samplers.contains(handle))
    return;
  retire({.sampler = handle});
}

gfx::query_pool_handle VulkanDevice::create_timestamp_pool(const u32 count) {
  if (!m_caps.timestamps || count == 0)
    return {};

  VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  info.queryCount = count;

  VulkanQueryPool queries;
  queries.count = count;
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateQueryPool(m_device, &info, nullptr,
                                                       &queries.pool)) !=
      VK_SUCCESS)
    return {};
  set_object_name(vk_handle_value(queries.pool), VK_OBJECT_TYPE_QUERY_POOL,
                  "render graph timestamps");
  return m_query_pools.insert(std::move(queries));
}

void VulkanDevice::destroy_query_pool(
    const gfx::query_pool_handle handle) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  if (!m_query_pools.contains(handle))
    return;
  retire({.query_pool = handle});
}

bool VulkanDevice::read_timestamps(const gfx::query_pool_handle handle,
                                   const std::span<u64> out) const {
  const VulkanQueryPool *const queries = m_query_pools.try_get(handle);
  if (queries == nullptr || out.empty() ||
      queries->type != VK_QUERY_TYPE_TIMESTAMP)
    return false;
  const u32 count = nx::min(queries->count, nx::cast<u32>(out.size()));

  // No WAIT bit: a pool the GPU has not finished with answers NOT_READY, and
  // the caller reads an older one rather than stalling the frame to time it.
  return NX_VK_DEVICE_CHECK(*this, m_vk.vkGetQueryPoolResults(
                                       m_device, queries->pool, 0, count,
                                       nx::cast<usize>(count) * sizeof(u64),
                                       out.data(), sizeof(u64),
                                       VK_QUERY_RESULT_64_BIT)) == VK_SUCCESS;
}

u32 VulkanDevice::texture_index(
    const gfx::texture_handle handle) const noexcept {
  const VulkanTexture *texture = m_textures.try_get(handle);
  if (texture == nullptr || texture->srv == VK_NULL_HANDLE)
    return BINDLESS_INVALID_INDEX;
  return nx::cast<u32>(handle.index());
}

u32 VulkanDevice::rw_texture_index(const gfx::texture_handle handle,
                                   const u32 mip) const noexcept {
  const VulkanTexture *texture = m_textures.try_get(handle);
  if (texture == nullptr || mip >= texture->uav_indices.size())
    return BINDLESS_INVALID_INDEX;
  return texture->uav_indices[mip];
}

u32 VulkanDevice::texture_index(const gfx::texture_handle handle,
                                const gfx::texture_part part) noexcept {
  VulkanTexture *const texture = m_textures.try_get(handle);
  if (texture == nullptr || texture->srv == VK_NULL_HANDLE ||
      !gfx::detail::has_part(part, texture->dimension, texture->mip_levels,
                             texture->layers))
    return BINDLESS_INVALID_INDEX;
  const gfx::texture_part view = gfx::detail::sampled_part(
      part, texture->dimension, texture->mip_levels, texture->layers);
  if (view == gfx::texture_part{})
    return nx::cast<u32>(handle.index());
  const nx::scoped_lock<nx::mutex> held(m_parts_lock);
  const VulkanPartView *const made =
      part_view(*texture, ViewKind::Sampled, view);
  return made != nullptr ? made->slot : BINDLESS_INVALID_INDEX;
}

u32 VulkanDevice::rw_texture_index(const gfx::texture_handle handle,
                                   const gfx::texture_part part) noexcept {
  VulkanTexture *const texture = m_textures.try_get(handle);
  if (texture == nullptr || texture->uavs.empty() ||
      !gfx::detail::has_part(part, texture->dimension, texture->mip_levels,
                             texture->layers))
    return BINDLESS_INVALID_INDEX;
  const gfx::texture_part view =
      gfx::detail::storage_part(part, texture->dimension, texture->layers);
  if (view.layer == gfx::texture_part::ALL)
    return texture->uav_indices[view.mip];
  const nx::scoped_lock<nx::mutex> held(m_parts_lock);
  const VulkanPartView *const made =
      part_view(*texture, ViewKind::Storage, view);
  return made != nullptr ? made->slot : BINDLESS_INVALID_INDEX;
}

VkImageView VulkanDevice::attachment_view(const gfx::texture_handle handle,
                                          const u32 mip,
                                          const u32 layer) noexcept {
  VulkanTexture *const texture = m_textures.try_get(handle);
  if (texture == nullptr)
    return VK_NULL_HANDLE;
  if (mip == 0 && layer == 0 && texture->layers == 1)
    return texture->rtv;
  const gfx::texture_part part{.mip = mip, .layer = layer};
  if (texture->rtv == VK_NULL_HANDLE ||
      !gfx::detail::has_part(part, texture->dimension, texture->mip_levels,
                             texture->layers))
    return VK_NULL_HANDLE;
  const nx::scoped_lock<nx::mutex> held(m_parts_lock);
  const VulkanPartView *const made =
      part_view(*texture, ViewKind::Attachment, part);
  return made != nullptr ? made->view : VK_NULL_HANDLE;
}

u32 VulkanDevice::sampler_index(
    const gfx::sampler_handle handle) const noexcept {
  return m_samplers.contains(handle) ? nx::cast<u32>(handle.index())
                                     : BINDLESS_INVALID_INDEX;
}

VkDeviceAddress
VulkanDevice::buffer_address(const gfx::buffer_handle handle) const noexcept {
  const VulkanBuffer *buffer = m_buffers.try_get(handle);
  return buffer != nullptr ? buffer->device_address : 0;
}

void *
VulkanDevice::buffer_mapped(const gfx::buffer_handle handle) const noexcept {
  const VulkanBuffer *buffer = m_buffers.try_get(handle);
  return buffer != nullptr ? buffer->mapped : nullptr;
}

void VulkanDevice::flush_buffer(const gfx::buffer_handle handle,
                                const u64 offset, const u64 size) noexcept {
  const VulkanBuffer *buffer = m_buffers.try_get(handle);
  if (buffer == nullptr || buffer->allocation == VK_NULL_HANDLE)
    return;
  const u64 available = offset < buffer->size ? buffer->size - offset : 0;
  const u64 bytes = size == ~0ull ? available : nx::min(size, available);
  if (bytes != 0)
    (void)vmaFlushAllocation(m_allocator, buffer->allocation, offset, bytes);
}

void VulkanDevice::invalidate_buffer(const gfx::buffer_handle handle,
                                     const u64 offset,
                                     const u64 size) noexcept {
  const VulkanBuffer *buffer = m_buffers.try_get(handle);
  if (buffer == nullptr || buffer->allocation == VK_NULL_HANDLE)
    return;
  const u64 available = offset < buffer->size ? buffer->size - offset : 0;
  const u64 bytes = size == ~0ull ? available : nx::min(size, available);
  if (bytes != 0)
    (void)vmaInvalidateAllocation(m_allocator, buffer->allocation, offset,
                                  bytes);
}

bool VulkanCommandContext::copy_texture_to_buffer(
    const gfx::texture_handle texture_handle,
    const gfx::buffer_handle buffer_handle, const u64 row_pitch, const u32 mip,
    const u32 layer) {
  if (m_device == nullptr || m_cmd == VK_NULL_HANDLE || m_in_render_pass)
    return false;
  const VulkanTexture *texture = m_device->texture(texture_handle);
  const VulkanBuffer *buffer = m_device->buffer(buffer_handle);
  if (texture == nullptr || buffer == nullptr ||
      !(texture->usage & gfx::texture_usage::CopySrc) ||
      !(buffer->usage & gfx::buffer_usage::CopyDst) ||
      texture->state != gfx::resource_state::CopySrc ||
      format_is_depth(texture->format) ||
      format_is_compressed(texture->format) || mip >= texture->mip_levels ||
      layer >= texture->layers)
    return false;

  const u32 width = nx::max<u32>(1, texture->width >> mip);
  const u32 height = nx::max<u32>(1, texture->height >> mip);
  const u32 texel = format_texel_size(texture->format);
  const u64 tight = format_row_pitch(texture->format, width);
  if (texel == 0 || row_pitch < tight || row_pitch % texel != 0 ||
      row_pitch / texel > ~u32{0} || row_pitch > buffer->size / height)
    return false;

  VkBufferImageCopy copy{};
  copy.bufferRowLength = nx::cast<u32>(row_pitch / texel);
  copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
  copy.imageExtent = {width, height, 1};
  m_device->vk().vkCmdCopyImageToBuffer(m_cmd, texture->image,
                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        buffer->buffer, 1, &copy);

  VkBufferMemoryBarrier2 host{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
  host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
  host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  host.buffer = buffer->buffer;
  host.offset = 0;
  host.size = row_pitch * height;
  VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dependency.bufferMemoryBarrierCount = 1;
  dependency.pBufferMemoryBarriers = &host;
  m_device->vk().vkCmdPipelineBarrier2KHR(m_cmd, &dependency);
  return true;
}

bool VulkanCommandContext::copy_buffer(
    const gfx::buffer_handle source_handle, const u64 source_offset,
    const gfx::buffer_handle destination_handle, const u64 destination_offset,
    const u64 size) {
  if (m_device == nullptr || m_cmd == VK_NULL_HANDLE || m_in_render_pass)
    return false;
  const VulkanBuffer *source = m_device->buffer(source_handle);
  const VulkanBuffer *destination = m_device->buffer(destination_handle);
  if (source == nullptr || destination == nullptr || size == 0 ||
      !(source->usage & gfx::buffer_usage::CopySrc) ||
      !(destination->usage & gfx::buffer_usage::CopyDst) ||
      source_offset > source->size || size > source->size - source_offset ||
      destination_offset > destination->size ||
      size > destination->size - destination_offset)
    return false;

  VkBufferCopy copy{};
  copy.srcOffset = source_offset;
  copy.dstOffset = destination_offset;
  copy.size = size;
  m_device->vk().vkCmdCopyBuffer(m_cmd, source->buffer, destination->buffer, 1,
                                 &copy);

  VkBufferMemoryBarrier2 host{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
  host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
  host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
  host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  host.buffer = destination->buffer;
  host.offset = destination_offset;
  host.size = size;
  VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dependency.bufferMemoryBarrierCount = 1;
  dependency.pBufferMemoryBarriers = &host;
  m_device->vk().vkCmdPipelineBarrier2KHR(m_cmd, &dependency);
  return true;
}

void VulkanCommandContext::bounce_indirect(const VulkanBuffer &buffer,
                                           const gfx::buffer_barrier &desc) {
  const VkBuffer bounce = m_device->indirect_bounce();
  if (bounce == VK_NULL_HANDLE || m_in_render_pass ||
      desc.to != gfx::resource_state::IndirectBuffer ||
      (desc.from != gfx::resource_state::ShaderWriteOnly &&
       desc.from != gfx::resource_state::ShaderReadWrite &&
       desc.from != gfx::resource_state::ShaderReadOnly) ||
      !(buffer.usage & gfx::buffer_usage::CopySrc) ||
      !(buffer.usage & gfx::buffer_usage::CopyDst) ||
      desc.offset >= buffer.size)
    return;

  const auto order = [&](const VkStateInfo &src, const VkStateInfo &dst) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = src.stage;
    barrier.srcAccessMask = to_memory_access(src.access);
    barrier.dstStageMask = dst.stage;
    barrier.dstAccessMask = to_memory_access(dst.access);
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    m_device->vk().vkCmdPipelineBarrier2KHR(m_cmd, &dependency);
  };
  VkStateInfo copy = m_device->state_info(gfx::resource_state::CopySrc);
  copy.access |= m_device->state_info(gfx::resource_state::CopyDst).access;

  const u64 left = buffer.size - desc.offset;
  const u64 end = desc.offset + (desc.size < left ? desc.size : left);
  order(m_device->state_info(desc.from), copy);
  for (u64 at = desc.offset; at < end;) {
    const u64 size = end - at < VulkanDevice::INDIRECT_BOUNCE_SIZE
                         ? end - at
                         : VulkanDevice::INDIRECT_BOUNCE_SIZE;
    const VkBufferCopy out{at, 0, size};
    const VkBufferCopy back{0, at, size};
    m_device->vk().vkCmdCopyBuffer(m_cmd, buffer.buffer, bounce, 1, &out);
    order(copy, copy);
    m_device->vk().vkCmdCopyBuffer(m_cmd, bounce, buffer.buffer, 1, &back);
    at += size;
    order(copy, at < end ? copy : m_device->state_info(desc.to));
  }
}

void VulkanCommandContext::barrier(const gfx::texture_barrier *textures,
                                   const u32 texture_count,
                                   const gfx::buffer_barrier *buffers,
                                   const u32 buffer_count,
                                   const gfx::state_tracking tracking) {
  if (m_device == nullptr || m_cmd == VK_NULL_HANDLE)
    return;

  nx::small_vector<VkImageMemoryBarrier2, 8> image_barriers;
  nx::small_vector<VkBufferMemoryBarrier2, 8> buffer_barriers;

  for (u32 i = 0; i < texture_count; ++i) {
    const gfx::texture_barrier &desc = textures[i];
    VulkanTexture *texture = m_device->texture_mut(desc.texture);
    if (texture == nullptr)
      continue;

    const gfx::resource_state from =
        desc.discard ? gfx::resource_state::Undefined
        : desc.from == gfx::resource_state::Undefined ? texture->state
                                                      : desc.from;
    VkStateInfo src = m_device->state_info(from);
    const VkStateInfo dst = m_device->state_info(desc.to);
    // A written state kept across the barrier still orders the writes before
    // it against the accesses after it.
    if (!desc.discard && from == desc.to && !is_write_state(from))
      continue;
    if (desc.discard) {
      src.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      src.access = VK_ACCESS_2_MEMORY_WRITE_BIT;
    }

    // Sampling an image after a storage write in the same command list read
    // stale texels on Arc with exact access bits alone (the 2D jump flood);
    // with the memory scope instead of them, attachments' loads and stores
    // were left unordered. Both, then.
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = src.stage;
    barrier.srcAccessMask = src.access | to_memory_access(src.access);
    barrier.dstStageMask = dst.stage;
    barrier.dstAccessMask = dst.access | to_memory_access(dst.access);
    barrier.oldLayout = src.layout;
    barrier.newLayout = dst.layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = texture->image;
    barrier.subresourceRange.aspectMask = to_vk_aspect(texture->format);
    barrier.subresourceRange.baseMipLevel = desc.base_mip;
    barrier.subresourceRange.levelCount =
        desc.mip_count == ~0u ? VK_REMAINING_MIP_LEVELS : desc.mip_count;
    barrier.subresourceRange.baseArrayLayer = desc.base_layer;
    barrier.subresourceRange.layerCount =
        desc.layer_count == ~0u ? VK_REMAINING_ARRAY_LAYERS : desc.layer_count;

    image_barriers.push_back(barrier);
    if (from == desc.to)
      continue;
    // A split recording runs out of submission order, so the state it would
    // record could be overwritten by one that the GPU runs before it.
    NX_ASSERT(tracking != gfx::state_tracking::Update || m_slot == nullptr,
              "a split recording cannot track texture state");
    // One state stands for every subresource, so a barrier over part of the
    // texture cannot be what it becomes.
    NX_ASSERT(tracking != gfx::state_tracking::Update ||
                  gfx::detail::covers_texture(desc, texture->mip_levels,
                                              texture->layers),
              "a barrier over part of a texture cannot track its state");
    if (tracking == gfx::state_tracking::Update && m_slot == nullptr &&
        gfx::detail::covers_texture(desc, texture->mip_levels, texture->layers))
      texture->state = desc.to;
  }

  for (u32 i = 0; i < buffer_count; ++i) {
    const gfx::buffer_barrier &desc = buffers[i];
    const VulkanBuffer *buffer = m_device->buffer(desc.buffer);
    if (buffer == nullptr)
      continue;

    const VkStateInfo src = m_device->state_info(desc.from);
    const VkStateInfo dst = m_device->state_info(desc.to);

    VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    barrier.srcStageMask = src.stage;
    barrier.srcAccessMask = to_memory_access(src.access);
    barrier.dstStageMask = dst.stage;
    barrier.dstAccessMask = to_memory_access(dst.access);
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer->buffer;
    barrier.offset = desc.offset;
    barrier.size = desc.size == ~0ull ? VK_WHOLE_SIZE : desc.size;
    buffer_barriers.push_back(barrier);
  }

  if (image_barriers.empty() && buffer_barriers.empty())
    return;

  VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dependency.imageMemoryBarrierCount = nx::cast<u32>(image_barriers.size());
  dependency.pImageMemoryBarriers = image_barriers.data();
  dependency.bufferMemoryBarrierCount = nx::cast<u32>(buffer_barriers.size());
  dependency.pBufferMemoryBarriers = buffer_barriers.data();
  m_device->vk().vkCmdPipelineBarrier2KHR(m_cmd, &dependency);

  for (u32 i = 0; i < buffer_count; ++i)
    if (const VulkanBuffer *buffer = m_device->buffer(buffers[i].buffer))
      bounce_indirect(*buffer, buffers[i]);
}

namespace {

struct PassColor {
  const VulkanTexture *texture = nullptr;
  VkImageView view = VK_NULL_HANDLE;
  u32 mip = 0;
  const VulkanTexture *resolve = nullptr;
  VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  VkAttachmentStoreOp store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  VkClearValue clear{};
};

struct PassDepth {
  const VulkanTexture *texture = nullptr;
  VkImageView view = VK_NULL_HANDLE;
  u32 mip = 0;
  bool read_only = false;
  VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  VkAttachmentStoreOp store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  VkClearValue clear{};
};

[[nodiscard]] VkSampleCountFlagBits
samples_of(const VulkanTexture &texture) noexcept {
  return nx::cast<VkSampleCountFlagBits>(nx::max(texture.samples, 1u));
}

void begin_rendering(const VolkDeviceTable &vk, const VkCommandBuffer cmd,
                     const std::span<const PassColor> colors,
                     const PassDepth &depth, const VkRect2D area) {
  nx::fixed_vector<VkRenderingAttachmentInfo, MAX_COLOR_ATTACHMENTS> infos;
  for (const PassColor &color : colors) {
    VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    info.imageView = color.view;
    info.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    info.loadOp = color.load;
    info.storeOp = color.store;
    info.clearValue = color.clear;
    if (color.resolve != nullptr) {
      info.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      info.resolveImageView = color.resolve->rtv;
      info.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    infos.push_back(info);
  }

  VkRenderingAttachmentInfo depth_info{
      VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  if (depth.texture != nullptr) {
    depth_info.imageView = depth.view;
    depth_info.imageLayout =
        depth.read_only ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth_info.loadOp = depth.load;
    depth_info.storeOp =
        depth.read_only ? VK_ATTACHMENT_STORE_OP_NONE : depth.store;
    depth_info.clearValue = depth.clear;
  }

  VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
  info.renderArea = area;
  info.layerCount = 1;
  info.colorAttachmentCount = nx::cast<u32>(infos.size());
  info.pColorAttachments = infos.data();
  info.pDepthAttachment = depth.texture != nullptr ? &depth_info : nullptr;
  info.pStencilAttachment =
      depth.texture != nullptr && gfx::format_is_stencil(depth.texture->format)
          ? &depth_info
          : nullptr;
  vk.vkCmdBeginRenderingKHR(cmd, &info);
}

[[nodiscard]] FramebufferAttachment
framebuffer_attachment(const VulkanTexture &texture, const VkImageView view,
                       const u32 mip) noexcept {
  return {.usage = texture.image_usage,
          .flags = texture.image_flags,
          .width = nx::max(texture.width >> mip, 1u),
          .height = nx::max(texture.height >> mip, 1u),
          .layers = view == texture.rtv ? texture.layers : 1u,
          .format = to_vk_format(texture.format)};
}

/// The same pass as begin_rendering, as a render pass over an imageless
/// framebuffer; false if either could not be made.
[[nodiscard]] bool begin_pass_object(const VolkDeviceTable &vk,
                                     const VkCommandBuffer cmd,
                                     VulkanRenderPasses &passes,
                                     const std::span<const PassColor> colors,
                                     const PassDepth &depth,
                                     const VkRect2D area) {
  RenderPassKey pass_key;
  FramebufferKey framebuffer_key;
  VkImageView views[MAX_PASS_ATTACHMENTS] = {};
  VkClearValue clears[MAX_PASS_ATTACHMENTS] = {};
  u32 count = 0;
  const auto attach = [&](const VulkanTexture &texture, const VkImageView view,
                          const u32 mip, const VkClearValue clear) {
    framebuffer_key.attachments[count] =
        framebuffer_attachment(texture, view, mip);
    views[count] = view;
    clears[count] = clear;
    ++count;
  };

  pass_key.color_count = nx::cast<u32>(colors.size());
  for (usize i = 0; i < colors.size(); ++i) {
    const PassColor &color = colors[i];
    pass_key.colors[i] = {.format = to_vk_format(color.texture->format),
                          .samples = samples_of(*color.texture),
                          .load = color.load,
                          .store = color.store,
                          .resolve_format =
                              color.resolve != nullptr
                                  ? to_vk_format(color.resolve->format)
                                  : VK_FORMAT_UNDEFINED};
    attach(*color.texture, color.view, color.mip, color.clear);
  }
  for (const PassColor &color : colors)
    if (color.resolve != nullptr)
      attach(*color.resolve, color.resolve->rtv, 0, {});
  if (depth.texture != nullptr) {
    pass_key.has_depth = true;
    pass_key.depth_read_only = depth.read_only;
    pass_key.depth = {.format = to_vk_format(depth.texture->format),
                      .samples = samples_of(*depth.texture),
                      .load = depth.load,
                      .store = depth.store};
    attach(*depth.texture, depth.view, depth.mip, depth.clear);
  }

  framebuffer_key.pass = passes.pass(pass_key);
  if (framebuffer_key.pass == VK_NULL_HANDLE)
    return false;
  // Every attachment is at least as large as the area drawn.
  framebuffer_key.width = nx::cast<u32>(area.offset.x) + area.extent.width;
  framebuffer_key.height = nx::cast<u32>(area.offset.y) + area.extent.height;
  framebuffer_key.attachment_count = count;
  const VkFramebuffer framebuffer = passes.framebuffer(framebuffer_key);
  if (framebuffer == VK_NULL_HANDLE)
    return false;

  VkRenderPassAttachmentBeginInfo attachments{
      VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO};
  attachments.attachmentCount = count;
  attachments.pAttachments = views;
  VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  info.pNext = &attachments;
  info.renderPass = framebuffer_key.pass;
  info.framebuffer = framebuffer;
  info.renderArea = area;
  info.clearValueCount = count;
  info.pClearValues = clears;
  vk.vkCmdBeginRenderPass(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
  return true;
}

} // namespace

void VulkanCommandContext::begin_render_pass(
    const gfx::render_pass_desc &desc) {
  if (m_device == nullptr || m_cmd == VK_NULL_HANDLE || m_in_render_pass)
    return;

  push_debug_group(desc.name);
  m_constants_bound = false;

  nx::fixed_vector<PassColor, MAX_COLOR_ATTACHMENTS> colors;
  u32 width = desc.render_area.extent.width;
  u32 height = desc.render_area.extent.height;

  for (u32 i = 0; i < desc.color_count && i < MAX_COLOR_ATTACHMENTS; ++i) {
    const gfx::render_attachment &attachment = desc.color[i];
    const VulkanTexture *texture = m_device->texture(attachment.texture);
    if (texture == nullptr)
      continue;

    PassColor color;
    color.texture = texture;
    color.mip = attachment.mip_level;
    color.view = m_device->attachment_view(
        attachment.texture, attachment.mip_level, attachment.base_layer);
    if (color.view == VK_NULL_HANDLE) {
      nx::loge(nx::log::rhi, "'{}' cannot attach mip {}, layer {} of '{}'",
               desc.name, attachment.mip_level, attachment.base_layer,
               texture->name);
      continue;
    }
    if (width == 0 || height == 0) {
      width = nx::max(texture->width >> color.mip, 1u);
      height = nx::max(texture->height >> color.mip, 1u);
    }
    color.load = to_vk_load_op(attachment.load);
    color.store = to_vk_store_op(attachment.store);
    std::memcpy(color.clear.color.float32, attachment.clear.color,
                sizeof(f32) * 4);
    if (const VulkanTexture *resolve =
            m_device->texture(attachment.resolve_target);
        resolve != nullptr && resolve->rtv != VK_NULL_HANDLE)
      color.resolve = resolve;
    colors.push_back(color);
  }

  PassDepth depth;
  if (desc.has_depth_stencil) {
    depth.mip = desc.depth_stencil.mip_level;
    depth.view = m_device->attachment_view(
        desc.depth_stencil.texture, depth.mip, desc.depth_stencil.base_layer);
    if (depth.view != VK_NULL_HANDLE)
      depth.texture = m_device->texture(desc.depth_stencil.texture);
    if (depth.texture != nullptr && (width == 0 || height == 0)) {
      width = nx::max(depth.texture->width >> depth.mip, 1u);
      height = nx::max(depth.texture->height >> depth.mip, 1u);
    }
    // As the graph's barrier left it: a read-only attachment stays in the
    // read-only layout, and storing would be a write.
    depth.read_only = desc.depth_stencil.read_only;
    depth.load = to_vk_load_op(desc.depth_stencil.load);
    depth.store = to_vk_store_op(desc.depth_stencil.store);
    depth.clear.depthStencil.depth =
        desc.depth_stencil.clear.depth_stencil.depth;
    depth.clear.depthStencil.stencil =
        desc.depth_stencil.clear.depth_stencil.stencil;
  }

  const VkRect2D area{{desc.render_area.offset.x, desc.render_area.offset.y},
                      {width, height}};
  if (m_device->dynamic_rendering()) {
    begin_rendering(m_device->vk(), m_cmd, colors, depth, area);
  } else if (!begin_pass_object(m_device->vk(), m_cmd,
                                m_device->render_passes(), colors, depth,
                                area)) {
    pop_debug_group();
    return;
  }
  m_in_render_pass = true;

  const gfx::viewport viewport{
      0.f, 0.f, nx::cast<f32>(width), nx::cast<f32>(height), 0.f, 1.f};
  set_viewport(viewport);
  set_scissor({{0, 0}, {width, height}});
}

void VulkanCommandContext::end_render_pass() {
  if (!m_in_render_pass)
    return;
  if (m_device->dynamic_rendering())
    m_device->vk().vkCmdEndRenderingKHR(m_cmd);
  else
    m_device->vk().vkCmdEndRenderPass(m_cmd);
  m_in_render_pass = false;
  pop_debug_group();
}

void VulkanCommandContext::set_viewport(const gfx::viewport &viewport) {
  if (m_cmd == VK_NULL_HANDLE)
    return;
  // Negative height flips to a Y-down clip space, matching every 2D convention
  // (and Metal/D3D) instead of Vulkan's Y-up default.
  VkViewport vk{};
  vk.x = viewport.x;
  vk.y = viewport.y + viewport.height;
  vk.width = viewport.width;
  vk.height = -viewport.height;
  vk.minDepth = viewport.min_depth;
  vk.maxDepth = viewport.max_depth;
  m_device->vk().vkCmdSetViewport(m_cmd, 0, 1, &vk);
}

void VulkanCommandContext::set_scissor(const gfx::rect2d &rect) {
  if (m_cmd == VK_NULL_HANDLE)
    return;
  const VkRect2D vk{{rect.offset.x, rect.offset.y},
                    {rect.extent.width, rect.extent.height}};
  m_device->vk().vkCmdSetScissor(m_cmd, 0, 1, &vk);
}

void VulkanCommandContext::reset_queries(const gfx::query_pool_handle pool,
                                         const u32 first, const u32 count) {
  if (m_cmd == VK_NULL_HANDLE || m_device == nullptr || count == 0)
    return;
  const VulkanQueryPool *const queries = m_device->query_pool(pool);
  if (queries == nullptr)
    return;
  if (m_in_render_pass) {
    nx::loge(nx::log::rhi, "reset_queries inside a render pass");
    return;
  }
  m_device->vk().vkCmdResetQueryPool(m_cmd, queries->pool, first,
                                     nx::min(count, queries->count));
}

void VulkanCommandContext::write_timestamp(const gfx::query_pool_handle pool,
                                           const u32 index) {
  if (m_cmd == VK_NULL_HANDLE || m_device == nullptr)
    return;
  const VulkanQueryPool *const queries = m_device->query_pool(pool);
  if (queries == nullptr || index >= queries->count)
    return;
  m_device->vk().vkCmdWriteTimestamp2KHR(
      m_cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, queries->pool, index);
}

void VulkanCommandContext::push_debug_group(const nx::string_view name,
                                            const f32 r, const f32 g,
                                            const f32 b) {
  if (m_device == nullptr || m_cmd == VK_NULL_HANDLE)
    return;
  if (m_zones != nullptr)
    m_device->gpu_profiler().begin_zone(*m_zones, m_cmd, name);
  if (m_markers != nullptr)
    m_device->gpu_markers().push(*m_markers, m_cmd, name, m_in_render_pass);
  const u64 group = m_device->pass_label(name);
  m_device->aftermath().checkpoint(m_cmd, group);
  m_breadcrumbs.push_back(
      m_device->breadcrumbs().begin(m_cmd, group, m_in_render_pass));
  if (!m_device->debug_utils_enabled())
    return;

  const nx::string terminated(name);
  VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
  label.pLabelName = terminated.c_str();
  label.color[0] = r;
  label.color[1] = g;
  label.color[2] = b;
  label.color[3] = 1.f;
  m_device->vki().vkCmdBeginDebugUtilsLabelEXT(m_cmd, &label);
}

void VulkanCommandContext::pop_debug_group() {
  if (m_device == nullptr || m_cmd == VK_NULL_HANDLE)
    return;
  if (m_zones != nullptr)
    m_device->gpu_profiler().end_zone(*m_zones);
  if (m_markers != nullptr)
    m_device->gpu_markers().pop(*m_markers, m_cmd);
  if (!m_breadcrumbs.empty()) {
    m_device->breadcrumbs().end(m_cmd, m_breadcrumbs.back(), m_in_render_pass);
    m_breadcrumbs.pop_back();
  }
  if (!m_device->debug_utils_enabled())
    return;
  m_device->vki().vkCmdEndDebugUtilsLabelEXT(m_cmd);
}

} // namespace nx::gfx::detail

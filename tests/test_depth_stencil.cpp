#include "framework/nxtest.h"

#include "nx/gfx/gfx.h"
#include "nx/gfx/native.h"
#include "owned_device.h"

#if defined(NX_RHI_VULKAN)

#include "nx/gfx/vulkan.h"

namespace gfx = nx::gfx;

namespace {

/// Host-visible memory the test copies into and reads.
struct HostBuffer {
  VkDevice device = VK_NULL_HANDLE;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void *mapped = nullptr;

  ~HostBuffer() {
    if (mapped != nullptr)
      vkUnmapMemory(device, memory);
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, memory, nullptr);
  }
};

[[nodiscard]] bool make_host_buffer(gfx::device &device, const u64 size,
                                    HostBuffer &out) {
  out.device = gfx::vk::logical_device(device);
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = size;
  ci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (vkCreateBuffer(out.device, &ci, nullptr, &out.buffer) != VK_SUCCESS)
    return false;
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(out.device, out.buffer, &mr);
  VkPhysicalDeviceMemoryProperties props;
  vkGetPhysicalDeviceMemoryProperties(gfx::vk::physical_device(device), &props);
  constexpr VkMemoryPropertyFlags wanted =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  u32 type = ~0u;
  for (u32 i = 0; i < props.memoryTypeCount && type == ~0u; ++i)
    if ((mr.memoryTypeBits & (1u << i)) &&
        (props.memoryTypes[i].propertyFlags & wanted) == wanted)
      type = i;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = type;
  return type != ~0u &&
         vkAllocateMemory(out.device, &ai, nullptr, &out.memory) ==
             VK_SUCCESS &&
         vkBindBufferMemory(out.device, out.buffer, out.memory, 0) ==
             VK_SUCCESS &&
         vkMapMemory(out.device, out.memory, 0, size, 0, &out.mapped) ==
             VK_SUCCESS;
}

} // namespace

TEST_CASE("gfx depth stencil: a pass clears the stencil of a depth-stencil "
          "target to the value it names") {
  nx::gfx::test::OwnedDevice device;
  if (!device.init({.application_name = "nx depth stencil tests"}))
    SKIP_NO_DEVICE();
  const gfx::texture_usage_flags usage =
      gfx::texture_usage::DepthStencil | gfx::texture_usage::CopySrc;
  gfx::format format = gfx::format::Unknown;
  for (const gfx::format candidate :
       {gfx::format::D32_FLOAT_S8_UINT, gfx::format::D24_UNORM_S8_UINT})
    if (format == gfx::format::Unknown &&
        gfx::supports(device, candidate, usage))
      format = candidate;
  if (format == gfx::format::Unknown)
    SKIP("the device has no depth-stencil format to render to");

  constexpr u32 SIZE = 4;
  const gfx::texture_handle target =
      gfx::create_texture(device, {.name = "stencil target",
                                   .format = format,
                                   .width = SIZE,
                                   .height = SIZE,
                                   .usage = usage});
  REQUIRE(target.valid());
  HostBuffer read;
  REQUIRE(make_host_buffer(device, SIZE * SIZE, read));

  gfx::command_list *const cmd = gfx::begin_headless_frame(device);
  REQUIRE(cmd != nullptr);
  gfx::barrier(*cmd, gfx::texture_barrier{
                         .texture = target,
                         .from = gfx::resource_state::Undefined,
                         .to = gfx::resource_state::DepthStencilWrite});
  gfx::begin_render_pass(*cmd,
                         {.name = "clear stencil",
                          .depth_stencil = {.texture = target,
                                            .load = gfx::load_op::Clear,
                                            .store = gfx::store_op::Store,
                                            .clear = gfx::clear_depth(1.f, 7)},
                          .has_depth_stencil = true});
  gfx::end_render_pass(*cmd);
  gfx::barrier(*cmd, gfx::texture_barrier{
                         .texture = target,
                         .from = gfx::resource_state::DepthStencilWrite,
                         .to = gfx::resource_state::CopySrc});
  const auto buffer = static_cast<VkCommandBuffer>(gfx::begin_native(*cmd));
  REQUIRE(buffer != VK_NULL_HANDLE);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
  region.imageExtent = {SIZE, SIZE, 1};
  vkCmdCopyImageToBuffer(buffer,
                         static_cast<VkImage>(gfx::native(device, target).image),
                         static_cast<VkImageLayout>(gfx::native_layout(
                             device, gfx::resource_state::CopySrc)),
                         read.buffer, 1, &region);
  VkMemoryBarrier to_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0, nullptr,
                       0, nullptr);
  gfx::end_native(*cmd);
  REQUIRE(gfx::end_headless_frame(device));

  const auto *const stencil = static_cast<const u8 *>(read.mapped);
  u32 cleared = 0;
  for (u32 i = 0; i < SIZE * SIZE; ++i)
    cleared += stencil[i] == 7u ? 1u : 0u;
  CHECK(cleared == SIZE * SIZE);
  gfx::destroy_texture(device, target);
}

#endif

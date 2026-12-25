// The one place that writes volk's device-level globals.
#undef VOLK_NO_DEVICE_PROTOTYPES

#include "src/vulkan/vk_loader.h"

#include "core/foundation/threading/sync.h"

namespace nx::gfx::detail {
namespace {

/// volk's table loaders resolve through its global vkGetInstanceProcAddr and
/// vkGetDeviceProcAddr, which each load points at its own device's.
nx::mutex &volk_lock() noexcept {
  static nx::mutex lock;
  return lock;
}

} // namespace

VkResult system_loader(PFN_vkGetInstanceProcAddr &out) noexcept {
  const nx::scoped_lock<nx::mutex> held(volk_lock());
  static PFN_vkGetInstanceProcAddr found = nullptr;
  if (found == nullptr) {
    if (const VkResult result = volkInitialize(); result != VK_SUCCESS)
      return result;
    found = vkGetInstanceProcAddr;
  }
  out = found;
  return VK_SUCCESS;
}

DriverWarmup::DriverWarmup()
    : m_thread([this] { load(); }, {.name = "nx-gfx-driver"}) {}

DriverWarmup::~DriverWarmup() {
  m_thread.join();
  if (m_instance == VK_NULL_HANDLE)
    return;
  if (const auto destroy = reinterpret_cast<PFN_vkDestroyInstance>(
          m_resolve(m_instance, "vkDestroyInstance")))
    destroy(m_instance, nullptr);
}

void DriverWarmup::load() noexcept {
  if (system_loader(m_resolve) != VK_SUCCESS)
    return;
  const auto create = reinterpret_cast<PFN_vkCreateInstance>(
      m_resolve(VK_NULL_HANDLE, "vkCreateInstance"));
  const VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  if (create == nullptr || create(&info, nullptr, &m_instance) != VK_SUCCESS) {
    m_instance = VK_NULL_HANDLE;
    return;
  }
  const auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      m_resolve(m_instance, "vkEnumeratePhysicalDevices"));
  u32 count = 0;
  if (enumerate != nullptr)
    (void)enumerate(m_instance, &count, nullptr);
}

void load_instance_table(const PFN_vkGetInstanceProcAddr resolve,
                         const VkInstance instance,
                         VolkInstanceTable &out) noexcept {
  const nx::scoped_lock<nx::mutex> held(volk_lock());
  volkInitializeCustom(resolve);
  volkLoadInstanceTable(&out, instance);
  // Through the system loader the globals are its trampolines, which follow
  // each handle's own chain; through a custom driver, its entry points.
  volkLoadInstance(instance);
}

void load_device_table(const VolkInstanceTable &instance, const VkDevice device,
                       const bool core_12, const bool core_13,
                       VolkDeviceTable &out) noexcept {
  const nx::scoped_lock<nx::mutex> held(volk_lock());
  vkGetDeviceProcAddr = instance.vkGetDeviceProcAddr;
  volkLoadDeviceTable(&out, device);

  if (core_12) {
    vkGetBufferDeviceAddressKHR =
        reinterpret_cast<PFN_vkGetBufferDeviceAddressKHR>(
            vkGetBufferDeviceAddress);
    vkGetSemaphoreCounterValueKHR =
        reinterpret_cast<PFN_vkGetSemaphoreCounterValueKHR>(
            vkGetSemaphoreCounterValue);
    vkWaitSemaphoresKHR =
        reinterpret_cast<PFN_vkWaitSemaphoresKHR>(vkWaitSemaphores);
  }
  if (core_13) {
    vkCmdBeginRenderingKHR =
        reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(vkCmdBeginRendering);
    vkCmdEndRenderingKHR =
        reinterpret_cast<PFN_vkCmdEndRenderingKHR>(vkCmdEndRendering);
    vkCmdPipelineBarrier2KHR =
        reinterpret_cast<PFN_vkCmdPipelineBarrier2KHR>(vkCmdPipelineBarrier2);
    vkCmdWriteTimestamp2KHR =
        reinterpret_cast<PFN_vkCmdWriteTimestamp2KHR>(vkCmdWriteTimestamp2);
    vkQueueSubmit2KHR = reinterpret_cast<PFN_vkQueueSubmit2KHR>(vkQueueSubmit2);
    vkCmdSetCullModeEXT =
        reinterpret_cast<PFN_vkCmdSetCullModeEXT>(vkCmdSetCullMode);
    vkCmdSetFrontFaceEXT =
        reinterpret_cast<PFN_vkCmdSetFrontFaceEXT>(vkCmdSetFrontFace);
  }
}

} // namespace nx::gfx::detail

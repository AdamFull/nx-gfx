#pragma once

#include "src/vulkan/vk_common.h"

namespace nx::gfx::detail {

// A device calls through its own tables, loaded through its own layers and
// driver. volk's globals are process-wide: they follow the device made last,
// for native clients and Tracy, and the rest of the backend is compiled
// without their device-level declarations (VOLK_NO_DEVICE_PROTOTYPES).

/// The system loader's vkGetInstanceProcAddr, found once per process.
[[nodiscard]] VkResult system_loader(PFN_vkGetInstanceProcAddr &out) noexcept;

/// Loads @p instance's table through @p resolve.
void load_instance_table(PFN_vkGetInstanceProcAddr resolve, VkInstance instance,
                         VolkInstanceTable &out) noexcept;

/// Loads @p device's table through @p instance's vkGetDeviceProcAddr. The
/// globals' extension names of commands core 1.2 and 1.3 took in point at
/// the core ones where @p core_12 and @p core_13 say the device has them.
void load_device_table(const VolkInstanceTable &instance, VkDevice device,
                       bool core_12, bool core_13,
                       VolkDeviceTable &out) noexcept;

} // namespace nx::gfx::detail

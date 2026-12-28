#pragma once

#include "core/foundation/core/callable.h"
#include "core/foundation/threading/sync.h"
#include "nx/gfx/crash.h"
#include "src/vulkan/vk_aftermath.h"
#include "src/vulkan/vk_breadcrumbs.h"
#include "src/vulkan/vk_common.h"

#include <atomic>

namespace nx::gfx::detail {

enum class VulkanFaultRoute : u8 { None, Khr, Ext };

class VulkanGpuCrashReporter {
public:
  /// @p application names Aftermath's dumps.
  void configure(gfx::gpu_crash_mode mode, bool break_on_validation_error,
                 nx::string_view application = {}) noexcept;
  /// Once the physical device is chosen and before the device is made: a
  /// Detailed reporter starts Nsight Aftermath, where it is built in, on an
  /// NVIDIA GPU; any other vendor's GPU never loads it.
  void choose_tools(u32 vendor_id) noexcept;
  void attach(const VolkDeviceTable &vk, VkDevice device,
              nx::string_view device_name, VulkanFaultRoute route,
              bool vendor_binary, bool address_tracking);
  void reset() noexcept;
  /// @p add puts in a report what only the device knows.
  void set_context(nx::function<void(gfx::gpu_crash_report &)> add) {
    m_context = std::move(add);
  }

  [[nodiscard]] bool enabled() const noexcept { return m_enabled; }
  [[nodiscard]] VulkanAftermath &aftermath() noexcept { return m_aftermath; }
  /// Names the debug groups breadcrumbs and checkpoints mark.
  [[nodiscard]] VulkanPassLabels &labels() noexcept { return m_labels; }
  [[nodiscard]] bool detailed() const noexcept { return m_detailed; }
  [[nodiscard]] bool serialized() const noexcept { return m_serialized; }
  [[nodiscard]] gfx::gpu_device_status status() const noexcept {
    return m_lost.load(std::memory_order_acquire)
               ? gfx::gpu_device_status::Lost
               : gfx::gpu_device_status::Ready;
  }

  VkBool32
  debug_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                VkDebugUtilsMessageTypeFlagsEXT types,
                const VkDebugUtilsMessengerCallbackDataEXT *data) noexcept;
  [[nodiscard]] u64 validation_errors() const noexcept {
    return m_validation_errors.load(std::memory_order_relaxed);
  }
  void name_object(u64 object, VkObjectType type,
                   nx::string_view name) noexcept;
  VkResult check(VkResult result, const char *call, const char *file, i32 line,
                 u64 frame) noexcept;

private:
  nx::function<void(gfx::gpu_crash_report &)> m_context;
  static constexpr usize BINDING_CAPACITY = 256;
  static constexpr usize OBJECT_CAPACITY = 512;
  static constexpr usize TEXT_CAPACITY = 96;

  struct BindingEvent {
    u64 sequence = 0;
    u64 object = 0;
    u64 address = 0;
    u64 size = 0;
    VkObjectType object_type = VK_OBJECT_TYPE_UNKNOWN;
    bool bound = false;
    bool internal = false;
    char name[TEXT_CAPACITY] = {};
  };

  struct ObjectNameEvent {
    u64 sequence = 0;
    u64 object = 0;
    VkObjectType object_type = VK_OBJECT_TYPE_UNKNOWN;
    char name[TEXT_CAPACITY] = {};
  };

  void remember_binding(const VkDebugUtilsMessengerCallbackDataEXT &data,
                        const VkDeviceAddressBindingCallbackDataEXT &binding);
  void report_device_lost(const char *call, const char *file, i32 line,
                          u64 frame);
  void collect_khr(gfx::gpu_crash_report &out);
  void collect_ext(gfx::gpu_crash_report &out);
  void append_objects_and_bindings(gfx::gpu_crash_report &out);

  const VolkDeviceTable *m_vk = nullptr;
  VkDevice m_device = VK_NULL_HANDLE;
  nx::string m_device_name;
  VulkanFaultRoute m_route = VulkanFaultRoute::None;
  std::atomic<bool> m_lost{false};
  std::atomic<bool> m_reported{false};
  std::atomic<u64> m_validation_errors{0};
  nx::spin_lock m_binding_lock;
  BindingEvent m_bindings[BINDING_CAPACITY] = {};
  u64 m_binding_sequence = 0;
  ObjectNameEvent m_objects[OBJECT_CAPACITY] = {};
  u64 m_object_sequence = 0;
  bool m_enabled = true;
  bool m_detailed = true;
  bool m_serialized = false;
  bool m_break_on_validation_error = false;
  bool m_vendor_binary = false;
  bool m_address_tracking = false;
  nx::string m_application;
  VulkanPassLabels m_labels;
  VulkanAftermath m_aftermath;
};

} // namespace nx::gfx::detail

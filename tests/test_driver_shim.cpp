#include "framework/nxtest.h"

#include "nx/gfx/gfx.h"
#include "nx/gfx/native.h"
#include "owned_device.h"

#if defined(NX_RHI_VULKAN)

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "nx/gfx/vulkan.h"

#include <atomic>
#include <cstring>
#include <vector>

namespace gfx = nx::gfx;

namespace {

/// The system driver, with the faults a case asks for: a device made through
/// it sees what a driver that behaves so would show.
struct Shim {
  PFN_vkGetInstanceProcAddr instance_proc = nullptr;
  PFN_vkGetDeviceProcAddr device_proc = nullptr;
  PFN_vkGetPhysicalDeviceFeatures2 features = nullptr;
  PFN_vkQueuePresentKHR present = nullptr;
  /// Presents, then returns out-of-date and leaves pResults unwritten, as a
  /// failed present may.
  bool present_out_of_date = false;
  /// A Vulkan 1.2 driver without drawIndirectCount.
  bool no_draw_indirect_count = false;
  /// Qualcomm's own driver, by its driver ID.
  bool qualcomm = false;
  PFN_vkGetPhysicalDeviceProperties2 properties = nullptr;
  PFN_vkCmdCopyBuffer copy_buffer = nullptr;
  std::atomic<u32> presents{0};
  std::atomic<u32> copies{0};
};
Shim g_shim;

VKAPI_ATTR VkResult VKAPI_CALL present(const VkQueue queue,
                                       const VkPresentInfoKHR *const info) {
  g_shim.presents.fetch_add(1, std::memory_order_relaxed);
  if (!g_shim.present_out_of_date)
    return g_shim.present(queue, info);
  VkPresentInfoKHR silent = *info;
  silent.pResults = nullptr;
  (void)g_shim.present(queue, &silent);
  return VK_ERROR_OUT_OF_DATE_KHR;
}

VKAPI_ATTR void VKAPI_CALL features(const VkPhysicalDevice device,
                                    VkPhysicalDeviceFeatures2 *const out) {
  g_shim.features(device, out);
  for (auto *next = static_cast<VkBaseOutStructure *>(out->pNext);
       next != nullptr; next = next->pNext)
    if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES &&
        g_shim.no_draw_indirect_count)
      reinterpret_cast<VkPhysicalDeviceVulkan12Features *>(next)
          ->drawIndirectCount = VK_FALSE;
}

VKAPI_ATTR void VKAPI_CALL properties(const VkPhysicalDevice device,
                                      VkPhysicalDeviceProperties2 *const out) {
  g_shim.properties(device, out);
  for (auto *next = static_cast<VkBaseOutStructure *>(out->pNext);
       next != nullptr; next = next->pNext)
    if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES &&
        g_shim.qualcomm)
      reinterpret_cast<VkPhysicalDeviceDriverProperties *>(next)->driverID =
          VK_DRIVER_ID_QUALCOMM_PROPRIETARY;
}

VKAPI_ATTR void VKAPI_CALL copy_buffer(const VkCommandBuffer cmd,
                                       const VkBuffer from, const VkBuffer to,
                                       const u32 count,
                                       const VkBufferCopy *const regions) {
  g_shim.copies.fetch_add(1, std::memory_order_relaxed);
  g_shim.copy_buffer(cmd, from, to, count, regions);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL device_proc(const VkDevice device,
                                                     const char *const name) {
  if (std::strcmp(name, "vkCmdCopyBuffer") == 0) {
    g_shim.copy_buffer =
        reinterpret_cast<PFN_vkCmdCopyBuffer>(g_shim.device_proc(device, name));
    return reinterpret_cast<PFN_vkVoidFunction>(&copy_buffer);
  }
  if (std::strcmp(name, "vkQueuePresentKHR") != 0)
    return g_shim.device_proc(device, name);
  g_shim.present = reinterpret_cast<PFN_vkQueuePresentKHR>(
      g_shim.device_proc(device, name));
  return reinterpret_cast<PFN_vkVoidFunction>(&present);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
instance_proc(const VkInstance instance, const char *const name) {
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0) {
    g_shim.device_proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        g_shim.instance_proc(instance, name));
    return reinterpret_cast<PFN_vkVoidFunction>(&device_proc);
  }
  if (std::strcmp(name, "vkGetPhysicalDeviceFeatures2") == 0) {
    g_shim.features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        g_shim.instance_proc(instance, name));
    return reinterpret_cast<PFN_vkVoidFunction>(&features);
  }
  if (std::strcmp(name, "vkGetPhysicalDeviceProperties2") == 0) {
    g_shim.properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        g_shim.instance_proc(instance, name));
    return reinterpret_cast<PFN_vkVoidFunction>(&properties);
  }
  return g_shim.instance_proc(instance, name);
}

void *resolve(void *, const char *const symbol) noexcept {
  return std::strcmp(symbol, "vkGetInstanceProcAddr") == 0
             ? reinterpret_cast<void *>(&instance_proc)
             : nullptr;
}

/// A device on the shim, which @p loader lends the system driver to.
[[nodiscard]] bool init_shimmed(nx::gfx::test::OwnedDevice &device,
                                const nx::gfx::test::OwnedDevice &loader,
                                const bool validation = false) {
  g_shim.instance_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
      gfx::native(loader).get_instance_proc_addr);
  REQUIRE(g_shim.instance_proc != nullptr);
  g_shim.presents.store(0, std::memory_order_relaxed);
  gfx::device_desc desc{.application_name = "nx driver shim tests"};
  desc.enable_validation = desc.enable_validation || validation;
  desc.native_driver = {
      .context = nullptr, .resolve = &resolve, .identity = "driver shim"};
  return device.init(desc);
}

#if defined(_WIN32)
/// A window never shown, for a swapchain of its own.
class HiddenWindow {
public:
  HiddenWindow() {
    WNDCLASSW type{};
    type.lpfnWndProc = &DefWindowProcW;
    type.hInstance = GetModuleHandleW(nullptr);
    type.lpszClassName = L"nx_gfx_driver_shim_tests";
    (void)RegisterClassW(&type);
    m_window = CreateWindowExW(0, type.lpszClassName, L"", WS_OVERLAPPEDWINDOW,
                               0, 0, 64, 64, nullptr, nullptr, type.hInstance,
                               nullptr);
  }
  ~HiddenWindow() {
    if (m_window != nullptr)
      DestroyWindow(m_window);
  }
  HiddenWindow(const HiddenWindow &) = delete;
  HiddenWindow &operator=(const HiddenWindow &) = delete;

  [[nodiscard]] HWND get() const noexcept { return m_window; }

private:
  HWND m_window = nullptr;
};
#endif

} // namespace

TEST_CASE("gfx driver shim: a Vulkan 1.2 device without drawIndirectCount "
          "starts without the capability") {
  nx::gfx::test::OwnedDevice loader;
  if (!loader.init({.application_name = "nx driver shim loader"}))
    SKIP_NO_DEVICE();
  if (gfx::native(loader).api_version < VK_API_VERSION_1_2)
    SKIP("the device predates Vulkan 1.2");
  g_shim.no_draw_indirect_count = true;
  g_shim.present_out_of_date = false;
  nx::gfx::test::OwnedDevice device;
  REQUIRE(init_shimmed(device, loader));
  CHECK_FALSE(gfx::caps(device).draw_indirect_count);
  REQUIRE(gfx::begin_headless_frame(device) != nullptr);
  REQUIRE(gfx::end_headless_frame(device));
}

TEST_CASE("gfx driver shim: indirect commands a shader wrote are copied out "
          "and back on Qualcomm's driver, and left whole") {
  nx::gfx::test::OwnedDevice loader;
  if (!loader.init({.application_name = "nx driver shim loader"}))
    SKIP_NO_DEVICE();
  if (gfx::native(loader).api_version < VK_API_VERSION_1_2)
    SKIP("the device predates Vulkan 1.2");
  g_shim.no_draw_indirect_count = false;
  g_shim.present_out_of_date = false;
  for (const bool qualcomm : {false, true}) {
    g_shim.qualcomm = qualcomm;
    nx::gfx::test::OwnedDevice device;
    REQUIRE(init_shimmed(device, loader, true));
    g_shim.qualcomm = false;

    // Past one trip through the bounce, and from an offset.
    constexpr u32 WORDS = 40000;
    constexpr u32 FIRST = 4;
    const gfx::buffer_handle args =
        gfx::create_buffer(device, {.name = "shimmed args",
                                    .size = WORDS * sizeof(u32),
                                    .usage = gfx::buffer_usage::Indirect |
                                             gfx::buffer_usage::Storage,
                                    .memory = gfx::memory_usage::Readback,
                                    .persistently_mapped = true});
    REQUIRE(args.valid());
    std::vector<u32> written(WORDS);
    for (u32 i = 0; i < WORDS; ++i)
      written[i] = i * 2654435761u;
    std::memcpy(gfx::buffer_mapped(device, args), written.data(),
                WORDS * sizeof(u32));

    gfx::command_list *cmd = gfx::begin_headless_frame(device);
    REQUIRE(cmd != nullptr);
    g_shim.copies.store(0, std::memory_order_relaxed);
    const gfx::buffer_barrier read{.buffer = args,
                                   .from = gfx::resource_state::ShaderWriteOnly,
                                   .to = gfx::resource_state::IndirectBuffer,
                                   .offset = FIRST * sizeof(u32)};
    gfx::barrier(*cmd, nullptr, 0, &read, 1);
    CHECK(g_shim.copies.load(std::memory_order_relaxed) ==
          (qualcomm ? 6u : 0u));
    const gfx::buffer_barrier unwritten{
        .buffer = args,
        .from = gfx::resource_state::CopyDst,
        .to = gfx::resource_state::IndirectBuffer};
    gfx::barrier(*cmd, nullptr, 0, &unwritten, 1);
    CHECK(g_shim.copies.load(std::memory_order_relaxed) ==
          (qualcomm ? 6u : 0u));
    REQUIRE(gfx::end_headless_frame(device));
    gfx::wait_idle(device);

    CHECK(std::memcmp(gfx::buffer_mapped(device, args), written.data(),
                      WORDS * sizeof(u32)) == 0);
    gfx::destroy_buffer(device, args);
    CHECK(gfx::validation_errors(device) == 0u);
  }
}

#if defined(_WIN32)
TEST_CASE("gfx driver shim: a present the driver fails by its return value "
          "alone marks the swapchain stale") {
  nx::gfx::test::OwnedDevice loader;
  if (!loader.init({.application_name = "nx driver shim loader"}))
    SKIP_NO_DEVICE();
  g_shim.no_draw_indirect_count = false;
  g_shim.present_out_of_date = true;
  const HiddenWindow window;
  REQUIRE(window.get() != nullptr);
  nx::gfx::test::OwnedDevice device;
  REQUIRE(init_shimmed(device, loader));
  const gfx::swapchain_handle swapchain = gfx::create_swapchain(
      device, {.window = {.kind = nx::NativeWindowKind::Win32,
                          .window = window.get()},
               .width = 64,
               .height = 64});
  REQUIRE(swapchain.valid());

  REQUIRE(gfx::begin_frame(device) != nullptr);
  REQUIRE(gfx::acquire(device, swapchain) == gfx::acquire_result::Success);
  REQUIRE(gfx::end_frame(device));
  CHECK(g_shim.presents.load(std::memory_order_relaxed) == 1u);
  CHECK(gfx::swapchain_stale(device, swapchain));

  gfx::wait_idle(device);
  gfx::destroy_swapchain(device, swapchain);
}
#endif

#endif

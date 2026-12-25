#include "framework/nxtest.h"

#include "core/foundation/core/foundation.h"
#include "core/foundation/diagnostics/log.h"
#include "nx/gfx/gfx.h"
#include "nx/gfx/native.h"
#include "owned_device.h"
#include "validation_errors.h"

#if defined(NX_RHI_VULKAN)

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstring>

namespace gfx = nx::gfx;
using nx::gfx::test::OwnedDevice;
using nx::gfx::test::ValidationErrors;

namespace {

[[nodiscard]] PFN_vkGetInstanceProcAddr loader_of(const gfx::device &dev) {
  return reinterpret_cast<PFN_vkGetInstanceProcAddr>(
      gfx::native(dev).get_instance_proc_addr);
}

[[nodiscard]] bool has_validation_layer(const PFN_vkGetInstanceProcAddr gipa) {
  const auto enumerate =
      reinterpret_cast<PFN_vkEnumerateInstanceLayerProperties>(
          gipa(nullptr, "vkEnumerateInstanceLayerProperties"));
  u32 count = 0;
  if (enumerate == nullptr || enumerate(&count, nullptr) != VK_SUCCESS)
    return false;
  nx::vector<VkLayerProperties> layers(count);
  if (enumerate(&count, layers.data()) != VK_SUCCESS)
    return false;
  for (const VkLayerProperties &layer : layers)
    if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0)
      return true;
  return false;
}

/// A "custom" driver that is the system loader, found through @p context.
void *resolve_loader(void *const context, const char *const symbol) noexcept {
  return std::strcmp(symbol, "vkGetInstanceProcAddr") == 0 ? context : nullptr;
}

/// Work on @p dev that hands the driver objects the device made: a frame over
/// a texture, and a sampler left for the device's teardown to free.
void exercise(gfx::device &dev) {
  const gfx::sampler_handle sampler =
      gfx::create_sampler(dev, {.name = "two devices sampler"});
  REQUIRE(sampler.valid());
  const gfx::texture_handle texture =
      gfx::create_texture(dev, {.name = "two devices texture",
                                .format = gfx::format::RGBA8_UNORM,
                                .width = 4,
                                .height = 4,
                                .usage = gfx::texture_usage::Sampled |
                                         gfx::texture_usage::CopyDst});
  REQUIRE(texture.valid());
  gfx::command_list *cmd = nullptr;
  REQUIRE(((cmd = gfx::begin_headless_frame(dev)) != nullptr));
  gfx::barrier(*cmd,
               gfx::texture_barrier{.texture = texture,
                                    .from = gfx::resource_state::Undefined,
                                    .to = gfx::resource_state::ShaderReadOnly});
  REQUIRE(gfx::end_headless_frame(dev));
  gfx::wait_idle(dev);
  gfx::destroy_texture(dev, texture);
  gfx::destroy_sampler(dev, sampler);
}

/// Makes a device under the validation layer, then one without it (through
/// @p custom_driver, or the system loader), and frees the later one first:
/// each device's calls must stay on its own layers, or the first one's reach
/// the driver with handles the layer wrapped.
void two_devices(const bool custom_driver) {
  OwnedDevice validated;
  gfx::device_desc first{.application_name = "nx gfx validated device",
                         .enable_validation = true,
                         .enable_sync_validation = false};
  if (!validated.init(first))
    SKIP_NO_DEVICE();
  const PFN_vkGetInstanceProcAddr loader = loader_of(validated);
  REQUIRE(loader != nullptr);
  if (!has_validation_layer(loader))
    SKIP("VK_LAYER_KHRONOS_validation is not installed");

  ValidationErrors *const errors = nx::allocate<ValidationErrors>();
  nx::log::add_sink(errors);
  {
    exercise(validated);

    OwnedDevice plain;
    gfx::device_desc second{.application_name = "nx gfx plain device",
                            .enable_validation = false,
                            .enable_sync_validation = false};
    if (custom_driver)
      second.native_driver = {.context = reinterpret_cast<void *>(loader),
                              .resolve = &resolve_loader,
                              .identity = "test loader"};
    REQUIRE(plain.init(second));
    exercise(plain);
    exercise(validated);
    plain.shutdown();

    exercise(validated);
    const gfx::sampler_handle kept =
        gfx::create_sampler(validated, {.name = "freed at teardown"});
    REQUIRE(kept.valid());
    gfx::destroy_sampler(validated, kept);
    validated.shutdown();
  }
  nx::log::flush();
  const u32 counted = errors->count();
  nx::log::remove_sink(errors);
  CHECK(counted == 0u);
}

} // namespace

TEST_CASE("rhi devices: a device under the validation layer keeps its own "
          "calls after a device without it is made and freed") {
  two_devices(false);
}

TEST_CASE("rhi devices: a device on a custom driver leaves the calls of a "
          "device under the validation layer alone") {
  two_devices(true);
}

TEST_CASE("driver warm-up: a device is made during one, after one, and "
          "outlives it") {
  auto warmup = nx::make_unique<gfx::driver_warmup>();
  OwnedDevice during;
  if (!during.init({.application_name = "warm-up"}))
    SKIP_NO_DEVICE();
  warmup.reset();
  exercise(during);

  {
    const gfx::driver_warmup dropped_at_once;
  }
  OwnedDevice after;
  REQUIRE(after.init({.application_name = "warm-up"}));
  exercise(after);
}

#endif

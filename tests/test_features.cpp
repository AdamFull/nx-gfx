#include "framework/nxtest.h"
#include "pipeline_test_utils.h"

#include "core/foundation/platform/filesystem.h"
#include "nx/gfx/gfx.h"
#include "owned_device.h"
#include "validation_errors.h"

#include <array>
#include <cstring>

namespace gfx = nx::gfx;

#if defined(NX_RHI_VULKAN)

TEST_CASE("features: pipelines of one shader each see their own, and all of "
          "them where a pipeline names none") {
  nx::gfx::test::OwnedDevice owned;
  if (!owned.init(
          {.application_name = "nx features", .enable_validation = true}))
    SKIP_NO_DEVICE();
  gfx::device &device = owned;

  const nx::string base = nx::string(NX_GFX_TEST_SHADER_DIR) + "/features";
  const auto code = nx::fs::file_read(nx::fs::path_view(base + ".spv"));
  const auto reflection =
      nx::fs::file_read_text(nx::fs::path_view(base + ".refl.json"));
  if (!code.has_value() || !reflection.has_value())
    SKIP_UNBUILT("test shaders are not built in this configuration");
  const gfx::shader_handle shader = nx::gfx::test::create_shader(
      device,
      {.name = "features", .code = code->data(), .code_size = code->size()},
      reflection->view());
  REQUIRE(shader.valid());

  struct Made {
    u32 features;
    u32 passed;
  };
  for (const gfx::reflect_block &block : gfx::reflection(device, shader).blocks)
    CHECK(block.name != nx::id_string("nx_features"));
  constexpr std::array MADE{Made{~0u, 111u}, Made{0u, 0u}, Made{5u, 101u},
                            Made{2u, 10u}};
  const gfx::buffer_handle results =
      gfx::create_buffer(device, {.name = "features results",
                                  .size = sizeof(Made) * MADE.size(),
                                  .usage = gfx::buffer_usage::Storage |
                                           gfx::buffer_usage::DeviceAddress,
                                  .memory = gfx::memory_usage::Readback,
                                  .persistently_mapped = true});
  REQUIRE(results.valid());
  const u64 address = gfx::buffer_address(device, results);

  std::array<gfx::pipeline_handle, MADE.size()> pipelines;
  for (usize i = 0; i < MADE.size(); ++i) {
    gfx::shader_entry entry{.shader = shader, .entry_point = "features_main"};
    if (i != 0)
      entry.features = MADE[i].features;
    pipelines[i] = nx::gfx::test::compile_pipeline(
        device,
        gfx::compute_pipeline_desc{.name = "features", .compute = entry});
    REQUIRE(pipelines[i].valid());
  }

  auto *const errors = nx::allocate<gfx::test::ValidationErrors>();
  nx::log::add_sink(errors);
  gfx::command_list *cmd = nullptr;
  REQUIRE(((cmd = gfx::begin_headless_frame(device)) != nullptr));
  gfx::begin_compute_pass(*cmd, "features");
  for (usize i = 0; i < MADE.size(); ++i) {
    const u64 to = address + sizeof(Made) * i;
    gfx::bind_pipeline(*cmd, pipelines[i]);
    gfx::push_constants(*cmd, &to, sizeof(to));
    gfx::dispatch(*cmd, 1);
  }
  gfx::end_compute_pass(*cmd);
  REQUIRE(gfx::end_headless_frame(device));
  gfx::wait_idle(device);

  std::array<Made, MADE.size()> read;
  std::memcpy(read.data(), gfx::buffer_mapped(device, results), sizeof(read));
  for (usize i = 0; i < MADE.size(); ++i) {
    CHECK(read[i].features == MADE[i].features);
    CHECK(read[i].passed == MADE[i].passed);
  }
  CHECK(errors->count() == 0u);

  for (const gfx::pipeline_handle pipeline : pipelines)
    gfx::destroy_pipeline(device, pipeline);
  gfx::destroy_buffer(device, results);
  gfx::destroy_shader(device, shader);
}

#endif

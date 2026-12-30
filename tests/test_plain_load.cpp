#include "framework/nxtest.h"
#include "pipeline_test_utils.h"

#include "core/foundation/platform/filesystem.h"
#include "nx/gfx/gfx.h"
#include "owned_device.h"

#include <array>
#include <cstring>

#if defined(NX_RHI_VULKAN)

namespace gfx = nx::gfx;

TEST_CASE("shader pointers: a matrix loads and stores as C++ wrote it, in a "
          "plain struct and in an unmarked one") {
  nx::gfx::test::OwnedDevice owned;
  if (!owned.init(
          {.application_name = "nx plain load", .enable_validation = true}))
    SKIP_NO_DEVICE();
  gfx::device &device = owned;

  const nx::string base = nx::string(NX_GFX_TEST_SHADER_DIR) + "/plain_load";
  auto code = nx::fs::file_read(nx::fs::path_view(base + ".spv"));
  auto refl = nx::fs::file_read_text(nx::fs::path_view(base + ".refl.json"));
  if (!code.has_value() || !refl.has_value())
    SKIP_UNBUILT("test shaders are not built in this configuration");
  const gfx::shader_handle shader = nx::gfx::test::create_shader(
      device,
      {.name = "plain load", .code = code->data(), .code_size = code->size()},
      refl->view());
  REQUIRE(shader.valid());
  const gfx::pipeline_handle pipeline = nx::gfx::test::compile_pipeline(
      device, gfx::compute_pipeline_desc{
                  .name = "plain_main",
                  .compute = {.shader = shader, .entry_point = "plain_main"}});
  REQUIRE(pipeline.valid());

  using Vec4 = std::array<float, 4>;
  struct Stored {
    std::array<u32, 4> before;
    std::array<Vec4, 4> columns;
    std::array<u32, 4> after;
    bool operator==(const Stored &) const = default;
  };
  struct Memory {
    Stored from;
    Stored plain;
    Stored unmarked;
    std::array<Vec4, 4> results;
  };
  const gfx::buffer_handle data =
      gfx::create_buffer(device, {
                                     .name = "plain load memory",
                                     .size = sizeof(Memory),
                                     .usage = gfx::buffer_usage::Storage |
                                              gfx::buffer_usage::DeviceAddress,
                                     .memory = gfx::memory_usage::Readback,
                                     .persistently_mapped = true,
                                 });
  REQUIRE(data.valid());
  Memory memory{};
  memory.from = {.before = {1u, 2u, 3u, 4u},
                 .columns = {Vec4{1.f, 2.f, 3.f, 4.f}, Vec4{5.f, 6.f, 7.f, 8.f},
                             Vec4{9.f, 10.f, 11.f, 12.f},
                             Vec4{13.f, 14.f, 15.f, 16.f}},
                 .after = {5u, 6u, 7u, 8u}};
  std::memcpy(gfx::buffer_mapped(device, data), &memory, sizeof(memory));

  const u64 address = gfx::buffer_address(device, data);
  const std::array<u64, 4> push = {address, address + offsetof(Memory, plain),
                                   address + offsetof(Memory, unmarked),
                                   address + offsetof(Memory, results)};
  gfx::command_list *cmd = nullptr;
  REQUIRE(((cmd = gfx::begin_headless_frame(device)) != nullptr));
  gfx::bind_pipeline(*cmd, pipeline);
  gfx::push_constants(*cmd, push.data(), sizeof(push));
  gfx::dispatch(*cmd, 1);
  REQUIRE(gfx::end_headless_frame(device));
  gfx::wait_idle(device);
  std::memcpy(&memory, gfx::buffer_mapped(device, data), sizeof(memory));

  CHECK(memory.plain == memory.from);
  CHECK(memory.unmarked == memory.from);
  const Vec4 product{13951.f, 15062.f, 16173.f, 17284.f};
  const Vec4 row{2.f, 6.f, 10.f, 14.f};
  CHECK(memory.results[0] == product);
  CHECK(memory.results[1] == row);
  CHECK(memory.results[2] == product);
  CHECK(memory.results[3] == row);

  gfx::destroy_buffer(device, data);
  gfx::destroy_pipeline(device, pipeline);
  gfx::destroy_shader(device, shader);
}

#endif

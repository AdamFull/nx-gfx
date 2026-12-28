#include "framework/nxtest.h"
#include "pipeline_test_utils.h"

#include "core/foundation/platform/filesystem.h"
#include "nx/gfx/gfx.h"
#include "owned_device.h"

#include <cstring>

#if defined(NX_RHI_VULKAN)

namespace gfx = nx::gfx;

namespace {

struct TestDevice {
  nx::gfx::test::OwnedDevice device;
  bool ready = false;

  TestDevice() {
    ready = device.init(
        {.application_name = "nx guarded load", .enable_validation = true});
  }
};

} // namespace

TEST_CASE("shader pointers: a load is volatile and keeps its own null check "
          "behind its pointer's is_valid") {
  TestDevice fixture;
  if (!fixture.ready)
    SKIP_NO_DEVICE();
  gfx::device &device = fixture.device;

  const nx::string base = nx::string(NX_GFX_TEST_SHADER_DIR) + "/guarded_load";
  auto code = nx::fs::file_read(nx::fs::path_view(base + ".spv"));
  auto refl = nx::fs::file_read_text(nx::fs::path_view(base + ".refl.json"));
  if (!code.has_value() || !refl.has_value())
    SKIP_UNBUILT("test shaders are not built in this configuration");

  // One comparison for is_valid and one for the load. Merged into one, the
  // load has no null page left where a compiler moves it above the check.
  constexpr u32 OP_INOT_EQUAL = 171;
  constexpr u32 OP_LOAD = 61;
  constexpr u32 LOAD_ACCESS_WORD = 4;
  constexpr u32 ACCESS_VOLATILE = 1;
  constexpr usize HEADER_WORDS = 5;
  nx::vector<u32> words(code->size() / sizeof(u32));
  std::memcpy(words.data(), code->data(), words.size() * sizeof(u32));
  u32 comparisons = 0;
  u32 volatile_loads = 0;
  for (usize at = HEADER_WORDS; at < words.size();) {
    comparisons += (words[at] & 0xFFFFu) == OP_INOT_EQUAL ? 1u : 0u;
    const u32 length = words[at] >> 16;
    REQUIRE(length > 0u);
    if ((words[at] & 0xFFFFu) == OP_LOAD && length > LOAD_ACCESS_WORD &&
        (words[at + LOAD_ACCESS_WORD] & ACCESS_VOLATILE) != 0u)
      ++volatile_loads;
    at += length;
  }
  CHECK(comparisons == 2u);
  CHECK(volatile_loads == 1u);

  const gfx::shader_handle shader = nx::gfx::test::create_shader(
      device,
      {.name = "guarded load", .code = code->data(), .code_size = code->size()},
      refl->view());
  REQUIRE(shader.valid());
  const gfx::pipeline_handle guarded = nx::gfx::test::compile_pipeline(
      device,
      gfx::compute_pipeline_desc{
          .name = "guarded_main",
          .compute = {.shader = shader, .entry_point = "guarded_main"}});
  REQUIRE(guarded.valid());
  const gfx::buffer_handle data =
      gfx::create_buffer(device, {
                                     .name = "guarded load words",
                                     .size = 3 * sizeof(u32),
                                     .usage = gfx::buffer_usage::Storage |
                                              gfx::buffer_usage::DeviceAddress,
                                     .memory = gfx::memory_usage::Readback,
                                     .persistently_mapped = true,
                                 });
  REQUIRE(data.valid());
  constexpr u32 START[3] = {42u, 0u, 0u};
  std::memcpy(gfx::buffer_mapped(device, data), START, sizeof(START));
  const u64 address = gfx::buffer_address(device, data);

  struct GuardedPush {
    u64 from = 0;
    u64 to = 0;
  };
  const GuardedPush there{.from = address, .to = address + sizeof(u32)};
  const GuardedPush absent{.to = address + 2 * sizeof(u32)};
  gfx::command_list *cmd = nullptr;
  REQUIRE(((cmd = gfx::begin_headless_frame(device)) != nullptr));
  gfx::bind_pipeline(*cmd, guarded);
  gfx::push_constants(*cmd, &there, sizeof(there));
  gfx::dispatch(*cmd, 1);
  gfx::push_constants(*cmd, &absent, sizeof(absent));
  gfx::dispatch(*cmd, 1);
  REQUIRE(gfx::end_headless_frame(device));
  gfx::wait_idle(device);

  u32 got[3] = {};
  std::memcpy(got, gfx::buffer_mapped(device, data), sizeof(got));
  CHECK(got[1] == 42u);
  CHECK(got[2] == 7u);

  gfx::destroy_buffer(device, data);
  gfx::destroy_pipeline(device, guarded);
  gfx::destroy_shader(device, shader);
}

TEST_CASE("shader stack: a reservation holds on every thread and is not "
          "compiled away") {
  TestDevice fixture;
  if (!fixture.ready)
    SKIP_NO_DEVICE();
  gfx::device &device = fixture.device;

  const nx::string base = nx::string(NX_GFX_TEST_SHADER_DIR) + "/stack_reserve";
  auto code = nx::fs::file_read(nx::fs::path_view(base + ".spv"));
  auto refl = nx::fs::file_read_text(nx::fs::path_view(base + ".refl.json"));
  if (!code.has_value() || !refl.has_value())
    SKIP_UNBUILT("test shaders are not built in this configuration");

  constexpr u32 OP_TYPE_ARRAY = 28;
  constexpr usize HEADER_WORDS = 5;
  nx::vector<u32> words(code->size() / sizeof(u32));
  std::memcpy(words.data(), code->data(), words.size() * sizeof(u32));
  u32 arrays = 0;
  for (usize at = HEADER_WORDS; at < words.size();) {
    arrays += (words[at] & 0xFFFFu) == OP_TYPE_ARRAY ? 1u : 0u;
    const u32 length = words[at] >> 16;
    REQUIRE(length > 0u);
    at += length;
  }
  CHECK(arrays == 1u);

  const gfx::shader_handle shader =
      nx::gfx::test::create_shader(device,
                                   {.name = "stack reserve",
                                    .code = code->data(),
                                    .code_size = code->size()},
                                   refl->view());
  REQUIRE(shader.valid());
  const gfx::pipeline_handle reserve = nx::gfx::test::compile_pipeline(
      device,
      gfx::compute_pipeline_desc{
          .name = "reserve_main",
          .compute = {.shader = shader, .entry_point = "reserve_main"}});
  REQUIRE(reserve.valid());
  constexpr u32 THREADS = 1024;
  const gfx::buffer_handle data =
      gfx::create_buffer(device, {
                                     .name = "stack reserve words",
                                     .size = THREADS * sizeof(u32),
                                     .usage = gfx::buffer_usage::Storage |
                                              gfx::buffer_usage::DeviceAddress,
                                     .memory = gfx::memory_usage::Readback,
                                     .persistently_mapped = true,
                                 });
  REQUIRE(data.valid());
  std::memset(gfx::buffer_mapped(device, data), 0, THREADS * sizeof(u32));

  const u64 to = gfx::buffer_address(device, data);
  gfx::command_list *cmd = nullptr;
  REQUIRE(((cmd = gfx::begin_headless_frame(device)) != nullptr));
  gfx::bind_pipeline(*cmd, reserve);
  gfx::push_constants(*cmd, &to, sizeof(to));
  gfx::dispatch(*cmd, THREADS / 64);
  REQUIRE(gfx::end_headless_frame(device));
  gfx::wait_idle(device);

  nx::vector<u32> got(THREADS);
  std::memcpy(got.data(), gfx::buffer_mapped(device, data),
              THREADS * sizeof(u32));
  u32 held = 0;
  for (const u32 word : got)
    held += word == 1u ? 1u : 0u;
  CHECK(held == THREADS);

  gfx::destroy_buffer(device, data);
  gfx::destroy_pipeline(device, reserve);
  gfx::destroy_shader(device, shader);
}

#endif

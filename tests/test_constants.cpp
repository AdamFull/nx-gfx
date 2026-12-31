#include "framework/nxtest.h"
#include "pipeline_test_utils.h"

#include "core/foundation/platform/filesystem.h"
#include "nx/gfx/bindless.h"
#include "nx/gfx/gfx.h"
#include "owned_device.h"
#include "src/constant_buffers.h"
#include "validation_errors.h"

#if defined(NX_RHI_VULKAN)
#include "src/vulkan/vk_spirv.h"
#endif

#include <array>
#include <atomic>
#include <cstring>

namespace gfx = nx::gfx;

TEST_CASE("constants: an address is found in the live buffer that holds it") {
  gfx::detail::ConstantBuffers buffers;
  const auto handle = [](const u32 index) {
    return gfx::buffer_handle::from_parts(index, 1);
  };
  CHECK_FALSE(buffers.find(0).buffer.valid());
  buffers.add(4096, 512, handle(2));
  buffers.add(1024, 256, handle(1));
  buffers.add(1280, 256, handle(3));

  CHECK_FALSE(buffers.find(1023).buffer.valid());
  CHECK(buffers.find(1024).buffer == handle(1));
  CHECK(buffers.find(1279).offset == 255u);
  CHECK(buffers.find(1280).buffer == handle(3));
  CHECK_FALSE(buffers.find(1536).buffer.valid());
  CHECK(buffers.find(4352).buffer == handle(2));
  CHECK(buffers.find(4352).offset == 256u);
  CHECK_FALSE(buffers.find(4608).buffer.valid());

  buffers.remove(handle(3));
  CHECK_FALSE(buffers.find(1280).buffer.valid());
  CHECK(buffers.find(1024).buffer == handle(1));
}

#if defined(NX_RHI_VULKAN)

namespace {

struct ConstantsShader {
  nx::vector<u8> code;
  nx::string reflection;
};

[[nodiscard]] bool read_constants_shader(ConstantsShader &out) {
  const nx::string base = nx::string(NX_GFX_TEST_SHADER_DIR) + "/constants";
  auto code = nx::fs::file_read(nx::fs::path_view(base + ".spv"));
  auto refl = nx::fs::file_read_text(nx::fs::path_view(base + ".refl.json"));
  if (!code.has_value() || !refl.has_value())
    return false;
  out.code.assign(code->data(), code->data() + code->size());
  out.reflection = nx::string(refl->view());
  return true;
}

class Unbound final : public nx::log::Sink {
public:
  void write(const nx::log::Record &r) override {
    if (nx::string_view(r.message, r.length).find("has bound none") !=
        nx::string_view::npos)
      m_count.fetch_add(1, std::memory_order_relaxed);
  }
  [[nodiscard]] u32 count() const noexcept {
    return m_count.load(std::memory_order_relaxed);
  }

private:
  std::atomic<u32> m_count{0};
};

} // namespace

TEST_CASE("constants: an entry point is known to read them, itself or in a "
          "function it calls") {
  ConstantsShader shader;
  if (!read_constants_shader(shader))
    SKIP_UNBUILT("test shaders are not built in this configuration");
  nx::vector<u32> words(shader.code.size() / sizeof(u32));
  std::memcpy(words.data(), shader.code.data(), words.size() * sizeof(u32));
  const auto entries = gfx::detail::spirv_entries({words.data(), words.size()});
  REQUIRE(entries.size() == 3u);
  for (const gfx::detail::SpirvEntry &entry : entries)
    CHECK(entry.reads_constants == (entry.name != "constants_unread"));

  // Cut anywhere, it is read as far as it goes.
  for (usize size = 0; size < words.size(); size += 7)
    CHECK(gfx::detail::spirv_entries({words.data(), size}).size() <= 3u);
}

#if !NX_BUILD_SHIPPING

TEST_CASE("constants: a pass that reads them and bound none says so") {
  nx::gfx::test::OwnedDevice owned;
  if (!owned.init(
          {.application_name = "nx constants", .enable_validation = true}))
    SKIP_NO_DEVICE();
  gfx::device &device = owned;
  ConstantsShader source;
  if (!read_constants_shader(source))
    SKIP_UNBUILT("test shaders are not built in this configuration");
  const gfx::shader_handle shader =
      nx::gfx::test::create_shader(device,
                                   {.name = "constants",
                                    .code = source.code.data(),
                                    .code_size = source.code.size()},
                                   source.reflection.view());
  REQUIRE(shader.valid());
  const auto pipeline = [&](const nx::string_view entry) {
    return nx::gfx::test::compile_pipeline(
        device, gfx::compute_pipeline_desc{
                    .name = entry,
                    .compute = {.shader = shader, .entry_point = entry}});
  };
  const gfx::pipeline_handle reads = pipeline("constants_called");
  const gfx::pipeline_handle unread = pipeline("constants_unread");
  REQUIRE(reads.valid());
  REQUIRE(unread.valid());
  const gfx::buffer_handle buffer =
      gfx::create_buffer(device, {.name = "constants",
                                  .size = 1024,
                                  .usage = gfx::buffer_usage::Uniform |
                                           gfx::buffer_usage::Storage |
                                           gfx::buffer_usage::DeviceAddress,
                                  .memory = gfx::memory_usage::Upload,
                                  .persistently_mapped = true});
  REQUIRE(buffer.valid());
  const u64 address = gfx::buffer_address(device, buffer);
  const std::array<u64, 2> push{address, address + 512};

  auto *const unbound = nx::allocate<Unbound>();
  nx::log::add_sink(unbound);
  gfx::command_list *cmd = nullptr;
  REQUIRE(((cmd = gfx::begin_headless_frame(device)) != nullptr));
  const auto pass = [&](const gfx::pipeline_handle pipeline, const bool bind) {
    gfx::begin_compute_pass(*cmd, "constants");
    if (bind)
      gfx::bind_constants(*cmd, address);
    gfx::bind_pipeline(*cmd, pipeline);
    gfx::push_constants(*cmd, push.data(), sizeof(push));
    gfx::dispatch(*cmd, 1);
    gfx::end_compute_pass(*cmd);
  };
  pass(unread, false);
  pass(reads, true);
  CHECK(unbound->count() == 0u);
  // The last pass's are still there for Vulkan, and gone on Metal.
  pass(reads, false);
  CHECK(unbound->count() == 1u);
  REQUIRE(gfx::end_headless_frame(device));
  gfx::wait_idle(device);

  gfx::destroy_buffer(device, buffer);
  gfx::destroy_pipeline(device, unread);
  gfx::destroy_pipeline(device, reads);
  gfx::destroy_shader(device, shader);
}

#endif

TEST_CASE("constants: a shader reads what each pass bound, as it does through "
          "its address") {
  nx::gfx::test::OwnedDevice owned;
  if (!owned.init(
          {.application_name = "nx constants", .enable_validation = true}))
    SKIP_NO_DEVICE();
  gfx::device &device = owned;

  ConstantsShader source;
  if (!read_constants_shader(source))
    SKIP_UNBUILT("test shaders are not built in this configuration");
  const gfx::shader_handle shader =
      nx::gfx::test::create_shader(device,
                                   {.name = "constants",
                                    .code = source.code.data(),
                                    .code_size = source.code.size()},
                                   source.reflection.view());
  REQUIRE(shader.valid());
  const gfx::pipeline_handle pipeline = nx::gfx::test::compile_pipeline(
      device,
      gfx::compute_pipeline_desc{
          .name = "constants_main",
          .compute = {.shader = shader, .entry_point = "constants_main"}});
  REQUIRE(pipeline.valid());

  using Vec4 = std::array<f32, 4>;
  struct Constants {
    std::array<f32, 3> before;
    u32 count;
    std::array<Vec4, 4> columns;
    u64 words;
    std::array<f32, 2> after;
  };
  constexpr usize STRIDE = gfx::CONSTANTS_ALIGNMENT;
  constexpr usize COPIES = 3;
  using Results = std::array<Vec4, 6>;

  // Ends on the last copy, so its descriptor would run past the buffer if the
  // device left it no room.
  const gfx::buffer_handle constants = gfx::create_buffer(
      device,
      {.name = "constants",
       .size = STRIDE * (COPIES - 1) + sizeof(Constants),
       .usage = gfx::buffer_usage::Uniform | gfx::buffer_usage::DeviceAddress,
       .memory = gfx::memory_usage::Upload,
       .persistently_mapped = true});
  const gfx::buffer_handle data = gfx::create_buffer(
      device,
      {.name = "constants results",
       .size = sizeof(Results) * COPIES + sizeof(u32) * 2 * COPIES,
       .usage = gfx::buffer_usage::Storage | gfx::buffer_usage::DeviceAddress,
       .memory = gfx::memory_usage::Readback,
       .persistently_mapped = true});
  REQUIRE(constants.valid());
  REQUIRE(data.valid());
  const u64 from = gfx::buffer_address(device, constants);
  const u64 to = gfx::buffer_address(device, data);
  auto *const mapped = static_cast<u8 *>(gfx::buffer_mapped(device, constants));
  auto *const results = static_cast<u8 *>(gfx::buffer_mapped(device, data));
  for (usize i = 0; i < COPIES; ++i) {
    const f32 at = nx::cast<f32>(i);
    const u64 words = sizeof(Results) * COPIES + sizeof(u32) * 2 * i;
    const Constants held{
        .before = {at, at + 1.f, at + 2.f},
        .count = nx::cast<u32>(i) + 7u,
        .columns = {Vec4{at + 1.f, 2.f, 3.f, 4.f}, Vec4{5.f, 6.f, 7.f, 8.f},
                    Vec4{9.f, 10.f, 11.f, 12.f}, Vec4{13.f, 14.f, 15.f, 16.f}},
        .words = to + words,
        .after = {at + 3.f, at + 4.f}};
    std::memcpy(mapped + STRIDE * i, &held, sizeof(held));
    const std::array<u32, 2> named{0u, nx::cast<u32>(i) + 20u};
    std::memcpy(results + words, named.data(), sizeof(named));
  }

  auto *const errors = nx::allocate<gfx::test::ValidationErrors>();
  nx::log::add_sink(errors);
  gfx::command_list *cmd = nullptr;
  REQUIRE(((cmd = gfx::begin_headless_frame(device)) != nullptr));
  gfx::begin_compute_pass(*cmd, "constants");
  gfx::bind_pipeline(*cmd, pipeline);
  for (usize i = 0; i < COPIES; ++i) {
    const std::array<u64, 2> push{from + STRIDE * i, to + sizeof(Results) * i};
    gfx::bind_constants(*cmd, from + STRIDE * i);
    gfx::push_constants(*cmd, push.data(), sizeof(push));
    gfx::dispatch(*cmd, 1);
  }
  gfx::end_compute_pass(*cmd);
  REQUIRE(gfx::end_headless_frame(device));
  gfx::wait_idle(device);

  for (usize i = 0; i < COPIES; ++i) {
    Results read;
    std::memcpy(&read, results + sizeof(Results) * i, sizeof(read));
    const f32 at = nx::cast<f32>(i);
    CHECK(read[0] == Vec4{at, at + 1.f, at + 2.f, at + 7.f});
    CHECK(read[1] == Vec4{13951.f + at, 15062.f, 16173.f, 17284.f});
    CHECK(read[2] == Vec4{at + 3.f, at + 4.f, at + 20.f, 0.f});
    for (usize k = 0; k < 3; ++k)
      CHECK(read[k] == read[k + 3]);
  }
  CHECK(errors->count() == 0u);

  gfx::destroy_buffer(device, data);
  gfx::destroy_buffer(device, constants);
  gfx::destroy_pipeline(device, pipeline);
  gfx::destroy_shader(device, shader);
}

#endif

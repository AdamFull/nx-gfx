#include "core/foundation/diagnostics/log.h"
#include "core/foundation/platform/filesystem.h"
#include "framework/nxtest.h"
#include "owned_device.h"
#include "pipeline_test_utils.h"
#include "validation_errors.h"

#include "nx/gfx/bindless.h"
#include "nx/gfx/commands.h"
#include "nx/gfx/device.h"
#include "nx/gfx/frame.h"
#include "nx/gfx/native.h"
#include "nx/gfx/resources.h"
#include "nx/gfx/upload.h"

#include <atomic>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

// Only the nx/gfx headers: a consumer reaches the device without any of the
// backend's.

namespace {

namespace gfx = nx::gfx;

struct Device {
  gfx::device *dev = nullptr;

  Device() {
    auto made = gfx::create_device({.application_name = "nx gfx tests"});
    if (made)
      dev = made.value();
  }

  ~Device() { gfx::destroy_device(dev); }

  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
};

std::vector<u8> pattern(const u32 bytes, const u8 seed) {
  std::vector<u8> out(bytes);
  for (u32 i = 0; i < bytes; ++i)
    out[i] = nx::cast<u8>(i * 31 + seed);
  return out;
}

/// Counts what the uploader warns about: a readback it can only do wrong.
class UploadWarnings final : public nx::log::Sink {
public:
  void write(const nx::log::Record &record) override {
    if (record.level >= nx::log::Level::Warn && record.category != nullptr &&
        std::strcmp(record.category->name, "upload") == 0)
      m_count.fetch_add(1, std::memory_order_relaxed);
  }
  [[nodiscard]] u32 count() const noexcept {
    return m_count.load(std::memory_order_relaxed);
  }

private:
  std::atomic<u32> m_count{0};
};

gfx::buffer_handle readback_buffer(gfx::device &dev, const u64 size) {
  return gfx::create_buffer(dev, {.name = "readback",
                                  .size = size,
                                  .usage = gfx::buffer_usage::CopyDst,
                                  .memory = gfx::memory_usage::Readback,
                                  .persistently_mapped = true});
}

gfx::buffer_handle source_buffer(gfx::device &dev,
                                 const std::vector<u8> &bytes) {
  const gfx::buffer_handle buffer = gfx::create_buffer(
      dev, {.name = "source",
            .size = bytes.size(),
            .usage = gfx::buffer_usage::CopySrc | gfx::buffer_usage::CopyDst});
  const gfx::upload_ticket ticket =
      gfx::upload_buffer(dev, buffer, 0, bytes, gfx::resource_state::CopySrc);
  gfx::wait_upload(dev, ticket);
  return buffer;
}

} // namespace

TEST_CASE("gfx: a device made through the free functions reports its caps") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  CHECK(!gfx::caps(dev).device_name.empty());
  CHECK(gfx::frames_in_flight(dev) > 0);
  CHECK(gfx::device_status(dev) == gfx::gpu_device_status::Ready);
}

TEST_CASE("gfx: a device made without mesh shaders has none, where the GPU "
          "has them too") {
  auto made = gfx::create_device(
      {.application_name = "nx gfx tests", .mesh_shaders = false});
  if (!made)
    SKIP_NO_DEVICE();
  CHECK_FALSE(gfx::caps(*made.value()).mesh_shaders);
  CHECK(gfx::device_status(*made.value()) == gfx::gpu_device_status::Ready);
  gfx::destroy_device(made.value());
}

#if defined(NX_RHI_VULKAN)
TEST_CASE("gfx: a device whose driver cannot load is refused, and says why") {
  const gfx::device_desc desc{
      .application_name = "nx gfx tests",
      .native_driver = {.resolve = [](void *, const char *) noexcept -> void * {
                          return nullptr;
                        },
                        .identity = "empty driver"}};
  auto made = gfx::create_device(desc);
  REQUIRE(!made);
  CHECK(made.error().report.failure == gfx::device_init_failure::Failed);
  CHECK(nx::string_view(made.error().message).find("empty driver") !=
        nx::string_view::npos);
}
#endif

TEST_CASE("gfx: a sampler past the bindless array is refused") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  std::vector<gfx::sampler_handle> made;
  bool refused = false;
  for (u32 i = 0; i <= gfx::MAX_BINDLESS_SAMPLERS && !refused; ++i) {
    const gfx::sampler_handle sampler =
        gfx::create_sampler(dev, {.name = "filler"});
    if (!sampler.valid()) {
      refused = true;
      break;
    }
    CHECK(gfx::sampler_index(dev, sampler) < gfx::MAX_BINDLESS_SAMPLERS);
    made.push_back(sampler);
  }
  CHECK(refused);
  for (const gfx::sampler_handle sampler : made)
    gfx::destroy_sampler(dev, sampler);
}

TEST_CASE("gfx: buffer bytes go up and come back") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  const std::vector<u8> bytes = pattern(4096, 7);
  const gfx::buffer_handle buffer = source_buffer(dev, bytes);
  REQUIRE(buffer.valid());

  const gfx::readback_result read =
      gfx::read_buffer(dev, buffer, 0, bytes.size());
  gfx::wait_upload(dev, read.ticket);
  REQUIRE(gfx::upload_complete(dev, read.ticket));
  REQUIRE(read.size == bytes.size());
  CHECK(std::memcmp(read.data, bytes.data(), bytes.size()) == 0);
  CHECK(gfx::upload_stats(dev).total_submits > 0);

  gfx::destroy_buffer(dev, buffer);
}

TEST_CASE("gfx: a readback's bytes survive a later readback of the same "
          "size while the result lives") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  const std::vector<u8> first_bytes = pattern(4096, 3);
  const std::vector<u8> second_bytes = pattern(4096, 11);
  const gfx::buffer_handle first = source_buffer(dev, first_bytes);
  const gfx::buffer_handle second = source_buffer(dev, second_bytes);
  REQUIRE(first.valid());
  REQUIRE(second.valid());

  const gfx::readback_result kept =
      gfx::read_buffer(dev, first, 0, first_bytes.size());
  gfx::wait_upload(dev, kept.ticket);
  REQUIRE(kept.size == first_bytes.size());
  {
    const gfx::readback_result later =
        gfx::read_buffer(dev, second, 0, second_bytes.size());
    gfx::wait_upload(dev, later.ticket);
    REQUIRE(later.size == second_bytes.size());
    CHECK(later.data != kept.data);
    CHECK(std::memcmp(later.data, second_bytes.data(), second_bytes.size()) ==
          0);
  }
  CHECK(std::memcmp(kept.data, first_bytes.data(), first_bytes.size()) == 0);

  gfx::destroy_buffer(dev, first);
  gfx::destroy_buffer(dev, second);
}

TEST_CASE("gfx: staging a live readback holds stays, and is freed some "
          "frames after it is let go") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  const std::vector<u8> bytes = pattern(3u * 1024u * 1024u, 9);
  const gfx::buffer_handle buffer = source_buffer(dev, bytes);
  REQUIRE(buffer.valid());
  const usize before = gfx::upload_stats(dev).extra_buffers;
  const auto run_frames = [&](const u32 count) {
    for (u32 i = 0; i < count; ++i) {
      REQUIRE(gfx::begin_headless_frame(dev) != nullptr);
      REQUIRE(gfx::end_headless_frame(dev));
    }
  };

  std::optional<gfx::readback_result> read =
      gfx::read_buffer(dev, buffer, 0, bytes.size());
  gfx::wait_upload(dev, read->ticket);
  REQUIRE(gfx::upload_stats(dev).extra_buffers == before + 1);
  run_frames(600);
  CHECK(gfx::upload_stats(dev).extra_buffers == before + 1);
  CHECK(std::memcmp(read->data, bytes.data(), bytes.size()) == 0);

  read.reset();
  u32 frames = 0;
  while (gfx::upload_stats(dev).extra_buffers > before && frames < 600) {
    run_frames(1);
    ++frames;
  }
  CHECK(gfx::upload_stats(dev).extra_buffers == before);
  CHECK(frames > 1u);

  gfx::destroy_buffer(dev, buffer);
}

TEST_CASE("gfx: a readback sees what the frames before it wrote") {
  nx::gfx::test::OwnedDevice dev;
  if (!dev.init({.application_name = "nx gfx tests"}))
    SKIP_NO_DEVICE();

  const std::vector<u8> bytes = pattern(1024, 5);
  const gfx::buffer_handle source = source_buffer(dev, bytes);
  const gfx::buffer_handle target = gfx::create_buffer(
      dev, {.name = "frame written",
            .size = bytes.size(),
            .usage = gfx::buffer_usage::CopySrc | gfx::buffer_usage::CopyDst});
  REQUIRE(source.valid());
  REQUIRE(target.valid());

  const std::vector<u8> first = pattern(4 * 4 * 4, 11);
  const std::vector<u8> second = pattern(4 * 4 * 4, 97);
  const gfx::texture_handle texture = gfx::create_texture(
      dev, {.name = "frame written",
            .format = gfx::format::RGBA8_UNORM,
            .width = 4,
            .height = 4,
            .usage = gfx::texture_usage::Sampled | gfx::texture_usage::CopyDst |
                     gfx::texture_usage::CopySrc});
  REQUIRE(texture.valid());
  const gfx::image_subresource whole{
      .size = first.size(), .width = 4, .height = 4, .row_pitch = 16};
  gfx::wait_upload(dev, gfx::upload_texture(dev, texture, first, {&whole, 1}));

  // The frame takes the texture over from the copy queue; the next upload into
  // it is then the frame's to run, as is the copy into the target.
  gfx::command_list *cmd = gfx::begin_headless_frame(dev);
  REQUIRE(cmd != nullptr);
  REQUIRE(gfx::end_headless_frame(dev));
  gfx::wait_upload(dev, gfx::upload_texture(dev, texture, second, {&whole, 1}));
  cmd = gfx::begin_headless_frame(dev);
  REQUIRE(cmd != nullptr);
  const gfx::buffer_barrier to_copy{.buffer = target,
                                    .to = gfx::resource_state::CopyDst};
  gfx::barrier(*cmd, nullptr, 0, &to_copy, 1);
  CHECK(gfx::copy_buffer(*cmd, source, 0, target, 0, bytes.size()));
  REQUIRE(gfx::end_headless_frame(dev));

  UploadWarnings *const warnings = nx::allocate<UploadWarnings>();
  nx::log::add_sink(warnings);
  const gfx::readback_result buffer_read =
      gfx::read_buffer(dev, target, 0, bytes.size());
  gfx::wait_upload(dev, buffer_read.ticket);
  REQUIRE(buffer_read.size == bytes.size());
  CHECK(std::memcmp(buffer_read.data, bytes.data(), bytes.size()) == 0);

  const gfx::readback_result texture_read = gfx::read_texture(dev, texture);
  gfx::wait_upload(dev, texture_read.ticket);
  REQUIRE(texture_read.size == second.size());
  CHECK(std::memcmp(texture_read.data, second.data(), second.size()) == 0);
  nx::log::flush();
  CHECK(warnings->count() == 0u);
  nx::log::remove_sink(warnings);

  gfx::destroy_texture(dev, texture);
  gfx::destroy_buffer(dev, target);
  gfx::destroy_buffer(dev, source);
}

TEST_CASE("gfx: a texture placed in a heap is read through its bindless "
          "slot") {
  nx::gfx::test::OwnedDevice dev;
  if (!dev.init({.application_name = "nx gfx tests"}))
    SKIP_NO_DEVICE();
  const bool metal = gfx::native(dev).api == gfx::native_api::Metal;
  const nx::string base = nx::string(NX_GFX_TEST_SHADER_DIR) + "/native_read";
  auto code = nx::fs::file_read(
      nx::fs::path_view(base + (metal ? ".metallib" : ".spv")));
  auto refl = nx::fs::file_read_text(nx::fs::path_view(base + ".refl.json"));
  if (!code.has_value() || !refl.has_value())
    SKIP_UNBUILT("test shaders are not built in this configuration");

  const gfx::shader_handle shader = nx::gfx::test::create_shader(
      dev,
      {.name = "heap read", .code = code->data(), .code_size = code->size()},
      refl->view());
  REQUIRE(shader.valid());
  const gfx::pipeline_handle read = nx::gfx::test::compile_pipeline(
      dev, gfx::compute_pipeline_desc{
               .name = "heap read",
               .compute = {.shader = shader, .entry_point = "read_main"}});
  REQUIRE(read.valid());

  const gfx::texture_desc placed{.name = "heap placed",
                                 .format = gfx::format::RGBA32_FLOAT,
                                 .width = 4,
                                 .height = 4,
                                 .usage = gfx::texture_usage::Sampled |
                                          gfx::texture_usage::CopyDst};
  const gfx::memory_requirements needs = gfx::texture_requirements(dev, placed);
  REQUIRE(needs.size > 0);
  const gfx::heap_handle heap = gfx::create_heap(
      dev,
      {.name = "heap read", .size = needs.size, .alignment = needs.alignment});
  REQUIRE(heap.valid());
  const gfx::texture_handle texture =
      gfx::create_texture_in_heap(dev, placed, heap, 0);
  REQUIRE(texture.valid());

  constexpr float TEXEL[4] = {0.25f, 0.5f, 0.75f, 1.0f};
  std::vector<u8> texels(4 * 4 * sizeof(TEXEL));
  for (usize i = 0; i < texels.size(); i += sizeof(TEXEL))
    std::memcpy(texels.data() + i, TEXEL, sizeof(TEXEL));
  const gfx::image_subresource whole{
      .size = texels.size(), .width = 4, .height = 4, .row_pitch = 64};
  gfx::wait_upload(dev, gfx::upload_texture(dev, texture, texels, {&whole, 1}));

  const gfx::buffer_handle out =
      gfx::create_buffer(dev, {.name = "heap read out",
                               .size = sizeof(TEXEL),
                               .usage = gfx::buffer_usage::Storage |
                                        gfx::buffer_usage::DeviceAddress,
                               .memory = gfx::memory_usage::Readback,
                               .persistently_mapped = true});
  REQUIRE(out.valid());
  std::memset(gfx::buffer_mapped(dev, out), 0, sizeof(TEXEL));

  struct Push {
    u64 out = 0;
    u32 texture = 0;
  };
  const Push push{.out = gfx::buffer_address(dev, out),
                  .texture = NxTexture2D<float>::from_indices(
                                 gfx::texture_index(dev, texture), 0)
                                 .value};
  gfx::command_list *cmd = gfx::begin_headless_frame(dev);
  REQUIRE(cmd != nullptr);
  gfx::bind_pipeline(*cmd, read);
  gfx::push_constants(*cmd, &push, sizeof(push));
  gfx::dispatch(*cmd, 1);
  REQUIRE(gfx::end_headless_frame(dev));
  gfx::wait_idle(dev);

  float got[4] = {};
  std::memcpy(got, gfx::buffer_mapped(dev, out), sizeof(got));
  CHECK(std::memcmp(got, TEXEL, sizeof(TEXEL)) == 0);

  gfx::destroy_buffer(dev, out);
  gfx::destroy_texture(dev, texture);
  gfx::destroy_heap(dev, heap);
  gfx::destroy_pipeline(dev, read);
  gfx::destroy_shader(dev, shader);
}

TEST_CASE("gfx: a device shut down with a heap still made frees it") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  const gfx::heap_handle heap =
      gfx::create_heap(*fixture.dev, {.name = "left", .size = 1 << 20});
  CHECK(heap.valid());
}

TEST_CASE("gfx: a query pool destroyed under a hold stays until the held work "
          "is released") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;
  if (!gfx::caps(dev).timestamps)
    SKIP("no timestamps");

  const gfx::query_pool_handle pool = gfx::create_timestamp_pool(dev, 1);
  REQUIRE(pool.valid());
  gfx::command_list *cmd = gfx::begin_headless_frame(dev);
  REQUIRE(cmd != nullptr);
  gfx::reset_queries(*cmd, pool, 0, 1);
  gfx::write_timestamp(*cmd, pool, 0);
  REQUIRE(gfx::end_headless_frame(dev));
  gfx::wait_idle(dev);
  u64 stamp = 0;
  REQUIRE(gfx::read_timestamps(dev, pool, {&stamp, 1}));

  gfx::hold_retirements(dev, 1);
  gfx::destroy_query_pool(dev, pool);
  gfx::wait_idle(dev);
  CHECK(gfx::read_timestamps(dev, pool, {&stamp, 1}));
  gfx::release_retirements(dev, 1);
  gfx::wait_idle(dev);
  CHECK_FALSE(gfx::read_timestamps(dev, pool, {&stamp, 1}));
}

TEST_CASE("gfx: an upload is not ready while the staging ring is full") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  const u32 bytes = 12u * 1024u * 1024u;
  const u64 ring = gfx::upload_stats(dev).ring_capacity;
  REQUIRE(ring < 3u * bytes);
  CHECK(gfx::upload_ready(dev, bytes));

  // Recorded and not submitted, so the GPU can give none of it back yet.
  const std::vector<u8> data = pattern(bytes, 7);
  gfx::upload_ticket last;
  for (u32 i = 0; i < 2; ++i) {
    const gfx::buffer_handle buffer = gfx::create_buffer(
        dev, {.name = "ring filler",
              .size = bytes,
              .usage = gfx::buffer_usage::CopyDst});
    REQUIRE(buffer.valid());
    last = gfx::upload_buffer(dev, buffer, 0, data,
                              gfx::resource_state::CopySrc);
    REQUIRE(last.valid());
  }
  const u64 submits = gfx::upload_stats(dev).total_submits;
  CHECK_FALSE(gfx::upload_ready(dev, bytes));
  CHECK(gfx::upload_ready(dev, 1024u));
  // One past half the ring takes staging of its own.
  CHECK(gfx::upload_ready(dev, ring));

  // Asking submitted what holds the ring, so it comes back by itself.
  CHECK(gfx::upload_stats(dev).total_submits > submits);
  gfx::wait_upload(dev, last);
  CHECK(gfx::upload_ready(dev, bytes));
}

TEST_CASE("gfx: uploads that overrun the staging ring wait for it and land") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  // Under half the ring each, so they stay on it, and four of them in one go
  // so later ones wait for the ring to come back.
  const u32 bytes = 12u * 1024u * 1024u;
  REQUIRE(gfx::upload_stats(dev).ring_capacity < 3u * bytes);
  std::vector<gfx::buffer_handle> buffers;
  std::vector<std::vector<u8>> patterns;
  gfx::upload_ticket last;
  for (u8 i = 0; i < 4; ++i) {
    patterns.push_back(pattern(bytes, nx::cast<u8>(i * 53 + 1)));
    buffers.push_back(gfx::create_buffer(
        dev,
        {.name = "ring overrun",
         .size = bytes,
         .usage = gfx::buffer_usage::CopySrc | gfx::buffer_usage::CopyDst}));
    REQUIRE(buffers.back().valid());
    last = gfx::upload_buffer(dev, buffers.back(), 0, patterns.back(),
                              gfx::resource_state::CopySrc);
    REQUIRE(last.valid());
  }
  gfx::wait_upload(dev, last);
  CHECK(gfx::upload_stats(dev).extra_buffers == 0u);

  for (usize i = 0; i < buffers.size(); ++i) {
    const gfx::readback_result read =
        gfx::read_buffer(dev, buffers[i], 0, bytes);
    gfx::wait_upload(dev, read.ticket);
    REQUIRE(read.size == bytes);
    CHECK(std::memcmp(read.data, patterns[i].data(), bytes) == 0);
    gfx::destroy_buffer(dev, buffers[i]);
  }
}

TEST_CASE("gfx: an upload into a buffer a frame still reads waits for that "
          "frame") {
  nx::gfx::test::OwnedDevice dev;
  if (!dev.init({.application_name = "nx gfx tests"}))
    SKIP_NO_DEVICE();

  const std::vector<u8> first = pattern(64 << 10, 7);
  const std::vector<u8> second = pattern(64 << 10, 201);
  const gfx::buffer_handle source = source_buffer(dev, first);
  const gfx::buffer_handle before = readback_buffer(dev, first.size());
  const gfx::buffer_handle after = readback_buffer(dev, first.size());
  // Keeps the frame busy long past the copy queue's turn before it reads.
  constexpr u64 BUSY_BYTES = 256ull << 20;
  const gfx::buffer_desc busy_desc{.name = "busy",
                                   .size = BUSY_BYTES,
                                   .usage = gfx::buffer_usage::CopySrc |
                                            gfx::buffer_usage::CopyDst};
  const gfx::buffer_handle busy_from = gfx::create_buffer(dev, busy_desc);
  const gfx::buffer_handle busy_to = gfx::create_buffer(dev, busy_desc);
  REQUIRE(source.valid());
  REQUIRE(before.valid());
  REQUIRE(after.valid());
  REQUIRE(busy_from.valid());
  REQUIRE(busy_to.valid());

  nx::gfx::test::ValidationErrors *const errors =
      nx::allocate<nx::gfx::test::ValidationErrors>();
  nx::log::add_sink(errors);
  const gfx::buffer_barrier to_copy[] = {
      {.buffer = before, .to = gfx::resource_state::CopyDst},
      {.buffer = after, .to = gfx::resource_state::CopyDst},
      {.buffer = busy_from, .to = gfx::resource_state::CopySrc},
      {.buffer = busy_to, .to = gfx::resource_state::CopyDst}};
  const gfx::buffer_barrier busy_done{.buffer = busy_to,
                                      .to = gfx::resource_state::CopySrc};
  gfx::command_list *cmd = gfx::begin_frame(dev);
  REQUIRE(cmd != nullptr);
  gfx::barrier(*cmd, nullptr, 0, to_copy, 4);
  CHECK(gfx::copy_buffer(*cmd, busy_from, 0, busy_to, 0, BUSY_BYTES));
  gfx::barrier(*cmd, nullptr, 0, &busy_done, 1);
  CHECK(gfx::copy_buffer(*cmd, source, 0, before, 0, first.size()));
  REQUIRE(gfx::end_frame(dev));

  // A frame that waits for nothing: it is still reading the source when the
  // upload below is made.
  const gfx::upload_ticket rewrite =
      gfx::upload_buffer(dev, source, 0, second, gfx::resource_state::CopySrc);
  cmd = gfx::begin_frame(dev);
  REQUIRE(cmd != nullptr);
  CHECK(gfx::copy_buffer(*cmd, source, 0, after, 0, second.size()));
  REQUIRE(gfx::end_frame(dev));
  gfx::wait_upload(dev, rewrite);
  gfx::wait_idle(dev);

  gfx::invalidate_buffer(dev, before);
  gfx::invalidate_buffer(dev, after);
  CHECK(std::memcmp(gfx::buffer_mapped(dev, before), first.data(),
                    first.size()) == 0);
  CHECK(std::memcmp(gfx::buffer_mapped(dev, after), second.data(),
                    second.size()) == 0);
  nx::log::flush();
  CHECK(errors->count() == 0u);
  nx::log::remove_sink(errors);

  gfx::destroy_buffer(dev, busy_to);
  gfx::destroy_buffer(dev, busy_from);
  gfx::destroy_buffer(dev, after);
  gfx::destroy_buffer(dev, before);
  gfx::destroy_buffer(dev, source);
}

TEST_CASE("gfx: an upload made while a frame records keeps its bytes until "
          "the next frame copies them") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  // One that stays on the staging ring, and one past half of it, which takes
  // staging of its own.
  const u64 ring = gfx::upload_stats(dev).ring_capacity;
  for (const u64 bytes : {ring * 3 / 8, ring / 2 + 65536}) {
    const std::vector<u8> before = pattern(bytes, 11);
    const std::vector<u8> wanted = pattern(bytes, 7);
    const std::vector<u8> other = pattern(bytes, 201);
    const gfx::buffer_handle target = source_buffer(dev, before);
    REQUIRE(target.valid());

    REQUIRE(gfx::begin_headless_frame(dev) != nullptr);
    CHECK(
        gfx::upload_buffer(dev, target, 0, wanted, gfx::resource_state::CopySrc)
            .ok());
    REQUIRE(gfx::end_headless_frame(dev));

    // The frame is done, and what it left to the next one is not copied yet.
    std::vector<gfx::buffer_handle> others;
    const auto upload_other = [&] {
      others.push_back(source_buffer(dev, other));
      REQUIRE(others.back().valid());
    };
    for (u32 i = 0; i < 3; ++i)
      upload_other();
    REQUIRE(gfx::begin_headless_frame(dev) != nullptr);
    upload_other();
    REQUIRE(gfx::end_headless_frame(dev));

    const gfx::readback_result read = gfx::read_buffer(dev, target, 0, bytes);
    gfx::wait_upload(dev, read.ticket);
    REQUIRE(read.size == bytes);
    CHECK(std::memcmp(read.data, wanted.data(), bytes) == 0);
    for (const gfx::buffer_handle buffer : others)
      gfx::destroy_buffer(dev, buffer);
    gfx::destroy_buffer(dev, target);
  }
  // Nothing is left holding the ring.
  gfx::wait_idle(dev);
  CHECK(gfx::upload_ready(dev, ring * 3 / 8));
}

TEST_CASE("gfx: a headless frame's list copies one buffer into another") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  const std::vector<u8> bytes = pattern(1024, 3);
  const gfx::buffer_handle source = source_buffer(dev, bytes);
  const gfx::buffer_handle target = readback_buffer(dev, bytes.size());
  REQUIRE(source.valid());
  REQUIRE(target.valid());

  gfx::command_list *cmd = gfx::begin_headless_frame(dev);
  REQUIRE(cmd != nullptr);
  const gfx::buffer_barrier to_copy{.buffer = target,
                                    .to = gfx::resource_state::CopyDst};
  gfx::barrier(*cmd, nullptr, 0, &to_copy, 1);
  CHECK(gfx::copy_buffer(*cmd, source, 0, target, 0, bytes.size()));
  REQUIRE(gfx::end_headless_frame(dev));

  gfx::invalidate_buffer(dev, target);
  CHECK(std::memcmp(gfx::buffer_mapped(dev, target), bytes.data(),
                    bytes.size()) == 0);

  gfx::destroy_buffer(dev, target);
  gfx::destroy_buffer(dev, source);
}

TEST_CASE("gfx: a barrier naming every mip advances the texture's state, one "
          "over part of it that skips tracking does not") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;

  const gfx::texture_handle texture =
      gfx::create_texture(dev, {.name = "tracked mips",
                                .format = gfx::format::RGBA8_UNORM,
                                .width = 8,
                                .height = 8,
                                .mip_levels = 3,
                                .usage = gfx::texture_usage::Sampled |
                                         gfx::texture_usage::CopyDst});
  REQUIRE(texture.valid());

  gfx::command_list *cmd = gfx::begin_headless_frame(dev);
  REQUIRE(cmd != nullptr);
  gfx::barrier(*cmd, gfx::texture_barrier{.texture = texture,
                                          .to = gfx::resource_state::CopyDst});
  CHECK(gfx::texture_state(dev, texture) == gfx::resource_state::CopyDst);
  gfx::barrier(*cmd,
               gfx::texture_barrier{.texture = texture,
                                    .to = gfx::resource_state::ShaderReadOnly,
                                    .base_mip = 0,
                                    .mip_count = 3});
  CHECK(gfx::texture_state(dev, texture) ==
        gfx::resource_state::ShaderReadOnly);

  const gfx::texture_barrier mip{.texture = texture,
                                 .from = gfx::resource_state::ShaderReadOnly,
                                 .to = gfx::resource_state::CopyDst,
                                 .base_mip = 1,
                                 .mip_count = 1};
  gfx::barrier(*cmd, &mip, 1, nullptr, 0, gfx::state_tracking::Skip);
  const gfx::texture_barrier back{.texture = texture,
                                  .from = gfx::resource_state::CopyDst,
                                  .to = gfx::resource_state::ShaderReadOnly,
                                  .base_mip = 1,
                                  .mip_count = 1};
  gfx::barrier(*cmd, &back, 1, nullptr, 0, gfx::state_tracking::Skip);
  CHECK(gfx::texture_state(dev, texture) ==
        gfx::resource_state::ShaderReadOnly);
  REQUIRE(gfx::end_headless_frame(dev));

  gfx::destroy_texture(dev, texture);
}

TEST_CASE("gfx: each list of a split is its own, and a frame splits twice") {
  Device fixture;
  if (fixture.dev == nullptr)
    SKIP_NO_DEVICE();
  gfx::device &dev = *fixture.dev;
  if (!gfx::caps(dev).parallel_recording)
    SKIP("the device records on one thread");

  constexpr u32 PART = 256;
  constexpr u32 PARTS = 5;
  const std::vector<u8> bytes = pattern(PART * PARTS, 11);
  const gfx::buffer_handle source = source_buffer(dev, bytes);
  const gfx::buffer_handle target = readback_buffer(dev, bytes.size());
  REQUIRE(source.valid());
  REQUIRE(target.valid());

  gfx::command_list *frame = gfx::begin_headless_frame(dev);
  REQUIRE(frame != nullptr);
  const gfx::buffer_barrier to_copy{.buffer = target,
                                    .to = gfx::resource_state::CopyDst};
  gfx::barrier(*frame, nullptr, 0, &to_copy, 1);

  // Three lists, then two more in a second split: one part each.
  u32 part = 0;
  for (const u32 count : {3u, 2u}) {
    const gfx::recording_split split = gfx::split_frame(dev, *frame, count);
    REQUIRE(split.count == count);
    CHECK(gfx::begin_recording(dev, split, count) == nullptr);
    std::vector<gfx::command_list *> lists;
    for (u32 i = 0; i < count; ++i) {
      gfx::command_list *list = gfx::begin_recording(dev, split, i);
      REQUIRE(list != nullptr);
      CHECK(list != frame);
      for (gfx::command_list *other : lists)
        CHECK(list != other);
      lists.push_back(list);
    }
    for (gfx::command_list *list : lists) {
      CHECK(gfx::copy_buffer(*list, source, u64{part} * PART, target,
                             u64{part} * PART, PART));
      gfx::end_recording(dev, *list);
      ++part;
    }
  }
  REQUIRE(gfx::end_headless_frame(dev));

  gfx::invalidate_buffer(dev, target);
  CHECK(std::memcmp(gfx::buffer_mapped(dev, target), bytes.data(),
                    bytes.size()) == 0);

  gfx::destroy_buffer(dev, target);
  gfx::destroy_buffer(dev, source);
}

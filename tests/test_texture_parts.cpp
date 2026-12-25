#include "framework/nxtest.h"
#include "pipeline_test_utils.h"

#include "core/foundation/platform/filesystem.h"
#include "core/foundation/strings/format.h"
#include "nx/gfx/gfx.h"
#include "owned_device.h"
#include "src/texture_part.h"

#include <algorithm>
#include <cstring>

namespace gfx = nx::gfx;
using gfx::BINDLESS_INVALID_INDEX;
using gfx::resource_state;
using gfx::texture_dimension;
using gfx::texture_part;

namespace {

constexpr u32 SIZE = 16;
constexpr u32 MIPS = 4;
constexpr u32 LAYERS = 3;

struct Rgba {
  float r, g, b, a;
};

struct Push {
  u64 out = 0;
  u32 output = 0;
  u32 source = 0;
  float value = 0.0f;
  u32 at = 0;
};

struct Parts {
  gfx::test::OwnedDevice device;
  gfx::shader_handle shader;
  gfx::pipeline_handle fill;
  gfx::pipeline_handle reduce;
  gfx::pipeline_handle read;
  gfx::buffer_handle out;

  [[nodiscard]] bool init() {
    return device.init(
        {.application_name = "nx texture parts", .enable_validation = true});
  }

  [[nodiscard]] bool load() {
    const nx::string base =
        nx::string(NX_GFX_TEST_SHADER_DIR) + "/texture_parts";
#if defined(NX_RHI_METAL)
    auto code = nx::fs::file_read(nx::fs::path_view(base + ".metallib"));
#else
    auto code = nx::fs::file_read(nx::fs::path_view(base + ".spv"));
#endif
    auto refl = nx::fs::file_read_text(nx::fs::path_view(base + ".refl.json"));
    if (!code.has_value() || !refl.has_value())
      return false;
    shader = gfx::test::create_shader(device,
                                      {.name = "texture parts",
                                       .code = code->data(),
                                       .code_size = code->size()},
                                      refl->view());
    const auto pipeline = [&](const char *const entry) {
      return gfx::test::compile_pipeline(
          device, gfx::compute_pipeline_desc{
                      .name = entry,
                      .compute = {.shader = shader, .entry_point = entry}});
    };
    fill = pipeline("fill_main");
    reduce = pipeline("reduce_main");
    read = pipeline("read_main");
    out = gfx::create_buffer(device,
                             {
                                 .name = "texture parts out",
                                 .size = sizeof(Rgba) * MIPS * LAYERS,
                                 .usage = gfx::buffer_usage::Storage |
                                          gfx::buffer_usage::DeviceAddress,
                                 .memory = gfx::memory_usage::Readback,
                                 .persistently_mapped = true,
                             });
    return true;
  }

  ~Parts() {
    if (device.get() == nullptr)
      return;
    gfx::wait_idle(device);
    gfx::destroy_buffer(device, out);
    gfx::destroy_pipeline(device, fill);
    gfx::destroy_pipeline(device, reduce);
    gfx::destroy_pipeline(device, read);
    gfx::destroy_shader(device, shader);
  }

  void dispatch(gfx::command_list &cmd, const gfx::pipeline_handle pipeline,
                Push push, const u32 size) const {
    push.out = gfx::buffer_address(device, out);
    gfx::bind_pipeline(cmd, pipeline);
    gfx::push_constants(cmd, &push, sizeof(push));
    gfx::dispatch(cmd, size, size);
  }

  [[nodiscard]] gfx::texture_handle texture(const u32 layers) const {
    return gfx::create_texture(
        device,
        {
            .name = "texture parts",
            .format = gfx::format::R32_FLOAT,
            .dimension = layers > 1 ? texture_dimension::Tex2DArray
                                    : texture_dimension::Tex2D,
            .width = SIZE,
            .height = SIZE,
            .depth_or_layers = layers,
            .mip_levels = MIPS,
            .usage = gfx::texture_usage::Sampled | gfx::texture_usage::Storage |
                     gfx::texture_usage::RenderTarget,
        });
  }

  [[nodiscard]] Rgba got(const u32 at) const {
    Rgba value;
    std::memcpy(&value,
                static_cast<const Rgba *>(gfx::buffer_mapped(device, out)) + at,
                sizeof(value));
    return value;
  }
};

void part_barrier(gfx::command_list &cmd, const gfx::texture_handle texture,
                  const u32 mip, const u32 layer, const resource_state from,
                  const resource_state to) {
  const gfx::texture_barrier change{.texture = texture,
                                    .from = from,
                                    .to = to,
                                    .base_mip = mip,
                                    .mip_count = 1,
                                    .base_layer = layer,
                                    .layer_count = 1};
  gfx::barrier(cmd, &change, 1, nullptr, 0, gfx::state_tracking::Skip);
}

[[nodiscard]] u32 packed(const u32 slot) { return slot << 16; }

} // namespace

TEST_CASE("gfx texture parts: a part that is all there is takes the texture's "
          "own slot") {
  using namespace gfx::detail;
  constexpr texture_part WHOLE{};
  CHECK(sampled_part({.mip = 0, .layer = 0}, texture_dimension::Tex2D, 1, 1) ==
        WHOLE);
  CHECK(sampled_part({.mip = 0}, texture_dimension::Tex2D, 2, 1) ==
        texture_part{.mip = 0});
  // An array of one layer is still an array, and its layer is not.
  CHECK(sampled_part({.layer = 0}, texture_dimension::Tex2DArray, 1, 1) ==
        texture_part{.layer = 0});
  CHECK(storage_part({}, texture_dimension::Tex2D, 1) ==
        texture_part{.mip = 0});
  CHECK(storage_part({.mip = 2, .layer = 0}, texture_dimension::Tex2D, 1) ==
        texture_part{.mip = 2});
  CHECK(has_part({.mip = 1, .layer = 5}, texture_dimension::TexCube, 2, 6));
  CHECK_FALSE(has_part({.mip = 2}, texture_dimension::Tex2D, 2, 1));
  CHECK_FALSE(has_part({.layer = 6}, texture_dimension::TexCube, 2, 6));
  CHECK_FALSE(has_part({.layer = 0}, texture_dimension::Tex3D, 1, 1));
}

TEST_CASE("gfx texture parts: each mip of each layer is written, sampled and "
          "drawn into by itself") {
  Parts parts;
  if (!parts.init())
    SKIP_NO_DEVICE();
  if (!parts.load())
    SKIP_UNBUILT("test shaders are not built in this configuration");
  gfx::device &device = parts.device;
#if defined(NX_RHI_METAL)
  const u32 layers = 1;
#else
  const u32 layers = LAYERS;
#endif
  const gfx::texture_handle texture = parts.texture(layers);
  REQUIRE(texture.valid());

  gfx::command_list *const cmd = gfx::begin_headless_frame(device);
  REQUIRE(cmd != nullptr);
  for (u32 layer = 0; layer < layers; ++layer) {
    for (u32 mip = 0; mip < MIPS; ++mip) {
      part_barrier(*cmd, texture, mip, layer, resource_state::Undefined,
                   resource_state::ShaderReadWrite);
      Push push{.output = gfx::rw_texture_index(device, texture,
                                                {.mip = mip, .layer = layer}),
                .value = mip == 0 ? 100.0f * static_cast<float>(layer) : 1.0f};
      REQUIRE(push.output != BINDLESS_INVALID_INDEX);
      if (mip > 0)
        push.source = packed(gfx::texture_index(
            device, texture, {.mip = mip - 1, .layer = layer}));
      parts.dispatch(*cmd, mip == 0 ? parts.fill : parts.reduce, push,
                     SIZE >> mip);
      part_barrier(*cmd, texture, mip, layer, resource_state::ShaderReadWrite,
                   resource_state::ShaderReadOnly);
    }
  }

  const texture_part drawn_parts[] = {{.mip = 0, .layer = 0},
                                      {.mip = 2, .layer = layers - 1}};
  for (const texture_part part : drawn_parts) {
    part_barrier(*cmd, texture, part.mip, part.layer,
                 resource_state::ShaderReadOnly,
                 resource_state::ColorAttachment);
    gfx::render_pass_desc pass{.name = "one part", .color_count = 1};
    pass.color[0] = {.texture = texture,
                     .mip_level = part.mip,
                     .base_layer = part.layer,
                     .clear = {.color = {7.0f, 0.0f, 0.0f, 0.0f}}};
    gfx::begin_render_pass(*cmd, pass);
    gfx::end_render_pass(*cmd);
    part_barrier(*cmd, texture, part.mip, part.layer,
                 resource_state::ColorAttachment,
                 resource_state::ShaderReadOnly);
  }

  for (u32 layer = 0; layer < layers; ++layer)
    for (u32 mip = 0; mip < MIPS; ++mip)
      parts.dispatch(*cmd, parts.read,
                     {.source = packed(gfx::texture_index(
                          device, texture, {.mip = mip, .layer = layer})),
                      .at = layer * MIPS + mip},
                     1);
  REQUIRE(gfx::end_headless_frame(device));
  gfx::wait_idle(device);

  for (u32 layer = 0; layer < layers; ++layer) {
    for (u32 mip = 0; mip < MIPS; ++mip) {
      const Rgba got = parts.got(layer * MIPS + mip);
      const float size = static_cast<float>(SIZE >> mip);
      const bool drawn =
          texture_part{.mip = mip, .layer = layer} == drawn_parts[0] ||
          texture_part{.mip = mip, .layer = layer} == drawn_parts[1];
      CHECK(got.r == (drawn ? 7.0f : static_cast<float>(100u * layer + mip)));
      CHECK(got.g == size);
      CHECK(got.b == size);
    }
  }
  gfx::set_texture_state(device, texture, resource_state::ShaderReadOnly);
  gfx::destroy_texture(device, texture);
}

TEST_CASE("gfx texture parts: a part keeps its slot, one that is missing has "
          "none, and slots come back with the texture") {
  Parts parts;
  if (!parts.init())
    SKIP_NO_DEVICE();
  gfx::device &device = parts.device;

  const auto end_frames = [&] {
    for (u32 i = 0; i < 4; ++i) {
      REQUIRE(gfx::begin_headless_frame(device) != nullptr);
      REQUIRE(gfx::end_headless_frame(device));
    }
    gfx::wait_idle(device);
  };
  nx::small_vector<u32, 8> first;
  for (u32 round = 0; round < 2; ++round) {
    const gfx::texture_handle texture = parts.texture(1);
    REQUIRE(texture.valid());
    nx::small_vector<u32, 8> slots;
    for (u32 mip = 0; mip < MIPS; ++mip) {
      const u32 slot = gfx::texture_index(device, texture, {.mip = mip});
      REQUIRE(slot != BINDLESS_INVALID_INDEX);
      CHECK(slot != gfx::texture_index(device, texture));
      CHECK(slot == gfx::texture_index(device, texture, {.mip = mip}));
      CHECK(gfx::rw_texture_index(device, texture, {.mip = mip}) ==
            gfx::rw_texture_index(device, texture, mip));
      slots.push_back(slot);
    }
    CHECK(gfx::texture_index(device, texture, texture_part{}) ==
          gfx::texture_index(device, texture));
    CHECK(gfx::texture_index(device, texture, {.mip = MIPS}) ==
          BINDLESS_INVALID_INDEX);
    CHECK(gfx::rw_texture_index(device, texture, {.layer = 1}) ==
          BINDLESS_INVALID_INDEX);
    gfx::destroy_texture(device, texture);
    end_frames();
    if (round == 0) {
      first = slots;
      continue;
    }
    for (const u32 slot : slots)
      CHECK(std::find(first.begin(), first.end(), slot) != first.end());
  }
}

#pragma once

#include "nx/gfx/types.h"

#include <span>

namespace nx::gfx {

struct texture_desc {
  nx::string_view name = "texture";
  gfx::format format = gfx::format::Unknown;
  texture_dimension dimension = texture_dimension::Tex2D;
  u32 width = 1;
  u32 height = 1;
  u32 depth_or_layers = 1;
  u32 mip_levels = 1;
  u32 sample_count = 1;
  texture_usage_flags usage = texture_usage::Sampled;
  memory_usage memory = memory_usage::DeviceLocal;
  resource_state initial_state = resource_state::Undefined;
  /// First mip exposed by the sampled view. Streaming clients use this to
  /// create a texture with only its already-uploaded coarse tail visible.
  u32 sampled_base_mip = 0;
};

/// What a resource needs from a heap. Query it before packing, then place the
/// resource at an offset that satisfies the alignment.
struct memory_requirements {
  u64 size = 0;
  u64 alignment = 1;
  u32 memory_type_bits = ~0u;
};

/// Memory the caller sub-allocates itself. Resources placed at non-overlapping
/// offsets are independent; resources placed at overlapping offsets alias, and
/// must not be in use at the same time.
struct heap_desc {
  nx::string_view name = "heap";
  u64 size = 0;
  u64 alignment = 256;
  u32 memory_type_bits = ~0u;
  memory_usage memory = memory_usage::DeviceLocal;
};

struct buffer_desc {
  nx::string_view name = "buffer";
  u64 size = 0;
  buffer_usage_flags usage = buffer_usage::Storage;
  memory_usage memory = memory_usage::DeviceLocal;
  /// Keep the mapping alive for the buffer's lifetime. Upload-heap ring
  /// buffers want this; mapping per frame is pure overhead.
  bool persistently_mapped = false;
};

struct sampler_desc {
  nx::string_view name = "sampler";
  filter_mode min_filter = filter_mode::Linear;
  filter_mode mag_filter = filter_mode::Linear;
  filter_mode mip_filter = filter_mode::Linear;
  address_mode address_u = address_mode::ClampToEdge;
  address_mode address_v = address_mode::ClampToEdge;
  address_mode address_w = address_mode::ClampToEdge;
  f32 mip_lod_bias = 0.f;
  f32 max_anisotropy = 1.f;
  f32 min_lod = 0.f;
  f32 max_lod = 1000.f;
  compare_op compare = compare_op::Never;
};

/// The sampler at bindless slot DEFAULT_SAMPLER: sampler_desc's defaults,
/// bilinear and clamped to the edge.
inline constexpr sampler_desc DEFAULT_SAMPLER_DESC{.name = "default sampler"};

// Any thread. An invalid handle on failure, which is logged.
[[nodiscard]] texture_handle create_texture(device &dev,
                                            const texture_desc &desc);
void destroy_texture(device &dev, texture_handle texture) noexcept;
/// @p target takes @p replacement's image under its own handle and bindless
/// slot, and owns it. Honours retirement holds.
[[nodiscard]] bool replace_texture(device &dev, texture_handle target,
                                   texture_handle replacement);
/// Moves the first mip the sampled view shows (mip streaming).
[[nodiscard]] bool
set_texture_view_base_mip(device &dev, texture_handle texture, u32 base_mip);
[[nodiscard]] bool supports_mip_streaming(const device &dev) noexcept;
[[nodiscard]] texture_usage_flags usage(const device &dev,
                                        texture_handle texture) noexcept;
/// What the last barrier left the texture in.
[[nodiscard]] resource_state texture_state(const device &dev,
                                           texture_handle texture) noexcept;
void set_texture_state(device &dev, texture_handle texture,
                       resource_state state) noexcept;

[[nodiscard]] buffer_handle create_buffer(device &dev, const buffer_desc &desc);
void destroy_buffer(device &dev, buffer_handle buffer) noexcept;

[[nodiscard]] sampler_handle create_sampler(device &dev,
                                            const sampler_desc &desc);
void destroy_sampler(device &dev, sampler_handle sampler) noexcept;

// Placed resources: a heap the caller sub-allocates, for transient aliasing.
[[nodiscard]] memory_requirements
texture_requirements(const device &dev, const texture_desc &desc);
[[nodiscard]] heap_handle create_heap(device &dev, const heap_desc &desc);
void destroy_heap(device &dev, heap_handle heap) noexcept;
[[nodiscard]] texture_handle create_texture_in_heap(device &dev,
                                                    const texture_desc &desc,
                                                    heap_handle heap,
                                                    u64 offset);

[[nodiscard]] query_pool_handle create_timestamp_pool(device &dev, u32 count);
void destroy_query_pool(device &dev, query_pool_handle pool) noexcept;
[[nodiscard]] bool read_timestamps(const device &dev, query_pool_handle pool,
                                   std::span<u64> out);

/// One mip of one layer (a cube's face), or all of either. A 3D texture's
/// slices are not layers.
struct texture_part {
  static constexpr u32 ALL = ~0u;
  u32 mip = ALL;
  u32 layer = ALL;

  [[nodiscard]] bool operator==(const texture_part &) const = default;
};

/// How many mips and layers a texture has parts for; none for a stale handle,
/// one layer for a 3D texture.
struct texture_part_counts {
  u32 mips = 0;
  u32 layers = 0;
};
[[nodiscard]] texture_part_counts part_counts(const device &dev,
                                              texture_handle texture) noexcept;

// What shaders see: a texture's sampled slot is its handle index.
[[nodiscard]] u32 texture_index(const device &dev,
                                texture_handle texture) noexcept;
[[nodiscard]] u32 rw_texture_index(const device &dev, texture_handle texture,
                                   u32 mip = 0) noexcept;
/// A slot that shows only @p part, where it is mip 0; made when first asked
/// for and gone with the texture's image, so ask again rather than keep it.
/// One layer is a 2D texture. A storage slot is always one mip, the first
/// unless @p part names another.
[[nodiscard]] u32 texture_index(device &dev, texture_handle texture,
                                texture_part part) noexcept;
[[nodiscard]] u32 rw_texture_index(device &dev, texture_handle texture,
                                   texture_part part) noexcept;
[[nodiscard]] u32 sampler_index(const device &dev,
                                sampler_handle sampler) noexcept;
[[nodiscard]] u64 buffer_address(const device &dev,
                                 buffer_handle buffer) noexcept;

// Host access to a buffer made in upload or readback memory.
[[nodiscard]] void *buffer_mapped(const device &dev,
                                  buffer_handle buffer) noexcept;
void flush_buffer(device &dev, buffer_handle buffer, u64 offset = 0,
                  u64 size = ~0ull) noexcept;
void invalidate_buffer(device &dev, buffer_handle buffer, u64 offset = 0,
                       u64 size = ~0ull) noexcept;

} // namespace nx::gfx

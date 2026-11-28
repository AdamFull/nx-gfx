#pragma once

#include "nx/gfx/commands.h"

namespace nx::gfx::detail {

/// Whether @p barrier spans every mip and layer of a texture that has
/// @p mip_levels and @p layers. A device tracks one state per texture, so only
/// a barrier that does may advance it.
[[nodiscard]] constexpr bool covers_texture(const texture_barrier &barrier,
                                            const u32 mip_levels,
                                            const u32 layers) noexcept {
  const auto spans = [](const u32 base, const u32 count, const u32 total) {
    return base == 0 && (count == ~0u || count >= total);
  };
  return spans(barrier.base_mip, barrier.mip_count, mip_levels) &&
         spans(barrier.base_layer, barrier.layer_count, layers);
}

} // namespace nx::gfx::detail

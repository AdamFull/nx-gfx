#pragma once

#include "nx/gfx/resources.h"

namespace nx::gfx::detail {

/// Whether a texture of this shape has @p part. A 3D texture has no layers to
/// name.
[[nodiscard]] constexpr bool has_part(const texture_part part,
                                      const texture_dimension dimension,
                                      const u32 mip_levels,
                                      const u32 layers) noexcept {
  return (part.mip == texture_part::ALL || part.mip < mip_levels) &&
         (part.layer == texture_part::ALL ||
          (part.layer < layers && dimension != texture_dimension::Tex3D));
}

/// @p part with a layer that is all of a plain 2D texture left out, so it
/// takes the view the texture has.
[[nodiscard]] constexpr texture_part
without_only_layer(texture_part part, const texture_dimension dimension,
                   const u32 layers) noexcept {
  if (dimension == texture_dimension::Tex2D && layers == 1)
    part.layer = texture_part::ALL;
  return part;
}

/// What a sampled slot of @p part shows; every mip and layer is the texture's
/// own slot.
[[nodiscard]] constexpr texture_part
sampled_part(texture_part part, const texture_dimension dimension,
             const u32 mip_levels, const u32 layers) noexcept {
  if (mip_levels == 1)
    part.mip = texture_part::ALL;
  return without_only_layer(part, dimension, layers);
}

/// The same for a storage slot, which is of one mip.
[[nodiscard]] constexpr texture_part
storage_part(texture_part part, const texture_dimension dimension,
             const u32 layers) noexcept {
  if (part.mip == texture_part::ALL)
    part.mip = 0;
  return without_only_layer(part, dimension, layers);
}

} // namespace nx::gfx::detail

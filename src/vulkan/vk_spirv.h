#pragma once

#include "core/foundation/containers/small_vector.h"
#include "core/foundation/core/foundation.h"
#include "core/foundation/strings/utf8_string.h"

#include <span>

namespace nx::gfx::detail {

struct SpirvEntry {
  nx::string name;
  /// Reads what bind_constants() binds.
  bool reads_constants = false;
};

/// The entry points of the module @p words are, none where they are no module.
[[nodiscard]] nx::small_vector<SpirvEntry, 4>
spirv_entries(std::span<const u32> words);

} // namespace nx::gfx::detail

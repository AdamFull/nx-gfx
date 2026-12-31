#pragma once

#include "core/foundation/core/foundation.h"
#include "core/foundation/threading/sync.h"
#include "nx/gfx/types.h"

#include <algorithm>

namespace nx::gfx::detail {

/// The live buffers bind_constants() takes an address inside of. Any thread.
class ConstantBuffers {
public:
  struct Place {
    buffer_handle buffer;
    u64 offset = 0;
  };

  void add(const u64 address, const u64 size, const buffer_handle buffer) {
    const nx::scoped_lock<nx::rw_lock> held(m_lock);
    m_ranges.insert(m_ranges.begin() + after(address),
                    Range{address, size, buffer});
  }

  void remove(const buffer_handle buffer) noexcept {
    const nx::scoped_lock<nx::rw_lock> held(m_lock);
    const auto at =
        std::find_if(m_ranges.begin(), m_ranges.end(), [&](const Range &range) {
          return range.buffer == buffer;
        });
    if (at != m_ranges.end())
      m_ranges.erase(at);
  }

  /// No valid buffer where no range holds @p address.
  [[nodiscard]] Place find(const u64 address) const noexcept {
    const nx::shared_lock<nx::rw_lock> held(m_lock);
    const usize next = after(address);
    if (next == 0)
      return {};
    const Range &range = m_ranges[next - 1];
    if (address - range.address >= range.size)
      return {};
    return {range.buffer, address - range.address};
  }

private:
  struct Range {
    u64 address = 0;
    u64 size = 0;
    buffer_handle buffer;
  };

  /// How many ranges start at or below @p address, all of them before the rest.
  [[nodiscard]] usize after(const u64 address) const noexcept {
    const auto next = std::upper_bound(
        m_ranges.begin(), m_ranges.end(), address,
        [](const u64 a, const Range &range) { return a < range.address; });
    return nx::cast<usize>(next - m_ranges.begin());
  }

  mutable nx::rw_lock m_lock;
  nx::vector<Range> m_ranges;
};

} // namespace nx::gfx::detail

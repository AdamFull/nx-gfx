#pragma once

#include "core/foundation/strings/utf8_string.h"
#include "core/foundation/strings/utf8_string_view.h"
#include "core/foundation/threading/thread.h"
#include "nx/gfx/types.h"

#include <utility>

namespace nx::gfx::detail {

/// The most a pipeline cache file holds whatever device_desc asks for.
/// NVIDIA's driver refused caches of 2.2 and 2.4 GB where one of 1.05 GB
/// loaded; whether for their size or a fault in their data is not known.
inline constexpr u64 PIPELINE_CACHE_CEILING = (u64{1} << 31) - 1;

[[nodiscard]] constexpr u64 pipeline_cache_limit(const u64 asked) noexcept {
  return asked < PIPELINE_CACHE_CEILING ? asked : PIPELINE_CACHE_CEILING;
}

/// A cache's bytes in pages of their own rather than the heap's, which keeps
/// a freed buffer this large resident: mimalloc held all 950 MB of one read
/// after the driver had taken it in.
class pipeline_cache_bytes {
public:
  pipeline_cache_bytes() noexcept = default;
  /// Empty where the system has no pages for @p size.
  explicit pipeline_cache_bytes(usize size) noexcept;
  ~pipeline_cache_bytes();

  pipeline_cache_bytes(pipeline_cache_bytes &&other) noexcept
      : m_data(std::exchange(other.m_data, nullptr)),
        m_size(std::exchange(other.m_size, 0)) {}
  pipeline_cache_bytes &operator=(pipeline_cache_bytes &&other) noexcept {
    std::swap(m_data, other.m_data);
    std::swap(m_size, other.m_size);
    return *this;
  }
  pipeline_cache_bytes(const pipeline_cache_bytes &) = delete;
  pipeline_cache_bytes &operator=(const pipeline_cache_bytes &) = delete;

  [[nodiscard]] u8 *data() noexcept { return m_data; }
  [[nodiscard]] const u8 *data() const noexcept { return m_data; }
  [[nodiscard]] usize size() const noexcept { return m_size; }
  [[nodiscard]] bool empty() const noexcept { return m_size == 0; }

private:
  u8 *m_data = nullptr;
  usize m_size = 0;
};

/// The size of the file at @p path a device may start its cache from: 0
/// quietly where there is none, and with a warning where it is over @p limit.
/// Removes the temporaries a save that crashed left beside it.
[[nodiscard]] u64 pipeline_cache_file_size(nx::string_view path, u64 limit);

/// What a device starts its cache from: the whole file at @p path where
/// pipeline_cache_file_size allows it, else nothing; a file that cannot be
/// read is refused with a warning.
[[nodiscard]] pipeline_cache_bytes read_pipeline_cache(nx::string_view path,
                                                       u64 limit);

/// read_pipeline_cache on a thread of its own, from when it is made: a file of
/// a hundred megabytes and more is read while the device is made.
class pipeline_cache_reader {
public:
  pipeline_cache_reader(nx::string_view path, u64 limit);

  pipeline_cache_reader(const pipeline_cache_reader &) = delete;
  pipeline_cache_reader &operator=(const pipeline_cache_reader &) = delete;

  /// Waits for the read and hands its bytes over.
  [[nodiscard]] pipeline_cache_bytes take();

private:
  nx::string m_path;
  u64 m_limit = 0;
  pipeline_cache_bytes m_bytes;
  nx::thread m_thread;
};

/// Warns that the backend refused @p size bytes of cache read from @p path
/// for @p reason: the device starts empty and its next save replaces the
/// file.
void refuse_pipeline_cache(nx::string_view path, u64 size,
                           nx::string_view reason);

/// Whether a save of @p size bytes may replace @p path, for a device that
/// started from @p loaded bytes of it. One over @p limit removes the file
/// instead, with a warning, and the backend saves no more: the next run
/// starts empty and keeps only what it compiles again, which drops the
/// pipelines no shader names any more. From an empty start the warning says
/// the limit is below what one run compiles, which no later run fixes.
[[nodiscard]] bool pipeline_cache_fits(nx::string_view path, u64 size,
                                       u64 limit, u64 loaded);

} // namespace nx::gfx::detail

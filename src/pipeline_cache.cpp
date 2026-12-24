#include "src/pipeline_cache.h"

#include "core/foundation/diagnostics/log.h"
#include "core/foundation/platform/filesystem.h"
#include "core/foundation/platform/os.h"
#include "core/foundation/strings/format.h"

#include <utility>

namespace nx::gfx::detail {

namespace {

/// A save that is still writing is seconds old, not minutes.
constexpr u64 STALE_TEMPORARY_NS = 10ull * 60ull * 1000000000ull;

[[nodiscard]] nx::string over_limit(const u64 limit) {
  return nx::format("it is over the {}-byte limit", limit);
}

} // namespace

pipeline_cache_bytes::pipeline_cache_bytes(const usize size) noexcept {
  void *pages = nullptr;
  if (size == 0 || !nx::vmem::reserve(&pages, size))
    return;
  if (!nx::vmem::commit(pages, size)) {
    nx::vmem::release(pages, size);
    return;
  }
  m_data = static_cast<u8 *>(pages);
  m_size = size;
}

pipeline_cache_bytes::~pipeline_cache_bytes() {
  if (m_data != nullptr)
    nx::vmem::release(m_data, m_size);
}

u64 pipeline_cache_file_size(const nx::string_view path, const u64 limit) {
  if (path.empty())
    return 0;
  if (auto stale = nx::fs::remove_stale_staged_files(path, STALE_TEMPORARY_NS);
      stale && *stale > 0)
    nx::logd(nx::log::rhi, "pipeline cache: removed {} stale temporaries of {}",
             *stale, path);

  const nx::fs::file_stat stat = nx::fs::stat_file(path);
  if (stat.type != nx::fs::file_type::regular)
    return 0;
  if (stat.size > limit) {
    refuse_pipeline_cache(path, stat.size, over_limit(limit).view());
    return 0;
  }
  return stat.size;
}

pipeline_cache_bytes read_pipeline_cache(const nx::string_view path,
                                         const u64 limit) {
  if (pipeline_cache_file_size(path, limit) == 0)
    return {};
  auto opened = nx::fs::open_file(path);
  if (!opened) {
    refuse_pipeline_cache(path, 0, nx::fs::to_string(opened.error().kind));
    return {};
  }
  nx::fs::stream &file = **opened;
  // Another process may have replaced it since it was looked at.
  const i64 size = file.size();
  if (size <= 0 || nx::cast<u64>(size) > limit) {
    refuse_pipeline_cache(path, size > 0 ? nx::cast<u64>(size) : 0,
                          size > 0 ? over_limit(limit).view()
                                   : nx::string_view("its size is unknown"));
    return {};
  }
  pipeline_cache_bytes bytes(nx::cast<usize>(size));
  if (bytes.empty()) {
    refuse_pipeline_cache(path, nx::cast<u64>(size),
                          "there is no memory for it");
    return {};
  }
  usize read = 0;
  while (read < bytes.size()) {
    const usize got = file.read(bytes.data() + read, bytes.size() - read);
    if (got == 0)
      break;
    read += got;
  }
  if (read != bytes.size()) {
    const auto status = file.status();
    refuse_pipeline_cache(path, nx::cast<u64>(size),
                          status ? nx::string_view("it ended early")
                                 : nx::fs::to_string(status.error().kind));
    return {};
  }
  return bytes;
}

pipeline_cache_reader::pipeline_cache_reader(const nx::string_view path,
                                             const u64 limit)
    : m_path(path), m_limit(limit),
      m_thread([this] { m_bytes = read_pipeline_cache(m_path, m_limit); },
               {.name = "nx-gfx-cache"}) {}

pipeline_cache_bytes pipeline_cache_reader::take() {
  if (m_thread.joinable())
    m_thread.join();
  return std::move(m_bytes);
}

void refuse_pipeline_cache(const nx::string_view path, const u64 size,
                           const nx::string_view reason) {
  nx::logw(nx::log::rhi,
           "pipeline cache: not loading {} bytes from {}: {}; starting empty, "
           "the next save replaces it",
           size, path, reason);
}

bool pipeline_cache_fits(const nx::string_view path, const u64 size,
                         const u64 limit, const u64 loaded) {
  if (size <= limit)
    return true;
  if (loaded == 0)
    nx::logw(nx::log::rhi,
             "pipeline cache: {} bytes compiled since an empty start is over "
             "the {}-byte limit; removing {}, and no run keeps a cache until "
             "the limit is raised",
             size, limit, path);
  else
    nx::logw(nx::log::rhi,
             "pipeline cache: {} bytes is over the {}-byte limit; removing {} "
             "so the next run starts empty",
             size, limit, path);
  if (auto removed = nx::fs::remove(path);
      !removed && removed.error().kind != nx::fs::io_error::NotFound)
    nx::logw(nx::log::rhi, "pipeline cache: could not remove {}: {}", path,
             nx::fs::to_string(removed.error().kind));
  return false;
}

} // namespace nx::gfx::detail

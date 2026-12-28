#pragma once

#include "core/foundation/containers/string_map.h"
#include "core/foundation/core/foundation.h"
#include "core/foundation/threading/sync.h"
#include "src/vulkan/vk_common.h"
#include "src/vulkan/vk_mem_alloc_include.h"

#include <atomic>
#include <span>

namespace nx::gfx::detail {

/// Debug-group names by number, for the markers that keep only a number:
/// breadcrumbs and Aftermath's checkpoints. Kept for the device's life.
class VulkanPassLabels {
public:
  /// Names numbered; past these, a new name gets 0. A breadcrumb holds 12
  /// bits of it.
  static constexpr u64 MOST = 4095;

  /// @p name's number, from 1, or 0 past MOST.
  [[nodiscard]] u64 id(nx::string_view name) noexcept;
  /// The name id() numbered @p id.
  [[nodiscard]] nx::string name(u64 id) const;

private:
  mutable nx::mutex m_lock;
  nx::string_map<u64> m_ids;
  nx::vector<nx::string> m_names;
};

/// How far the GPU got, in host memory it writes as it goes, which outlives a
/// lost device: each debug group begun writes a word when the queue reaches it
/// and another once everything before its end has finished. A driver's own dump
/// of a hang may name nothing, as it keeps only the next frame's first marker.
class VulkanBreadcrumbs {
public:
  /// Debug groups remembered.
  static constexpr u32 ENTRIES = 1024;

  enum class State : u8 { NotStarted, Running, Done };
  struct Entry {
    u64 label = 0;
    State state = State::NotStarted;
  };

  /// False where it could not get its memory; marks then do nothing. Where
  /// @p serialized, a mark is a buffer fill between full barriers, which every
  /// driver has, rather than VK_AMD_buffer_marker.
  [[nodiscard]] bool init(const VolkDeviceTable &vk, VmaAllocator allocator,
                          bool serialized);
  void shutdown() noexcept;
  [[nodiscard]] bool active() const noexcept {
    return m_buffer != VK_NULL_HANDLE;
  }

  [[nodiscard]] bool serialized() const noexcept {
    return active() && m_serialized;
  }

  /// Marks a debug group named @p label beginning on @p cmd, and returns what
  /// end() takes for it. Serialized, one @p in_pass goes unmarked, as a render
  /// pass takes no fill.
  [[nodiscard]] u32 begin(VkCommandBuffer cmd, u64 label,
                          bool in_pass) noexcept;
  void end(VkCommandBuffer cmd, u32 mark, bool in_pass) noexcept;

  /// The last @p most groups marked, oldest first.
  [[nodiscard]] nx::vector<Entry> recent(usize most) const;

  /// What @p words, two for each of ENTRIES, say of the last @p most groups
  /// marked before @p next, oldest first. Those never reached past the first
  /// few are left out: they only say what was recorded.
  [[nodiscard]] static nx::vector<Entry> read(std::span<const u32> words,
                                              u32 next, usize most);

private:
  void write(VkCommandBuffer cmd, VkPipelineStageFlagBits stage, u64 word,
             u32 value) const noexcept;

  const VolkDeviceTable *m_vk = nullptr;
  VmaAllocator m_allocator = VK_NULL_HANDLE;
  VkBuffer m_buffer = VK_NULL_HANDLE;
  VmaAllocation m_allocation = VK_NULL_HANDLE;
  const u32 *m_words = nullptr;
  bool m_serialized = false;
  std::atomic<u32> m_next{1};
};

} // namespace nx::gfx::detail

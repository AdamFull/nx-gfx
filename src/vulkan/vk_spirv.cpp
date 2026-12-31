#include "src/vulkan/vk_spirv.h"

#include "nx/gfx/bindless.h"

#include <algorithm>

namespace nx::gfx::detail {
namespace {

constexpr u32 MAGIC = 0x07230203u;
constexpr usize HEADER_WORDS = 5;
constexpr u32 OP_ENTRY_POINT = 15;
constexpr u32 OP_FUNCTION = 54;
constexpr u32 OP_FUNCTION_CALL = 57;
constexpr u32 OP_LOAD = 61;
constexpr u32 OP_ACCESS_CHAIN = 65;
constexpr u32 OP_IN_BOUNDS_ACCESS_CHAIN = 66;
constexpr u32 OP_DECORATE = 71;
constexpr u32 OP_COPY_OBJECT = 83;
constexpr u32 DECORATION_DESCRIPTOR_SET = 34;
// Execution model, entry id, then the name as a NUL-padded literal.
constexpr usize ENTRY_PREFIX_WORDS = 3;

struct Function {
  u32 id = 0;
  bool reads_constants = false;
  bool seen = false;
  nx::small_vector<u32, 8> calls;
};

[[nodiscard]] bool reaches_constants(nx::vector<Function> &functions,
                                     const u32 entry) {
  for (Function &function : functions)
    function.seen = false;
  nx::small_vector<u32, 32> open{entry};
  while (!open.empty()) {
    const u32 id = open.back();
    open.pop_back();
    const auto at = std::find_if(
        functions.begin(), functions.end(),
        [&](const Function &function) { return function.id == id; });
    if (at == functions.end() || at->seen)
      continue;
    if (at->reads_constants)
      return true;
    at->seen = true;
    for (const u32 called : at->calls)
      open.push_back(called);
  }
  return false;
}

} // namespace

nx::small_vector<SpirvEntry, 4>
spirv_entries(const std::span<const u32> words) {
  nx::small_vector<SpirvEntry, 4> entries;
  if (words.size() <= HEADER_WORDS || words[0] != MAGIC)
    return entries;

  nx::small_vector<u32, 4> ids;
  nx::small_vector<u32, 2> constants;
  nx::vector<Function> functions;
  for (usize at = HEADER_WORDS; at < words.size();) {
    const usize length = words[at] >> 16u;
    if (length == 0 || length > words.size() - at)
      break;
    const std::span<const u32> op = words.subspan(at, length);
    at += length;
    const auto names_constants = [&](const u32 id) {
      return std::find(constants.begin(), constants.end(), id) !=
             constants.end();
    };
    switch (op[0] & 0xFFFFu) {
    case OP_ENTRY_POINT:
      if (length > ENTRY_PREFIX_WORDS) {
        const auto literal = op.subspan(ENTRY_PREFIX_WORDS);
        const auto *const name = reinterpret_cast<const char *>(literal.data());
        const usize room = literal.size_bytes();
        entries.push_back(
            {.name = nx::string(nx::string_view(
                 name,
                 nx::cast<usize>(std::find(name, name + room, '\0') - name)))});
        ids.push_back(op[2]);
      }
      break;
    case OP_DECORATE:
      if (length > 3 && op[2] == DECORATION_DESCRIPTOR_SET &&
          op[3] == CONSTANTS_SET)
        constants.push_back(op[1]);
      break;
    case OP_FUNCTION:
      if (length > 2)
        functions.push_back({.id = op[2]});
      break;
    case OP_LOAD:
    case OP_ACCESS_CHAIN:
    case OP_IN_BOUNDS_ACCESS_CHAIN:
    case OP_COPY_OBJECT:
      if (length > 3 && !functions.empty() && names_constants(op[3]))
        functions.back().reads_constants = true;
      break;
    case OP_FUNCTION_CALL:
      if (length > 3 && !functions.empty()) {
        functions.back().calls.push_back(op[3]);
        for (const u32 argument : op.subspan(4))
          if (names_constants(argument))
            functions.back().reads_constants = true;
      }
      break;
    default:
      break;
    }
  }

  if (!constants.empty())
    for (usize i = 0; i < entries.size(); ++i)
      entries[i].reads_constants = reaches_constants(functions, ids[i]);
  return entries;
}

} // namespace nx::gfx::detail

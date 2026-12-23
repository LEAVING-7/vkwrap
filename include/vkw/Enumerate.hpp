#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include <volk.h>

namespace vkw {

// Two-phase Vulkan vector enumeration: queries the element count, resizes
// `out`, then fills it. `fn` is a volk function pointer (global or per-object
// table member) whose signature ends with `(uint32_t *count, T *data)`;
// functions returning void are treated as returning VK_SUCCESS. On
// VK_INCOMPLETE the count query is repeated.
template <typename Fn, typename T, typename... Args>
auto EnumerateVector(std::vector<T> &out, Fn fn, Args... args) -> VkResult {
  using Result = std::invoke_result_t<Fn, Args..., std::uint32_t *, T *>;
  static_assert(std::is_same_v<Result, VkResult> || std::is_void_v<Result>,
                "EnumerateVector function must return VkResult or void");

  const auto call = [&](std::uint32_t *count, T *data) -> VkResult {
    if constexpr (std::is_void_v<Result>) {
      fn(args..., count, data);
      return VK_SUCCESS;
    } else {
      return fn(args..., count, data);
    }
  };

  out.clear();
  for (;;) {
    std::uint32_t count = 0;
    VkResult result = call(&count, static_cast<T *>(nullptr));
    if (result != VK_SUCCESS) {
      out.clear();
      return result;
    }
    out.resize(count);
    if (count == 0) {
      return VK_SUCCESS;
    }
    result = call(&count, out.data());
    if (result == VK_INCOMPLETE) {
      continue;
    }
    if (result != VK_SUCCESS) {
      out.clear();
      return result;
    }
    out.resize(count);
    return VK_SUCCESS;
  }
}

}  // namespace vkw

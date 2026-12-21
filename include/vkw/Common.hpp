#pragma once

#include <volk.h>

namespace vkw {

// Human-readable VkResult name (via the SDK's vk_enum_string_helper.h).
auto VkResultName(VkResult result) -> const char *;

}  // namespace vkw

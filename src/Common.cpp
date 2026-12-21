#include "vkw/Common.hpp"

#include <vulkan/vk_enum_string_helper.h>

namespace vkw {

auto VkResultName(VkResult result) -> const char * { return string_VkResult(result); }

}  // namespace vkw

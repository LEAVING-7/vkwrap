#ifndef VK_NO_PROTOTYPES
#error "vkw::vkwrap must propagate VK_NO_PROTOTYPES to consumers"
#endif

#include "vkw/Allocator.hpp"
#include "vkw/Common.hpp"

static_assert(__cplusplus >= 202302L, "vkw::vkwrap must propagate C++23 to consumers");

int main() {
  vkw::Buffer buffer;
  if (buffer || buffer.Handle() != VK_NULL_HANDLE) {
    return 1;
  }
  return vkw::VkResultName(VK_SUCCESS) != nullptr ? 0 : 1;
}

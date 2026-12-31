#pragma once

#include "common/Win32Window.hpp"
#include "vkw/Instance.hpp"

namespace vkw::example {

// Creates a VkSurfaceKHR for the window. Returns VK_NULL_HANDLE on failure.
auto CreateWin32Surface(const Instance &inst, const Win32Window &window) -> VkSurfaceKHR;

}  // namespace vkw::example

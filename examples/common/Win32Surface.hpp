#pragma once

#include "common/Win32Window.hpp"

#include <volk.h>

namespace vkw::example {

// Creates a VkSurfaceKHR for the window, reporting failures through
// vkw::ReportError. Returns VK_NULL_HANDLE on failure.
auto CreateWin32Surface(VkInstance instance, const Win32Window &window) -> VkSurfaceKHR;

}  // namespace vkw::example

#pragma once

#include "common/Win32Window.hpp"

#include <volk.h>

namespace vkw::example {

// Creates a VkSurfaceKHR for the window. Asserts on failure.
auto CreateWin32Surface(VkInstance instance, const Win32Window &window) -> VkSurfaceKHR;

}  // namespace vkw::example

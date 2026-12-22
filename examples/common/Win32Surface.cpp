#include "common/Win32Surface.hpp"

#include "vkw/Assert.hpp"

namespace vkw::example {

auto CreateWin32Surface(VkInstance instance, const Win32Window &window) -> VkSurfaceKHR {
  const VkWin32SurfaceCreateInfoKHR info{
      .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
      .hinstance = window.Instance(),
      .hwnd = window.Handle(),
  };
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  VKW_ASSERT(vkCreateWin32SurfaceKHR(instance, &info, nullptr, &surface) == VK_SUCCESS);
  return surface;
}

}  // namespace vkw::example

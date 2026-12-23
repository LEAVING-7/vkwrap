#include "common/Win32Surface.hpp"

#include "vkw/Common.hpp"
#include "vkw/DebugUtils.hpp"

namespace vkw::example {

auto CreateWin32Surface(const Instance &inst, const Win32Window &window) -> VkSurfaceKHR {
  const VkWin32SurfaceCreateInfoKHR info{
      .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
      .hinstance = window.Instance(),
      .hwnd = window.Handle(),
  };
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  if (const VkResult result =
          inst.InstTable().vkCreateWin32SurfaceKHR(inst.Handle(), &info, nullptr, &surface);
      result != VK_SUCCESS) {
    ReportError(inst, "vkCreateWin32SurfaceKHR failed ({})", VkResultName(result));
    return VK_NULL_HANDLE;
  }
  return surface;
}

}  // namespace vkw::example

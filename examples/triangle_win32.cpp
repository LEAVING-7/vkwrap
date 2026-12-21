#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#include "triangle_frag_spv.h"
#include "triangle_vert_spv.h"
#include "vkw/Commands.hpp"
#include "vkw/Common.hpp"
#include "vkw/Context.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/FrameSync.hpp"
#include "vkw/Pipeline.hpp"
#include "vkw/Swapchain.hpp"

#include <volk.h>
#include <windows.h>

namespace {

LRESULT CALLBACK WindowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
  switch (message) {
    case WM_CLOSE:
      DestroyWindow(hwnd);
      return 0;
    case WM_DESTROY:
      PostQuitMessage(0);
      return 0;
    default:
      return DefWindowProcW(hwnd, message, wparam, lparam);
  }
}

auto CreateWin32Surface(VkInstance instance, HINSTANCE hinstance, HWND hwnd) -> VkSurfaceKHR {
  const VkWin32SurfaceCreateInfoKHR info{
      .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
      .hinstance = hinstance,
      .hwnd = hwnd,
  };
  VkSurfaceKHR surface = VK_NULL_HANDLE;
  if (const VkResult result = vkCreateWin32SurfaceKHR(instance, &info, nullptr, &surface);
      result != VK_SUCCESS) {
    vkw::ReportError("vkCreateWin32SurfaceKHR failed ({})", vkw::VkResultName(result));
    return VK_NULL_HANDLE;
  }
  return surface;
}

}  // namespace

auto main(int argc, char **argv) -> int {
  int max_frames = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      max_frames = std::atoi(argv[++i]);
    }
  }

  HINSTANCE hinstance = GetModuleHandleW(nullptr);
  WNDCLASSEXW window_class{};
  window_class.cbSize = sizeof(WNDCLASSEXW);
  window_class.style = CS_HREDRAW | CS_VREDRAW;
  window_class.lpfnWndProc = WindowProc;
  window_class.hInstance = hinstance;
  window_class.lpszClassName = L"VkwTriangleWindow";
  if (RegisterClassExW(&window_class) == 0) {
    std::fprintf(stderr, "RegisterClassExW failed\n");
    return 1;
  }

  RECT window_rect{0, 0, 1280, 720};
  AdjustWindowRect(&window_rect, WS_OVERLAPPEDWINDOW, FALSE);
  HWND hwnd =
      CreateWindowExW(0, window_class.lpszClassName, L"vkwrap triangle", WS_OVERLAPPEDWINDOW,
                      CW_USEDEFAULT, CW_USEDEFAULT, window_rect.right - window_rect.left,
                      window_rect.bottom - window_rect.top, nullptr, nullptr, hinstance, nullptr);
  if (hwnd == nullptr) {
    std::fprintf(stderr, "CreateWindowExW failed\n");
    UnregisterClassW(window_class.lpszClassName, hinstance);
    return 1;
  }
  ShowWindow(hwnd, SW_SHOW);
  UpdateWindow(hwnd);

  constexpr std::array<const char *, 2> kInstanceExtensions = {
      VK_KHR_SURFACE_EXTENSION_NAME,
      VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
  };
  constexpr std::array<const char *, 1> kDeviceExtensions = {
      VK_KHR_SWAPCHAIN_EXTENSION_NAME,
  };

  vkw::Context context;
  if (context.Init(vkw::ContextCreateInfo{
          .app_name = "vkw_triangle",
          .instance_extensions = kInstanceExtensions,
          .device_extensions = kDeviceExtensions,
      })
      != VK_SUCCESS) {
    DestroyWindow(hwnd);
    UnregisterClassW(window_class.lpszClassName, hinstance);
    return 1;
  }

  const VkSurfaceKHR surface = CreateWin32Surface(context.Instance(), hinstance, hwnd);
  if (surface == VK_NULL_HANDLE) {
    DestroyWindow(hwnd);
    UnregisterClassW(window_class.lpszClassName, hinstance);
    return 1;
  }

  RECT client_rect{};
  GetClientRect(hwnd, &client_rect);
  const VkExtent2D initial_extent{
      .width = static_cast<std::uint32_t>(client_rect.right - client_rect.left),
      .height = static_cast<std::uint32_t>(client_rect.bottom - client_rect.top),
  };

  vkw::Swapchain swapchain;
  if (swapchain.Init(context.PhysicalDevice(), context.Device(), context.GraphicsQueue(), surface,
                     initial_extent, true)
      != VK_SUCCESS) {
    vkDestroySurfaceKHR(context.Instance(), surface, nullptr);
    DestroyWindow(hwnd);
    UnregisterClassW(window_class.lpszClassName, hinstance);
    return 1;
  }

  vkw::PipelineLayout pipeline_layout;
  if (pipeline_layout.Init(context.Device()) != VK_SUCCESS) {
    return 1;
  }
  const std::array<VkFormat, 1> color_formats = {swapchain.Format()};
  vkw::GraphicsPipeline pipeline;
  if (pipeline.Init(context.Device(), pipeline_layout.Handle(),
                    std::span<const std::uint32_t>(triangle_vert_spv),
                    std::span<const std::uint32_t>(triangle_frag_spv),
                    vkw::GraphicsPipelineDesc{.color_formats = color_formats})
      != VK_SUCCESS) {
    return 1;
  }
  vkw::SetObjectName(context.Device(), pipeline.Handle(), "triangle.pipeline");

  vkw::FrameSync frame_sync;
  if (frame_sync.Init(context.Device(), swapchain.FramesInFlight()) != VK_SUCCESS) {
    return 1;
  }

  const VkDevice device = context.Device();
  const std::uint32_t queue_family = context.GraphicsQueue().family_index;
  std::vector<vkw::CommandPool> pools;
  std::vector<VkCommandBuffer> command_buffers;

  const auto ensure_frame_resources = [&](std::uint32_t count) -> bool {
    while (pools.size() < count) {
      pools.emplace_back();
      if (pools.back().Init(device, queue_family) != VK_SUCCESS) {
        return false;
      }
      const VkCommandBuffer cmd = pools.back().Allocate();
      if (cmd == VK_NULL_HANDLE) {
        return false;
      }
      command_buffers.push_back(cmd);
    }
    return true;
  };

  bool ok = ensure_frame_resources(swapchain.FramesInFlight());
  bool running = ok;
  std::uint64_t frames_presented = 0;
  while (running) {
    MSG message{};
    while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE) != 0) {
      if (message.message == WM_QUIT) {
        running = false;
      }
      TranslateMessage(&message);
      DispatchMessageW(&message);
    }
    if (!running) {
      break;
    }

    GetClientRect(hwnd, &client_rect);
    const std::uint32_t width = static_cast<std::uint32_t>(client_rect.right - client_rect.left);
    const std::uint32_t height = static_cast<std::uint32_t>(client_rect.bottom - client_rect.top);
    if (width == 0 || height == 0) {
      Sleep(10);
      continue;
    }

    if (swapchain.NeedRebuild() || width != swapchain.Extent().width
        || height != swapchain.Extent().height) {
      vkDeviceWaitIdle(device);
      if (swapchain.Recreate({.width = width, .height = height}, true) != VK_SUCCESS) {
        ok = false;
        break;
      }
      frame_sync.Shutdown();
      if (frame_sync.Init(device, swapchain.FramesInFlight()) != VK_SUCCESS) {
        ok = false;
        break;
      }
      if (!ensure_frame_resources(swapchain.FramesInFlight())) {
        ok = false;
        break;
      }
    }

    const std::uint32_t slot = swapchain.FrameResourceIndex();
    const std::uint64_t signal_value = frame_sync.BeginFrame(slot);
    if (signal_value == 0) {
      ok = false;
      break;
    }

    const VkResult acquire_result = swapchain.AcquireNextImage();
    if (acquire_result == VK_ERROR_OUT_OF_DATE_KHR) {
      continue;
    }
    if (acquire_result != VK_SUCCESS && acquire_result != VK_SUBOPTIMAL_KHR) {
      vkw::ReportError("acquire next image failed ({})", vkw::VkResultName(acquire_result));
      ok = false;
      break;
    }

    const VkCommandBuffer cmd = command_buffers[slot];
    if (const VkResult result = vkResetCommandBuffer(cmd, 0); result != VK_SUCCESS) {
      vkw::ReportError("vkResetCommandBuffer failed ({})", vkw::VkResultName(result));
      ok = false;
      break;
    }
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (const VkResult result = vkBeginCommandBuffer(cmd, &begin_info); result != VK_SUCCESS) {
      vkw::ReportError("vkBeginCommandBuffer failed ({})", vkw::VkResultName(result));
      ok = false;
      break;
    }

    vkw::CmdTransitionSwapchainToGeneral(cmd, swapchain.Image());
    const std::array<VkRenderingAttachmentInfo, 1> attachments = {
        vkw::MakeColorAttachment(swapchain.ImageView(), vkw::ClearColor(0.08F, 0.09F, 0.12F)),
    };
    vkw::CmdBeginRendering(cmd, swapchain.Extent(), attachments);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.Handle());
    vkw::CmdSetViewportScissor(cmd, swapchain.Extent());
    vkw::CmdSetVertexInput(cmd, {}, {});
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkw::CmdEndRendering(cmd);
    vkw::CmdTransitionSwapchainToPresent(cmd, swapchain.Image());
    if (const VkResult result = vkEndCommandBuffer(cmd); result != VK_SUCCESS) {
      vkw::ReportError("vkEndCommandBuffer failed ({})", vkw::VkResultName(result));
      ok = false;
      break;
    }

    const VkSemaphoreSubmitInfo wait_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = swapchain.AcquireSemaphore(),
        .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    };
    const VkSemaphoreSubmitInfo render_done_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = swapchain.PresentSemaphore(),
        .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
    };
    const VkCommandBufferSubmitInfo cmd_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    const VkSubmitInfo2 submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = 1,
        .pWaitSemaphoreInfos = &wait_info,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmd_info,
        .signalSemaphoreInfoCount = 1,
        .pSignalSemaphoreInfos = &render_done_info,
    };
    if (frame_sync.Submit(slot, signal_value, context.GraphicsQueue(), submit_info) != VK_SUCCESS) {
      ok = false;
      break;
    }

    const VkResult present_result = swapchain.Present();
    if (present_result == VK_ERROR_OUT_OF_DATE_KHR) {
      continue;
    }
    if (present_result != VK_SUCCESS && present_result != VK_SUBOPTIMAL_KHR) {
      ok = false;
      break;
    }

    ++frames_presented;
    if (max_frames > 0 && frames_presented >= static_cast<std::uint64_t>(max_frames)) {
      running = false;
    }
  }

  if (ok) {
    std::printf("presented %llu frames\n", static_cast<unsigned long long>(frames_presented));
  }
  vkDeviceWaitIdle(device);
  swapchain.Shutdown();
  vkDestroySurfaceKHR(context.Instance(), surface, nullptr);
  DestroyWindow(hwnd);
  UnregisterClassW(window_class.lpszClassName, hinstance);
  return ok ? 0 : 1;
}

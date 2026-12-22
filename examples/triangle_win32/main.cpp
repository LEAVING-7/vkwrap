#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#include "common/Screenshot.hpp"
#include "common/Win32Surface.hpp"
#include "common/Win32Window.hpp"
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

namespace {

auto Run(vkw::Context &context, VkSurfaceKHR surface, vkw::example::Win32Window &window,
         int max_frames) -> bool {
  const vkw::example::WindowSize initial_size = window.ClientSize();
  const VkExtent2D initial_extent{
      .width = initial_size.width,
      .height = initial_size.height,
  };

  vkw::Swapchain swapchain;
  if (swapchain.Init(context.PhysicalDevice(), context.Device(), context.GraphicsQueue(), surface,
                     initial_extent, true)
      != VK_SUCCESS) {
    return false;
  }

  vkw::PipelineLayout pipeline_layout;
  if (pipeline_layout.Init(context.Device()) != VK_SUCCESS) {
    return false;
  }
  const std::array<VkFormat, 1> color_formats = {swapchain.Format()};
  vkw::GraphicsPipeline pipeline;
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(),
                                   std::span<const std::uint32_t>(triangle_vert_spv),
                                   std::span<const std::uint32_t>(triangle_frag_spv))
          .ColorFormats(color_formats)
          .Build(context, pipeline)
      != VK_SUCCESS) {
    return false;
  }
  vkw::SetObjectName(context.Device(), pipeline.Handle(), "triangle.pipeline");

  vkw::FrameSync frame_sync;
  if (frame_sync.Init(context.Device(), swapchain.FramesInFlight()) != VK_SUCCESS) {
    return false;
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
  std::uint64_t frames_presented = 0;
  while (ok && window.ProcessMessages()) {
    const vkw::example::WindowSize client_size = window.ClientSize();
    const std::uint32_t width = client_size.width;
    const std::uint32_t height = client_size.height;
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
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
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
      break;
    }
  }

  if (ok) {
    std::printf("presented %llu frames\n", static_cast<unsigned long long>(frames_presented));
  }
  vkDeviceWaitIdle(device);
  return ok;
}

}  // namespace

auto main(int argc, char **argv) -> int {
  int max_frames = 0;
  vkw::example::ScreenshotConfig screenshot;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      max_frames = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--screenshot") == 0 && i + 1 < argc) {
      screenshot.frames = argv[++i];
    } else if (std::strcmp(argv[i], "--screenshot-dir") == 0 && i + 1 < argc) {
      screenshot.directory = argv[++i];
    } else if (std::strcmp(argv[i], "--screenshot-format") == 0 && i + 1 < argc) {
      screenshot.format = argv[++i];
    }
  }

  vkw::example::Win32Window window;
  if (!window.Init("vkwrap triangle", 1280, 720)) {
    return 1;
  }

  constexpr std::array<const char *, 2> kInstanceExtensions = {
      VK_KHR_SURFACE_EXTENSION_NAME,
      VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
  };
  constexpr std::array<const char *, 1> kDeviceExtensions = {
      VK_KHR_SWAPCHAIN_EXTENSION_NAME,
  };

  vkw::ContextCreateInfo context_info{
      .app_name = "vkw_triangle",
      .instance_extensions = kInstanceExtensions,
      .device_extensions = kDeviceExtensions,
  };
  if (!screenshot.Configure(context_info)) {
    return 1;
  }
  vkw::Context context;
  if (context.Init(context_info) != VK_SUCCESS) {
    return 1;
  }

  const VkSurfaceKHR surface = vkw::example::CreateWin32Surface(context.Instance(), window);
  if (surface == VK_NULL_HANDLE) {
    return 1;
  }

  const bool ok = Run(context, surface, window, max_frames);
  vkDestroySurfaceKHR(context.Instance(), surface, nullptr);
  return ok ? 0 : 1;
}

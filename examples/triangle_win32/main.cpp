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
#include "vkw/DebugUtils.hpp"
#include "vkw/Device.hpp"
#include "vkw/FrameSync.hpp"
#include "vkw/Instance.hpp"
#include "vkw/Pipeline.hpp"
#include "vkw/Swapchain.hpp"

#include <volk.h>

namespace {

auto Run(vkw::Device &dev, VkSurfaceKHR surface, vkw::example::Win32Window &window, int max_frames)
    -> bool {
  const auto initial_size = window.ClientSize();
  const VkExtent2D initial_extent{
      .width = initial_size.width,
      .height = initial_size.height,
  };

  vkw::Swapchain swapchain;
  if (swapchain.Init(dev, dev.GraphicsQueue(), surface, initial_extent, true) != VK_SUCCESS) {
    return false;
  }

  vkw::PipelineLayout pipeline_layout;
  if (pipeline_layout.Init(dev) != VK_SUCCESS) {
    return false;
  }
  const std::array<VkFormat, 1> color_formats = {swapchain.Format()};
  vkw::GraphicsPipeline pipeline;
  if (vkw::GraphicsPipelineBuilder(pipeline_layout.Handle(),
                                   std::span<const std::uint32_t>(triangle_vert_spv),
                                   std::span<const std::uint32_t>(triangle_frag_spv))
          .ColorFormats(color_formats)
          .Build(dev, pipeline)
      != VK_SUCCESS) {
    return false;
  }
  vkw::SetObjectName(dev, pipeline.Handle(), "triangle.pipeline");

  vkw::FrameSync frame_sync;
  if (frame_sync.Init(dev, swapchain.FramesInFlight()) != VK_SUCCESS) {
    return false;
  }

  const auto queue_family = dev.GraphicsQueue().family_index;
  std::vector<vkw::CommandPool> pools;
  std::vector<VkCommandBuffer> command_buffers;

  const auto ensure_frame_resources = [&](std::uint32_t count) -> bool {
    while (pools.size() < count) {
      pools.emplace_back();
      if (pools.back().Init(dev, queue_family) != VK_SUCCESS) {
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
    const auto client_size = window.ClientSize();
    const auto width = client_size.width;
    const auto height = client_size.height;
    if (width == 0 || height == 0) {
      Sleep(10);
      continue;
    }

    if (swapchain.NeedRebuild() || width != swapchain.Extent().width
        || height != swapchain.Extent().height) {
      dev->vkDeviceWaitIdle(dev.Handle());
      if (swapchain.Recreate({.width = width, .height = height}, true) != VK_SUCCESS) {
        ok = false;
        break;
      }
      frame_sync.Shutdown();
      if (frame_sync.Init(dev, swapchain.FramesInFlight()) != VK_SUCCESS) {
        ok = false;
        break;
      }
      if (!ensure_frame_resources(swapchain.FramesInFlight())) {
        ok = false;
        break;
      }
    }

    const auto slot = swapchain.FrameResourceIndex();
    const auto signal_value = frame_sync.BeginFrame(slot);
    if (signal_value == 0) {
      ok = false;
      break;
    }

    const auto acquire_result = swapchain.AcquireNextImage();
    if (acquire_result == VK_ERROR_OUT_OF_DATE_KHR) {
      continue;
    }
    if (acquire_result != VK_SUCCESS && acquire_result != VK_SUBOPTIMAL_KHR) {
      vkw::ReportError("acquire next image failed ({})", vkw::VkResultName(acquire_result));
      ok = false;
      break;
    }

    const VkCommandBuffer cmd = command_buffers[slot];
    VKW_ASSERT(dev->vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VKW_ASSERT(dev->vkBeginCommandBuffer(cmd, &begin_info) == VK_SUCCESS);

    vkw::CmdTransitionSwapchainToGeneral(dev, cmd, swapchain.Image());
    const std::array<VkRenderingAttachmentInfo, 1> attachments = {
        vkw::MakeColorAttachment(swapchain.ImageView(), vkw::ClearColor(0.08F, 0.09F, 0.12F)),
    };
    vkw::CmdBeginRendering(dev, cmd, swapchain.Extent(), attachments);
    vkw::CmdBindPipeline(dev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.Handle());
    vkw::CmdSetViewportScissor(dev, cmd, swapchain.Extent());
    vkw::CmdDraw(dev, cmd, 3, 1, 0, 0);
    vkw::CmdEndRendering(dev, cmd);
    vkw::CmdTransitionSwapchainToPresent(dev, cmd, swapchain.Image());
    VKW_ASSERT(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS);

    const VkSemaphoreSubmitInfo wait_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = swapchain.AcquireSemaphore(),
        .stageMask = vkw::stage::kColorAttachmentOutput,
    };
    const VkSemaphoreSubmitInfo render_done_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = swapchain.PresentSemaphore(),
        .stageMask = vkw::stage::kAllCommands,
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
    if (frame_sync.Submit(slot, signal_value, dev.GraphicsQueue(), submit_info) != VK_SUCCESS) {
      ok = false;
      break;
    }

    const auto present_result = swapchain.Present();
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
  dev->vkDeviceWaitIdle(dev.Handle());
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

  vkw::InstanceCreateInfo inst_info{
      .app_name = "vkw_triangle",
      .instance_extensions = kInstanceExtensions,
  };
  if (!screenshot.Configure(inst_info)) {
    return 1;
  }
  vkw::Instance inst;
  if (inst.Init(inst_info) != VK_SUCCESS) {
    return 1;
  }
  vkw::Device dev;
  if (dev.Init(inst, vkw::DeviceCreateInfo{.device_extensions = kDeviceExtensions}) != VK_SUCCESS) {
    return 1;
  }

  const VkSurfaceKHR surface = vkw::example::CreateWin32Surface(inst, window);
  if (surface == VK_NULL_HANDLE) {
    return 1;
  }

  const bool ok = Run(dev, surface, window, max_frames);
  inst.InstTable().vkDestroySurfaceKHR(inst.Handle(), surface, nullptr);
  return ok ? 0 : 1;
}

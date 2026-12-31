#include "vkw/FrameLoop.hpp"

#include <array>

#include "Internal/DebugUtils.hpp"
#include "vkw/Common.hpp"

#include <volk.h>

namespace vkw {
using detail::ReportError;
using detail::ReportWarning;

FrameLoop::~FrameLoop() { Shutdown(); }

auto FrameLoop::Init(const Device &device, VkSurfaceKHR surface, VkExtent2D extent, bool vsync)
    -> bool {
  Shutdown();
  if (swapchain_.Init(device, device.GraphicsQueue(), surface, extent, vsync, kMaxFramesInFlight)
      != VK_SUCCESS) {
    return false;
  }
  if (frame_sync_.Init(device, kMaxFramesInFlight) != VK_SUCCESS) {
    return false;
  }
  if (!EnsureCommandResources(device, kMaxFramesInFlight)) {
    return false;
  }
  last_submitted_ = 0;
  recreated_ = false;
  return true;
}

void FrameLoop::Shutdown() {
  command_buffers_.clear();
  pools_.clear();
  frame_sync_.Shutdown();
  swapchain_.Shutdown();
  last_submitted_ = 0;
  recreated_ = false;
}

auto FrameLoop::EnsureCommandResources(const Device &device, std::uint32_t count) -> bool {
  const auto queue_family = device.GraphicsQueue().family_index;
  while (pools_.size() < count) {
    pools_.emplace_back();
    if (pools_.back().Init(device, queue_family) != VK_SUCCESS) {
      return false;
    }
    const VkCommandBuffer cmd = pools_.back().Allocate();
    if (cmd == VK_NULL_HANDLE) {
      return false;
    }
    command_buffers_.push_back(cmd);
  }
  return true;
}

auto FrameLoop::EnsureSwapchain(const Device &device, VkSurfaceKHR surface, VkExtent2D extent,
                                bool vsync, bool &recreated) -> bool {
  recreated_ = false;
  recreated = false;
  const bool needed = swapchain_.NeedRebuild() || !swapchain_
                      || extent.width != swapchain_.Extent().width
                      || extent.height != swapchain_.Extent().height || vsync != swapchain_.VSync();
  if (!needed) {
    return true;
  }
  // Swapchain::Recreate waits for the queue to go idle; FrameSync is kept so
  // timeline values continue monotonically across resize.
  if (swapchain_.Recreate(extent, vsync) != VK_SUCCESS) {
    ReportError(device, "failed to recreate swapchain");
    return false;
  }
  if (!EnsureCommandResources(device, swapchain_.FramesInFlight())) {
    return false;
  }
  recreated_ = true;
  recreated = true;
  (void)surface;
  return true;
}

auto FrameLoop::BeginFrame(const Device &device, FrameContext &out) -> FrameBeginResult {
  const std::uint32_t slot = swapchain_.FrameResourceIndex();
  if (slot >= command_buffers_.size()) {
    return FrameBeginResult::kFailure;
  }
  const std::uint64_t value = frame_sync_.BeginFrame(slot);
  if (value == 0) {
    return FrameBeginResult::kFailure;
  }
  const VkResult acquire = swapchain_.AcquireNextImage();
  if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
    swapchain_.RequestRebuild();
    return FrameBeginResult::kSkip;
  }
  if (acquire == VK_SUBOPTIMAL_KHR) {
    swapchain_.RequestRebuild();
  } else if (acquire != VK_SUCCESS) {
    ReportError(device, "acquire next image failed ({})", VkResultName(acquire));
    return FrameBeginResult::kFailure;
  }
  out.slot = slot;
  out.timeline_value = value;
  out.cmd = command_buffers_[slot];
  return FrameBeginResult::kOk;
}

auto FrameLoop::EndFrame(const Device &device, const FrameContext &frame,
                         VkSemaphore wait_semaphore, std::uint64_t wait_value)
    -> FramePresentResult {
  std::vector<VkSemaphoreSubmitInfo> waits;
  waits.reserve(2);
  waits.push_back(VkSemaphoreSubmitInfo{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = swapchain_.AcquireSemaphore(),
      .stageMask = stage::kColorAttachmentOutput,
  });
  if (wait_semaphore != VK_NULL_HANDLE && wait_value != 0) {
    waits.push_back(VkSemaphoreSubmitInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = wait_semaphore,
        .value = wait_value,
        .stageMask = stage::kAllCommands,
        .deviceIndex = 0,
    });
  }
  const VkSemaphoreSubmitInfo render_done_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = swapchain_.PresentSemaphore(),
      .stageMask = stage::kAllCommands,
  };
  const VkCommandBufferSubmitInfo cmd_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = frame.cmd,
  };
  if (const VkResult submit =
          frame_sync_.Submit(frame.slot, frame.timeline_value, device.GraphicsQueue(), waits,
                             std::span(&cmd_info, 1), std::span(&render_done_info, 1));
      submit != VK_SUCCESS) {
    ReportError(device, "submit failed ({})", VkResultName(submit));
    return FramePresentResult::kFailure;
  }
  last_submitted_ = frame.timeline_value;
  const VkResult present = swapchain_.Present();
  if (present == VK_ERROR_OUT_OF_DATE_KHR) {
    swapchain_.RequestRebuild();
    return FramePresentResult::kOutOfDate;
  }
  if (present == VK_SUBOPTIMAL_KHR) {
    swapchain_.RequestRebuild();
    return FramePresentResult::kSuboptimal;
  }
  if (present != VK_SUCCESS) {
    ReportError(device, "present failed ({})", VkResultName(present));
    return FramePresentResult::kFailure;
  }
  return FramePresentResult::kPresented;
}

auto FrameLoop::CompletedTimelineValue(const Device &device) const -> std::uint64_t {
  (void)device;
  return frame_sync_.CompletedValue();
}

}  // namespace vkw

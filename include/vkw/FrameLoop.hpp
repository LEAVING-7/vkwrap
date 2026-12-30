#pragma once

#include <cstdint>
#include <vector>

#include "vkw/Commands.hpp"
#include "vkw/Device.hpp"
#include "vkw/FrameSync.hpp"
#include "vkw/Swapchain.hpp"

namespace vkw {

struct FrameContext {
  std::uint32_t slot = 0;
  std::uint64_t timeline_value = 0;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
};

enum class FrameBeginResult { kOk, kSkip, kFailure };
enum class FramePresentResult { kPresented, kSuboptimal, kOutOfDate, kFailure };

// Owns the swapchain, timeline FrameSync and per-slot command buffers. Resize
// preserves FrameSync (timeline values keep increasing) and command pools;
// callers rebuild size-dependent targets when EnsureSwapchain reports a
// recreate.
class FrameLoop final {
 public:
  static constexpr std::uint32_t kMaxFramesInFlight = 2;

  FrameLoop() = default;
  FrameLoop(const FrameLoop &) = delete;
  auto operator=(const FrameLoop &) -> FrameLoop & = delete;
  ~FrameLoop();

  auto Init(const Device &device, VkSurfaceKHR surface, VkExtent2D extent, bool vsync) -> bool;
  void Shutdown();

  // Recreates the swapchain when out-of-date, resized or vsync changed.
  // Returns false on failure; `recreated` is set when the swapchain changed.
  auto EnsureSwapchain(const Device &device, VkSurfaceKHR surface, VkExtent2D extent, bool vsync,
                       bool &recreated) -> bool;

  // Waits the slot's previous timeline value, acquires a swapchain image and
  // returns the command buffer to record. kSkip means out-of-date (skip the
  // frame; the swapchain is marked for rebuild); kFailure is fatal.
  auto BeginFrame(const Device &device, FrameContext &out) -> FrameBeginResult;

  // Submits the recorded command buffer (waiting acquire and an optional
  // timeline semaphore such as the uploader) and signals present and the frame
  // timeline value.
  auto EndFrame(const Device &device, const FrameContext &frame,
                VkSemaphore wait_semaphore = VK_NULL_HANDLE, std::uint64_t wait_value = 0)
      -> FramePresentResult;

  [[nodiscard]]
  auto Recreated() const -> bool {
    return recreated_;
  }

  [[nodiscard]]
  auto LastSubmittedValue() const -> std::uint64_t {
    return last_submitted_;
  }

  [[nodiscard]]
  auto CompletedTimelineValue(const Device &device) const -> std::uint64_t;

  [[nodiscard]]
  auto Format() const -> VkFormat {
    return swapchain_.Format();
  }

  [[nodiscard]]
  auto Extent() const -> VkExtent2D {
    return swapchain_.Extent();
  }

  [[nodiscard]]
  auto ImageCount() const -> std::uint32_t {
    return swapchain_.ImageCount();
  }

  [[nodiscard]]
  auto FramesInFlight() const -> std::uint32_t {
    return swapchain_.FramesInFlight();
  }

  [[nodiscard]]
  auto Swapchain() -> vkw::Swapchain & {
    return swapchain_;
  }

  [[nodiscard]]
  auto Swapchain() const -> const vkw::Swapchain & {
    return swapchain_;
  }

  [[nodiscard]]
  auto FrameSync() const -> const vkw::FrameSync & {
    return frame_sync_;
  }

 private:
  auto EnsureCommandResources(const Device &device, std::uint32_t count) -> bool;

  vkw::Swapchain swapchain_;
  vkw::FrameSync frame_sync_;
  std::vector<CommandPool> pools_;
  std::vector<VkCommandBuffer> command_buffers_;
  std::uint64_t last_submitted_ = 0;
  bool recreated_ = false;
};

}  // namespace vkw

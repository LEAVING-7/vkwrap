#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "vkw/Common.hpp"
#include "vkw/Device.hpp"

#include <volk.h>

namespace vkw {

// CPU/GPU frame pacing built on a single monotonic timeline semaphore
// (mirrors the modern swapchain model): each in-flight slot remembers the
// timeline value of its last submission; BeginFrame waits for that value and
// hands out the next strictly increasing value, which Submit appends to the
// vkQueueSubmit2 signal list. Binary acquire/present semaphores stay in
// Swapchain.
class FrameSync final {
 public:
  FrameSync() = default;
  FrameSync(const FrameSync &) = delete;
  auto operator=(const FrameSync &) -> FrameSync & = delete;
  ~FrameSync();

  auto Init(const Device &dev, std::uint32_t frames_in_flight) -> VkResult;
  void Shutdown();

  // Waits until the previous submission in `slot` completed on the GPU and
  // returns the timeline value to signal for the next submission in that slot.
  // Returns 0 on failure (the error is reported through ReportError / the diagnostic sink).
  auto BeginFrame(std::uint32_t slot, std::uint64_t timeout_ns = UINT64_MAX) -> std::uint64_t;

  // Submits through QueueSubmit2, appending a timeline signal with `value`
  // (returned by BeginFrame) alongside `signals`.
  auto Submit(std::uint32_t slot, std::uint64_t value, const QueueInfo &queue,
              std::span<const VkSemaphoreSubmitInfo> waits,
              std::span<const VkCommandBufferSubmitInfo> commands,
              std::span<const VkSemaphoreSubmitInfo> signals = {}, VkFence fence = VK_NULL_HANDLE)
      -> VkResult;

  // Waits on the CPU until the timeline semaphore reaches `value`.
  auto Wait(std::uint64_t value, std::uint64_t timeout_ns = UINT64_MAX) -> VkResult;

  // Returns the current timeline semaphore counter value (0 on failure or
  // when uninitialized).
  [[nodiscard]]
  auto CompletedValue() const -> std::uint64_t;

  [[nodiscard]]
  auto Timeline() const -> VkSemaphore {
    return timeline_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return timeline_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto FramesInFlight() const -> std::uint32_t {
    return static_cast<std::uint32_t>(slot_values_.size());
  }

  // Last value submitted for `slot` (0 when the slot has not been used yet).
  [[nodiscard]]
  auto SlotValue(std::uint32_t slot) const -> std::uint64_t {
    return slot < slot_values_.size() ? slot_values_[slot] : 0;
  }

 private:
  const Device *dev_ = nullptr;
  VkSemaphore timeline_ = VK_NULL_HANDLE;
  std::vector<std::uint64_t> slot_values_;
  std::uint64_t next_value_ = 1;
};

}  // namespace vkw

#include "vkw/FrameSync.hpp"

#include <format>
#include <span>
#include <utility>
#include <vector>

#include "vkw/Assert.hpp"
#include "vkw/Commands.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Enum.hpp"

namespace vkw {

FrameSync::~FrameSync() { Shutdown(); }

auto FrameSync::Init(const Device &dev, std::uint32_t frames_in_flight) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(frames_in_flight > 0);
  Shutdown();
  timeline_ = CreateVkTimelineSemaphore(dev);
  dev_ = &dev;
  slot_values_.assign(frames_in_flight, 0);
  next_value_ = 1;
  return VK_SUCCESS;
}

void FrameSync::Shutdown() {
  if (dev_ != nullptr && timeline_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkDestroySemaphore(dev_->Handle(), timeline_, nullptr);
  }
  dev_ = nullptr;
  timeline_ = VK_NULL_HANDLE;
  slot_values_.clear();
  next_value_ = 1;
}

auto FrameSync::Wait(std::uint64_t value, std::uint64_t timeout_ns) -> VkResult {
  VKW_ASSERT(timeline_ != VK_NULL_HANDLE);
  const VkSemaphoreWaitInfo wait_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .flags = 0,
      .semaphoreCount = 1,
      .pSemaphores = &timeline_,
      .pValues = &value,
  };
  VKW_ASSERT(dev_ != nullptr);
  const VkResult result = dev_->DevTable().vkWaitSemaphores(dev_->Handle(), &wait_info, timeout_ns);
  if (result != VK_SUCCESS && result != VK_TIMEOUT) {
    ReportError(*dev_, "vkWaitSemaphores failed ({})", VkResultName(result));
  }
  return result;
}

auto FrameSync::CompletedValue() const -> std::uint64_t {
  if (dev_ == nullptr || timeline_ == VK_NULL_HANDLE) {
    return 0;
  }
  std::uint64_t value = 0;
  if (dev_->DevTable().vkGetSemaphoreCounterValue(dev_->Handle(), timeline_, &value)
      != VK_SUCCESS) {
    return 0;
  }
  return value;
}

auto FrameSync::BeginFrame(std::uint32_t slot, std::uint64_t timeout_ns) -> std::uint64_t {
  VKW_ASSERT(slot < slot_values_.size());
  if (const std::uint64_t previous = slot_values_[slot]; previous != 0) {
    if (const VkResult result = Wait(previous, timeout_ns); result != VK_SUCCESS) {
      return 0;
    }
  }
  return next_value_++;
}

auto FrameSync::Submit(std::uint32_t slot, std::uint64_t value, const QueueInfo &queue,
                       std::span<const VkSemaphoreSubmitInfo> waits,
                       std::span<const VkCommandBufferSubmitInfo> commands,
                       std::span<const VkSemaphoreSubmitInfo> signals, VkFence fence) -> VkResult {
  VKW_ASSERT(slot < slot_values_.size());
  VKW_ASSERT(queue.queue != VK_NULL_HANDLE);
  VKW_ASSERT(dev_ != nullptr);
  std::vector<VkSemaphoreSubmitInfo> all_signals;
  all_signals.reserve(signals.size() + 1);
  all_signals.insert(all_signals.end(), signals.begin(), signals.end());
  all_signals.push_back(VkSemaphoreSubmitInfo{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = timeline_,
      .value = value,
      .stageMask = stage::kAllCommands,
      .deviceIndex = 0,
  });
  const VkResult result = QueueSubmit2(*dev_, queue, waits, commands, all_signals, fence);
  if (result != VK_SUCCESS) {
    return result;
  }
  slot_values_[slot] = value;
  return VK_SUCCESS;
}

}  // namespace vkw

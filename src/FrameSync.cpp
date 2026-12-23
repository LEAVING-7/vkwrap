#include "vkw/FrameSync.hpp"

#include <format>
#include <utility>
#include <vector>

#include "vkw/Assert.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Enum.hpp"

namespace vkw {

FrameSync::~FrameSync() { Shutdown(); }

auto FrameSync::Init(const Device &dev, std::uint32_t frames_in_flight) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(frames_in_flight > 0);
  Shutdown();
  const VkSemaphoreTypeCreateInfo type_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = 0,
  };
  const VkSemaphoreCreateInfo create_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &type_info,
  };
  VKW_ASSERT(dev->vkCreateSemaphore(dev.Handle(), &create_info, nullptr, &timeline_) == VK_SUCCESS);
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
                       const VkSubmitInfo2 &submit_info, VkFence fence) -> VkResult {
  VKW_ASSERT(slot < slot_values_.size());
  VKW_ASSERT(queue.queue != VK_NULL_HANDLE);
  std::vector<VkSemaphoreSubmitInfo> signals;
  signals.reserve(submit_info.signalSemaphoreInfoCount + 1);
  for (std::uint32_t i = 0; i < submit_info.signalSemaphoreInfoCount; ++i) {
    signals.push_back(submit_info.pSignalSemaphoreInfos[i]);
  }
  signals.push_back(VkSemaphoreSubmitInfo{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = timeline_,
      .value = value,
      .stageMask = stage::kAllCommands,
      .deviceIndex = 0,
  });
  VkSubmitInfo2 info = submit_info;
  info.signalSemaphoreInfoCount = static_cast<std::uint32_t>(signals.size());
  info.pSignalSemaphoreInfos = signals.data();
  VKW_ASSERT(dev_ != nullptr);
  const VkResult result = dev_->DevTable().vkQueueSubmit2(queue.queue, 1, &info, fence);
  if (result != VK_SUCCESS) {
    ReportError(*dev_, "vkQueueSubmit2 failed ({})", VkResultName(result));
    return result;
  }
  slot_values_[slot] = value;
  return VK_SUCCESS;
}

}  // namespace vkw

#include "vkw/Commands.hpp"

#include <span>
#include <utility>

#include "Internal/DebugUtils.hpp"
#include "vkw/Assert.hpp"

namespace vkw {
using detail::ReportError;
using detail::ReportWarning;

CommandPool::~CommandPool() { Shutdown(); }

auto CommandPool::Init(const Device &dev, std::uint32_t queue_family_index,
                       VkCommandPoolCreateFlags flags) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  Shutdown();
  const VkCommandPoolCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = flags,
      .queueFamilyIndex = queue_family_index,
  };
  VKW_ASSERT(dev->vkCreateCommandPool(dev.Handle(), &info, nullptr, &pool_) == VK_SUCCESS);
  dev_ = &dev;
  return VK_SUCCESS;
}

void CommandPool::Shutdown() {
  if (dev_ != nullptr && pool_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkDestroyCommandPool(dev_->Handle(), pool_, nullptr);
  }
  dev_ = nullptr;
  pool_ = VK_NULL_HANDLE;
}

auto CommandPool::AllocateMany(VkCommandBufferLevel level, std::uint32_t count)
    -> std::vector<VkCommandBuffer> {
  VKW_ASSERT(dev_ != nullptr);
  VKW_ASSERT(pool_ != VK_NULL_HANDLE);
  VKW_ASSERT(count > 0);
  std::vector<VkCommandBuffer> buffers(count, VK_NULL_HANDLE);
  const VkCommandBufferAllocateInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool_,
      .level = level,
      .commandBufferCount = count,
  };
  VKW_ASSERT(dev_->DevTable().vkAllocateCommandBuffers(dev_->Handle(), &info, buffers.data())
             == VK_SUCCESS);
  return buffers;
}

auto CommandPool::Allocate(VkCommandBufferLevel level) -> VkCommandBuffer {
  const auto buffers = AllocateMany(level, 1);
  return buffers.empty() ? VK_NULL_HANDLE : buffers[0];
}

auto CommandPool::Reset(VkCommandPoolResetFlags flags) -> VkResult {
  VKW_ASSERT(dev_ != nullptr);
  VKW_ASSERT(pool_ != VK_NULL_HANDLE);
  VKW_ASSERT(dev_->DevTable().vkResetCommandPool(dev_->Handle(), pool_, flags) == VK_SUCCESS);
  return VK_SUCCESS;
}

auto ImmediateSubmit(const Device &dev, const QueueInfo &queue, CommandPool &pool,
                     VkCommandBuffer cmd, VkFence fence,
                     const std::function<void(VkCommandBuffer)> &record) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(pool.Handle() != VK_NULL_HANDLE);
  VKW_ASSERT(cmd != VK_NULL_HANDLE);
  VKW_ASSERT(fence != VK_NULL_HANDLE);
  if (queue.queue == VK_NULL_HANDLE) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  if (const VkResult result = dev->vkResetFences(dev.Handle(), 1, &fence); result != VK_SUCCESS) {
    ReportError(dev, "ImmediateSubmit vkResetFences failed ({})", VkResultName(result));
    return result;
  }

  const VkCommandBufferBeginInfo begin_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  VKW_ASSERT(dev->vkBeginCommandBuffer(cmd, &begin_info) == VK_SUCCESS);
  record(cmd);
  VKW_ASSERT(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS);

  const VkCommandBufferSubmitInfo cmd_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd,
  };
  VkResult result = QueueSubmit2(dev, queue, {}, std::span(&cmd_info, 1), {}, fence);
  if (result == VK_SUCCESS) {
    result = dev->vkWaitForFences(dev.Handle(), 1, &fence, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) {
      ReportError(dev, "ImmediateSubmit vkWaitForFences failed ({})", VkResultName(result));
    }
  } else {
    ReportError(dev, "ImmediateSubmit vkQueueSubmit2 failed ({})", VkResultName(result));
  }
  if (result != VK_SUCCESS) {
    static_cast<void>(dev->vkResetCommandBuffer(cmd, 0));
    return result;
  }
  VKW_ASSERT(dev->vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
  return VK_SUCCESS;
}

}  // namespace vkw

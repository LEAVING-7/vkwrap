#include "vkw/Commands.hpp"

#include <utility>

#include "vkw/Assert.hpp"
#include "vkw/DebugUtils.hpp"

namespace vkw {

CommandPool::~CommandPool() { Shutdown(); }

auto CommandPool::Init(VkDevice device, std::uint32_t queue_family_index,
                       VkCommandPoolCreateFlags flags) -> VkResult {
  VKW_ASSERT(device != VK_NULL_HANDLE);
  Shutdown();
  const VkCommandPoolCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = flags,
      .queueFamilyIndex = queue_family_index,
  };
  VKW_ASSERT(vkCreateCommandPool(device, &info, nullptr, &pool_) == VK_SUCCESS);
  device_ = device;
  return VK_SUCCESS;
}

void CommandPool::Shutdown() {
  if (device_ != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE) {
    vkDestroyCommandPool(device_, pool_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
}

auto CommandPool::AllocateMany(VkCommandBufferLevel level, std::uint32_t count)
    -> std::vector<VkCommandBuffer> {
  VKW_ASSERT(pool_ != VK_NULL_HANDLE);
  VKW_ASSERT(count > 0);
  std::vector<VkCommandBuffer> buffers(count, VK_NULL_HANDLE);
  const VkCommandBufferAllocateInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool_,
      .level = level,
      .commandBufferCount = count,
  };
  VKW_ASSERT(vkAllocateCommandBuffers(device_, &info, buffers.data()) == VK_SUCCESS);
  return buffers;
}

auto CommandPool::Allocate(VkCommandBufferLevel level) -> VkCommandBuffer {
  const auto buffers = AllocateMany(level, 1);
  return buffers.empty() ? VK_NULL_HANDLE : buffers[0];
}

auto CommandPool::Reset(VkCommandPoolResetFlags flags) -> VkResult {
  VKW_ASSERT(pool_ != VK_NULL_HANDLE);
  VKW_ASSERT(vkResetCommandPool(device_, pool_, flags) == VK_SUCCESS);
  return VK_SUCCESS;
}

auto ImmediateSubmit(VkDevice device, const QueueInfo &queue, CommandPool &pool,
                     VkCommandBuffer cmd, VkFence fence,
                     const std::function<void(VkCommandBuffer)> &record) -> VkResult {
  VKW_ASSERT(device != VK_NULL_HANDLE);
  VKW_ASSERT(pool.Handle() != VK_NULL_HANDLE);
  VKW_ASSERT(cmd != VK_NULL_HANDLE);
  VKW_ASSERT(fence != VK_NULL_HANDLE);
  if (queue.queue == VK_NULL_HANDLE) {
    ReportError("ImmediateSubmit: no queue supplied");
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  if (const VkResult result = vkResetFences(device, 1, &fence); result != VK_SUCCESS) {
    ReportError("ImmediateSubmit vkResetFences failed ({})", VkResultName(result));
    return result;
  }

  const VkCommandBufferBeginInfo begin_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  VKW_ASSERT(vkBeginCommandBuffer(cmd, &begin_info) == VK_SUCCESS);
  record(cmd);
  VKW_ASSERT(vkEndCommandBuffer(cmd) == VK_SUCCESS);

  const VkCommandBufferSubmitInfo cmd_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd,
  };
  const VkSubmitInfo2 submit_info{
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cmd_info,
  };
  VkResult result = vkQueueSubmit2(queue.queue, 1, &submit_info, fence);
  if (result == VK_SUCCESS) {
    result = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
  }
  if (result != VK_SUCCESS) {
    ReportError("ImmediateSubmit failed ({})", VkResultName(result));
    static_cast<void>(vkResetCommandBuffer(cmd, 0));
    return result;
  }
  VKW_ASSERT(vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
  return VK_SUCCESS;
}

}  // namespace vkw

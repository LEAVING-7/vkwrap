#include "vkw/Commands.hpp"

#include <utility>

#include "vkw/DebugUtils.hpp"

namespace vkw {

CommandPool::~CommandPool() { Shutdown(); }

auto CommandPool::Init(VkDevice device, std::uint32_t queue_family_index,
                       VkCommandPoolCreateFlags flags) -> VkResult {
  if (device == VK_NULL_HANDLE) {
    ReportError("CommandPool::Init: null device");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  Shutdown();
  const VkCommandPoolCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = flags,
      .queueFamilyIndex = queue_family_index,
  };
  const VkResult result = vkCreateCommandPool(device, &info, nullptr, &pool_);
  if (result != VK_SUCCESS) {
    pool_ = VK_NULL_HANDLE;
    ReportError("vkCreateCommandPool failed ({})", VkResultName(result));
    return result;
  }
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
  if (pool_ == VK_NULL_HANDLE) {
    ReportError("CommandPool not initialized");
    return {};
  }
  if (count == 0) {
    ReportError("CommandPool::AllocateMany: count is zero");
    return {};
  }
  std::vector<VkCommandBuffer> buffers(count, VK_NULL_HANDLE);
  const VkCommandBufferAllocateInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool_,
      .level = level,
      .commandBufferCount = count,
  };
  if (const VkResult result = vkAllocateCommandBuffers(device_, &info, buffers.data());
      result != VK_SUCCESS) {
    ReportError("vkAllocateCommandBuffers failed ({})", VkResultName(result));
    return {};
  }
  return buffers;
}

auto CommandPool::Allocate(VkCommandBufferLevel level) -> VkCommandBuffer {
  const std::vector<VkCommandBuffer> buffers = AllocateMany(level, 1);
  return buffers.empty() ? VK_NULL_HANDLE : buffers[0];
}

auto CommandPool::Reset(VkCommandPoolResetFlags flags) -> VkResult {
  if (pool_ == VK_NULL_HANDLE) {
    ReportError("CommandPool not initialized");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkResult result = vkResetCommandPool(device_, pool_, flags);
  if (result != VK_SUCCESS) {
    ReportError("vkResetCommandPool failed ({})", VkResultName(result));
  }
  return result;
}

auto ImmediateSubmit(const Context &context, const std::function<void(VkCommandBuffer)> &record,
                     const QueueInfo *queue) -> VkResult {
  const QueueInfo selected_queue = queue != nullptr ? *queue : context.GraphicsQueue();
  if (selected_queue.queue == VK_NULL_HANDLE) {
    ReportError("ImmediateSubmit: no queue available");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  const VkDevice device = context.Device();

  CommandPool pool;
  if (const VkResult result =
          pool.Init(device, selected_queue.family_index, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
      result != VK_SUCCESS) {
    return result;
  }
  const VkCommandBuffer cmd = pool.Allocate(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
  if (cmd == VK_NULL_HANDLE) {
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }

  const VkCommandBufferBeginInfo begin_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  if (const VkResult result = vkBeginCommandBuffer(cmd, &begin_info); result != VK_SUCCESS) {
    ReportError("vkBeginCommandBuffer failed ({})", VkResultName(result));
    return result;
  }
  record(cmd);
  if (const VkResult result = vkEndCommandBuffer(cmd); result != VK_SUCCESS) {
    ReportError("vkEndCommandBuffer failed ({})", VkResultName(result));
    return result;
  }

  const VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence = VK_NULL_HANDLE;
  if (const VkResult result = vkCreateFence(device, &fence_info, nullptr, &fence);
      result != VK_SUCCESS) {
    ReportError("vkCreateFence failed ({})", VkResultName(result));
    return result;
  }

  const VkCommandBufferSubmitInfo cmd_info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd,
  };
  const VkSubmitInfo2 submit_info{
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cmd_info,
  };
  VkResult result = vkQueueSubmit2(selected_queue.queue, 1, &submit_info, fence);
  if (result == VK_SUCCESS) {
    result = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
  }
  if (result != VK_SUCCESS) {
    ReportError("ImmediateSubmit failed ({})", VkResultName(result));
  }
  vkDestroyFence(device, fence, nullptr);
  return result;
}

}  // namespace vkw

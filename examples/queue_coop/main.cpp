#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

#include "queue_coop_comp_spv.h"
#include "vkw/Allocator.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Common.hpp"
#include "vkw/Context.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Pipeline.hpp"

#include <volk.h>

namespace {

constexpr std::uint32_t kCount = 1024;

struct ComputePush {
  std::uint64_t in_address = 0;
  std::uint64_t out_address = 0;
  std::uint32_t count = 0;
};

static_assert(sizeof(ComputePush) == 24);
static_assert(offsetof(ComputePush, in_address) == 0);
static_assert(offsetof(ComputePush, out_address) == 8);
static_assert(offsetof(ComputePush, count) == 16);

struct SemaphoreHolder {
  VkDevice device = VK_NULL_HANDLE;
  VkSemaphore handle = VK_NULL_HANDLE;

  ~SemaphoreHolder() {
    if (handle != VK_NULL_HANDLE) {
      vkDestroySemaphore(device, handle, nullptr);
    }
  }
};

struct FenceHolder {
  VkDevice device = VK_NULL_HANDLE;
  VkFence handle = VK_NULL_HANDLE;

  ~FenceHolder() {
    if (handle != VK_NULL_HANDLE) {
      vkDestroyFence(device, handle, nullptr);
    }
  }
};

}  // namespace

auto main() -> int {
  vkw::Context context;
  if (context.InitInstance(vkw::ContextCreateInfo{.app_name = "vkw_queue_coop"}) != VK_SUCCESS) {
    return 1;
  }
  std::printf("device: %s\n", context.Properties().deviceName);

  const std::span<const vkw::QueueFamilyInfo> families = context.QueueFamilies();
  for (const vkw::QueueFamilyInfo &family : families) {
    std::printf("queue family %u: flags=0x%x queues=%u\n",
                static_cast<unsigned>(family.family_index), static_cast<unsigned>(family.flags),
                static_cast<unsigned>(family.queue_count));
  }

  constexpr VkQueueFlags kGraphics = static_cast<VkQueueFlags>(VK_QUEUE_GRAPHICS_BIT);
  constexpr VkQueueFlags kCompute = static_cast<VkQueueFlags>(VK_QUEUE_COMPUTE_BIT);
  constexpr VkQueueFlags kTransfer = static_cast<VkQueueFlags>(VK_QUEUE_TRANSFER_BIT);

  // Pick a compute family, preferring one without graphics.
  std::size_t compute_pos = families.size();
  for (std::size_t i = 0; i < families.size(); ++i) {
    const vkw::QueueFamilyInfo &family = families[i];
    if ((family.flags & kCompute) != kCompute) {
      continue;
    }
    if (compute_pos == families.size()
        || (((families[compute_pos].flags & kGraphics) != 0)
            && ((family.flags & kGraphics) == 0))) {
      compute_pos = i;
    }
  }
  if (compute_pos == families.size()) {
    vkw::ReportError("no compute queue family found");
    return 1;
  }

  // Pick a transfer family, preferring a dedicated transfer-only family.
  std::size_t transfer_pos = families.size();
  for (std::size_t i = 0; i < families.size(); ++i) {
    const vkw::QueueFamilyInfo &family = families[i];
    if ((family.flags & kTransfer) != kTransfer) {
      continue;
    }
    if (transfer_pos == families.size()
        || (((families[transfer_pos].flags & ~kTransfer) != 0)
            && ((family.flags & ~kTransfer) == 0))) {
      transfer_pos = i;
    }
  }
  const std::uint32_t compute_family = families[compute_pos].family_index;
  const std::uint32_t transfer_family =
      transfer_pos < families.size() ? families[transfer_pos].family_index : compute_family;

  std::vector<vkw::QueueSelection> selections;
  selections.push_back(vkw::QueueSelection{.family_index = compute_family, .queue_count = 1});
  bool separate_transfer_family = false;
  bool separate_transfer_queue = false;
  if (transfer_family != compute_family) {
    selections.push_back(vkw::QueueSelection{.family_index = transfer_family, .queue_count = 1});
    separate_transfer_family = true;
    separate_transfer_queue = true;
  } else if (families[compute_pos].queue_count >= 2) {
    selections.push_back(vkw::QueueSelection{.family_index = compute_family, .queue_count = 1});
    separate_transfer_queue = true;
  }
  if (context.InitDevice(selections) != VK_SUCCESS) {
    return 1;
  }

  const vkw::QueueInfo compute_queue = context.Queue(0);
  const vkw::QueueInfo transfer_queue = separate_transfer_queue ? context.Queue(1) : compute_queue;
  const char *transfer_mode = "shared queue (fallback)";
  if (separate_transfer_family) {
    transfer_mode = "separate transfer family";
  } else if (separate_transfer_queue) {
    transfer_mode = "second queue in same family";
  }
  std::printf("compute queue: family %u queue %u\n",
              static_cast<unsigned>(compute_queue.family_index),
              static_cast<unsigned>(compute_queue.queue_index));
  std::printf("transfer queue: family %u queue %u (%s)\n",
              static_cast<unsigned>(transfer_queue.family_index),
              static_cast<unsigned>(transfer_queue.queue_index), transfer_mode);

  vkw::Allocator allocator;
  if (allocator.Init(context) != VK_SUCCESS) {
    return 1;
  }

  constexpr VkDeviceSize kBufferSize = kCount * sizeof(float);
  vkw::Buffer staging_in = allocator.CreateBuffer(vkw::BufferDesc{
      .size = kBufferSize,
      .usage = VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = static_cast<VmaAllocationCreateFlags>(
                   VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT)
               | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
  });
  if (staging_in.Handle() == VK_NULL_HANDLE) {
    return 1;
  }

  const std::array<std::uint32_t, 2> shared_families = {compute_queue.family_index,
                                                        transfer_queue.family_index};
  const bool cross_family = compute_queue.family_index != transfer_queue.family_index;
  const VkSharingMode device_sharing =
      cross_family ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
  const std::span<const std::uint32_t> device_families =
      cross_family ? std::span<const std::uint32_t>(shared_families)
                   : std::span<const std::uint32_t>{};

  vkw::Buffer input_buffer = allocator.CreateBuffer(vkw::BufferDesc{
      .size = kBufferSize,
      .usage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT
               | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
      .sharing_mode = device_sharing,
      .queue_families = device_families,
  });
  vkw::Buffer output_buffer = allocator.CreateBuffer(vkw::BufferDesc{
      .size = kBufferSize,
      .usage = VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT
               | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
      .sharing_mode = device_sharing,
      .queue_families = device_families,
  });
  vkw::Buffer readback = allocator.CreateBuffer(vkw::BufferDesc{
      .size = kBufferSize,
      .usage = VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT)
               | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
  });
  if (input_buffer.Handle() == VK_NULL_HANDLE || output_buffer.Handle() == VK_NULL_HANDLE
      || readback.Handle() == VK_NULL_HANDLE) {
    return 1;
  }
  if (input_buffer.Address() == 0 || output_buffer.Address() == 0) {
    vkw::ReportError("buffer device address unavailable");
    return 1;
  }

  std::vector<float> input_values(kCount);
  for (std::uint32_t i = 0; i < kCount; ++i) {
    input_values[i] = static_cast<float>(i) * 0.5F;
  }
  if (!staging_in.Write(input_values.data(), kBufferSize)) {
    vkw::ReportError("staging write failed");
    return 1;
  }

  vkw::PipelineLayout layout;
  if (layout.Init(context.Device(), {}, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(ComputePush))
      != VK_SUCCESS) {
    return 1;
  }
  vkw::ComputePipeline pipeline;
  if (pipeline.Init(context.Device(), layout.Handle(),
                    std::span<const std::uint32_t>(queue_coop_comp_spv))
      != VK_SUCCESS) {
    return 1;
  }

  vkw::CommandPool transfer_pool;
  vkw::CommandPool compute_pool;
  if (transfer_pool.Init(context.Device(), transfer_queue.family_index) != VK_SUCCESS
      || compute_pool.Init(context.Device(), compute_queue.family_index) != VK_SUCCESS) {
    return 1;
  }
  const VkCommandBuffer cmd_transfer_in = transfer_pool.Allocate();
  const VkCommandBuffer cmd_transfer_out = transfer_pool.Allocate();
  const VkCommandBuffer cmd_compute = compute_pool.Allocate();
  if (cmd_transfer_in == VK_NULL_HANDLE || cmd_transfer_out == VK_NULL_HANDLE
      || cmd_compute == VK_NULL_HANDLE) {
    return 1;
  }

  const auto record_copy = [](VkCommandBuffer cmd, VkBuffer src, VkBuffer dst,
                              VkDeviceSize size) -> bool {
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(cmd, &begin_info) != VK_SUCCESS) {
      return false;
    }
    const VkBufferCopy region{.size = size};
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    return vkEndCommandBuffer(cmd) == VK_SUCCESS;
  };
  if (!record_copy(cmd_transfer_in, staging_in.Handle(), input_buffer.Handle(), kBufferSize)
      || !record_copy(cmd_transfer_out, output_buffer.Handle(), readback.Handle(), kBufferSize)) {
    vkw::ReportError("failed to record transfer command buffers");
    return 1;
  }
  {
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(cmd_compute, &begin_info) != VK_SUCCESS) {
      vkw::ReportError("vkBeginCommandBuffer failed");
      return 1;
    }
    vkCmdBindPipeline(cmd_compute, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.Handle());
    const ComputePush push{
        .in_address = input_buffer.Address(),
        .out_address = output_buffer.Address(),
        .count = kCount,
    };
    vkw::CmdPushConstants(cmd_compute, layout.Handle(), VK_SHADER_STAGE_COMPUTE_BIT, push);
    vkCmdDispatch(cmd_compute, (kCount + 63) / 64, 1, 1);
    if (vkEndCommandBuffer(cmd_compute) != VK_SUCCESS) {
      vkw::ReportError("vkEndCommandBuffer failed");
      return 1;
    }
  }

  SemaphoreHolder input_ready{.device = context.Device()};
  SemaphoreHolder output_ready{.device = context.Device()};
  FenceHolder done_fence{.device = context.Device()};
  const VkSemaphoreCreateInfo semaphore_info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  if (vkCreateSemaphore(context.Device(), &semaphore_info, nullptr, &input_ready.handle)
          != VK_SUCCESS
      || vkCreateSemaphore(context.Device(), &semaphore_info, nullptr, &output_ready.handle)
             != VK_SUCCESS) {
    vkw::ReportError("failed to create semaphores");
    return 1;
  }
  const VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  if (vkCreateFence(context.Device(), &fence_info, nullptr, &done_fence.handle) != VK_SUCCESS) {
    vkw::ReportError("failed to create fence");
    return 1;
  }

  // 1. Transfer queue: staging -> input_buffer, signal input_ready.
  const VkSemaphoreSubmitInfo transfer_in_signal{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = input_ready.handle,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
  };
  const VkCommandBufferSubmitInfo transfer_in_cmd{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd_transfer_in,
  };
  const VkSubmitInfo2 transfer_in_submit{
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &transfer_in_cmd,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &transfer_in_signal,
  };
  if (vkQueueSubmit2(transfer_queue.queue, 1, &transfer_in_submit, VK_NULL_HANDLE) != VK_SUCCESS) {
    vkw::ReportError("transfer input submit failed");
    return 1;
  }

  // 2. Compute queue: wait input_ready, dispatch compute, signal output_ready.
  const VkSemaphoreSubmitInfo compute_wait{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = input_ready.handle,
      .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
  };
  const VkSemaphoreSubmitInfo compute_signal{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = output_ready.handle,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
  };
  const VkCommandBufferSubmitInfo compute_cmd{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd_compute,
  };
  const VkSubmitInfo2 compute_submit{
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &compute_wait,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &compute_cmd,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &compute_signal,
  };
  if (vkQueueSubmit2(compute_queue.queue, 1, &compute_submit, VK_NULL_HANDLE) != VK_SUCCESS) {
    vkw::ReportError("compute submit failed");
    return 1;
  }

  // 3. Transfer queue: wait output_ready, copy output_buffer -> readback, signal fence.
  const VkSemaphoreSubmitInfo transfer_out_wait{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = output_ready.handle,
      .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
  };
  const VkCommandBufferSubmitInfo transfer_out_cmd{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd_transfer_out,
  };
  const VkSubmitInfo2 transfer_out_submit{
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &transfer_out_wait,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &transfer_out_cmd,
  };
  if (vkQueueSubmit2(transfer_queue.queue, 1, &transfer_out_submit, done_fence.handle)
      != VK_SUCCESS) {
    vkw::ReportError("transfer output submit failed");
    return 1;
  }
  if (vkWaitForFences(context.Device(), 1, &done_fence.handle, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
    vkw::ReportError("vkWaitForFences failed");
    return 1;
  }

  if (!readback.Invalidate()) {
    vkw::ReportError("readback invalidate failed");
    return 1;
  }
  const auto *result = static_cast<const float *>(readback.Mapped());
  if (result == nullptr) {
    vkw::ReportError("readback buffer is not mapped");
    return 1;
  }
  for (std::uint32_t i = 0; i < kCount; ++i) {
    const float expected = input_values[i] * 2.0F + 1.0F;
    if (result[i] != expected) {
      vkw::ReportError("value mismatch at {}: got {}, expected {}", i, result[i], expected);
      return 1;
    }
  }
  std::printf("queue cooperation ok: %u floats transferred, computed and read back (%s)\n",
              static_cast<unsigned>(kCount), transfer_mode);
  return 0;
}

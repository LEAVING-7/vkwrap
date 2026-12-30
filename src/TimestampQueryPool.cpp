#include "vkw/TimestampQueryPool.hpp"

#include "vkw/Assert.hpp"
#include "vkw/Common.hpp"

namespace vkw {

TimestampQueryPool::~TimestampQueryPool() { Shutdown(); }

auto TimestampQueryPool::Init(const Device &device, std::uint32_t query_count) -> VkResult {
  Shutdown();
  VKW_ASSERT(static_cast<bool>(device));
  VKW_ASSERT(query_count > 0);
  device_ = &device;
  query_count_ = query_count;
  period_ns_ = device.Properties().limits.timestampPeriod;
  if (!(period_ns_ > 0.0F)) {
    return VK_SUCCESS;
  }
  const VkQueryPoolCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = query_count,
  };
  const VkResult result = device->vkCreateQueryPool(device.Handle(), &info, nullptr, &pool_);
  if (result != VK_SUCCESS) {
    ReportError(device, "failed to create timestamp query pool ({})", VkResultName(result));
    device_ = nullptr;
    query_count_ = 0;
    period_ns_ = 0.0F;
    return result;
  }
  device->vkResetQueryPool(device.Handle(), pool_, 0, query_count);
  return VK_SUCCESS;
}

void TimestampQueryPool::Shutdown() {
  if (device_ != nullptr && pool_ != VK_NULL_HANDLE) {
    device_->DevTable().vkDestroyQueryPool(device_->Handle(), pool_, nullptr);
  }
  device_ = nullptr;
  pool_ = VK_NULL_HANDLE;
  query_count_ = 0;
  period_ns_ = 0.0F;
}

void TimestampQueryPool::Reset(VkCommandBuffer cmd, std::uint32_t first,
                               std::uint32_t count) const {
  if (pool_ == VK_NULL_HANDLE || count == 0) {
    return;
  }
  VKW_ASSERT(first + count <= query_count_);
  device_->DevTable().vkCmdResetQueryPool(cmd, pool_, first, count);
}

void TimestampQueryPool::Write(VkCommandBuffer cmd, std::uint32_t query,
                               VkPipelineStageFlagBits stage) const {
  if (pool_ == VK_NULL_HANDLE) {
    return;
  }
  VKW_ASSERT(query < query_count_);
  device_->DevTable().vkCmdWriteTimestamp(cmd, stage, pool_, query);
}

auto TimestampQueryPool::Read(const Device &device, std::uint32_t first, std::uint32_t count,
                              std::span<std::uint64_t> out) const -> bool {
  if (pool_ == VK_NULL_HANDLE || count == 0 || out.size() < count || first + count > query_count_) {
    return false;
  }
  const VkResult result = device.DevTable().vkGetQueryPoolResults(
      device.Handle(), pool_, first, count, count * sizeof(std::uint64_t), out.data(),
      sizeof(std::uint64_t), VK_QUERY_RESULT_64_BIT);
  return result == VK_SUCCESS;
}

}  // namespace vkw

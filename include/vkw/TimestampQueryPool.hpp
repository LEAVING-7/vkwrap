#pragma once

#include <cstdint>
#include <span>

#include "vkw/Device.hpp"

#include <volk.h>

namespace vkw {

// RAII timestamp query pool with per-query reset/write/read helpers. When the
// device reports a zero timestampPeriod, Init succeeds as a no-op profiler
// (operator bool is false and all operations are no-ops / return false).
class TimestampQueryPool final {
 public:
  TimestampQueryPool() = default;
  TimestampQueryPool(const TimestampQueryPool &) = delete;
  auto operator=(const TimestampQueryPool &) -> TimestampQueryPool & = delete;
  ~TimestampQueryPool();

  auto Init(const Device &device, std::uint32_t query_count) -> VkResult;
  void Shutdown();

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return pool_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto QueryCount() const -> std::uint32_t {
    return query_count_;
  }

  // Nanoseconds per timestamp tick.
  [[nodiscard]]
  auto PeriodNs() const -> float {
    return period_ns_;
  }

  // Resets a contiguous query range inside a command buffer before writing it.
  void Reset(VkCommandBuffer cmd, std::uint32_t first, std::uint32_t count) const;

  // Writes one timestamp (defaults to all-commands pipeline stage).
  void Write(VkCommandBuffer cmd, std::uint32_t query,
             VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) const;

  // Reads raw 64-bit timestamp ticks for a contiguous query range.
  auto Read(const Device &device, std::uint32_t first, std::uint32_t count,
            std::span<std::uint64_t> out) const -> bool;

 private:
  const Device *device_ = nullptr;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  std::uint32_t query_count_ = 0;
  float period_ns_ = 0.0F;
};

}  // namespace vkw

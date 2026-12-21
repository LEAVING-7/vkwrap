#pragma once

#include <cstdint>
#include <span>
#include <utility>

#include <volk.h>

namespace vkw {

// Move-only RAII wrapper over a VkDescriptorSetLayout. When `binding_flags` is
// non-empty, VkDescriptorSetLayoutBindingFlagsCreateInfo is chained
// automatically (descriptor indexing: UPDATE_AFTER_BIND, PARTIALLY_BOUND, ...).
class DescriptorSetLayout final {
 public:
  DescriptorSetLayout() = default;
  DescriptorSetLayout(const DescriptorSetLayout &) = delete;
  auto operator=(const DescriptorSetLayout &) -> DescriptorSetLayout & = delete;

  DescriptorSetLayout(DescriptorSetLayout &&other) noexcept { *this = std::move(other); }

  auto operator=(DescriptorSetLayout &&other) noexcept -> DescriptorSetLayout & {
    if (this != &other) {
      Reset();
      device_ = std::exchange(other.device_, VK_NULL_HANDLE);
      layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~DescriptorSetLayout() { Reset(); }

  auto Init(VkDevice device, std::span<const VkDescriptorSetLayoutBinding> bindings,
            VkDescriptorSetLayoutCreateFlags flags = 0,
            std::span<const VkDescriptorBindingFlags> binding_flags = {}) -> VkResult;
  void Reset();

  [[nodiscard]]
  auto Handle() const -> VkDescriptorSetLayout {
    return layout_;
  }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
};

}  // namespace vkw

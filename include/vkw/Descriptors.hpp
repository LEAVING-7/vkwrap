#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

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
      bindings_ = std::move(other.bindings_);
      binding_flags_ = std::move(other.binding_flags_);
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

  // Binding descriptions passed to the last successful Init().
  [[nodiscard]]
  auto Bindings() const -> std::span<const VkDescriptorSetLayoutBinding> {
    return bindings_;
  }

  [[nodiscard]]
  auto BindingFlags() const -> std::span<const VkDescriptorBindingFlags> {
    return binding_flags_;
  }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorSetLayoutBinding> bindings_;
  std::vector<VkDescriptorBindingFlags> binding_flags_;
};

}  // namespace vkw

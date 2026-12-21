#include "vkw/Descriptors.hpp"

#include <format>
#include <utility>

#include "vkw/Common.hpp"
#include "vkw/DebugUtils.hpp"

namespace vkw {

auto DescriptorSetLayout::Init(VkDevice device,
                               std::span<const VkDescriptorSetLayoutBinding> bindings,
                               VkDescriptorSetLayoutCreateFlags flags,
                               std::span<const VkDescriptorBindingFlags> binding_flags)
    -> VkResult {
  if (device == VK_NULL_HANDLE) {
    ReportError("DescriptorSetLayout::Init: null device");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  if (!binding_flags.empty() && binding_flags.size() != bindings.size()) {
    ReportError("DescriptorSetLayout::Init: binding_flags size must match bindings size");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  Reset();
  const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = static_cast<std::uint32_t>(binding_flags.size()),
      .pBindingFlags = binding_flags.data(),
  };
  const VkDescriptorSetLayoutCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = binding_flags.empty() ? nullptr : &flags_info,
      .flags = flags,
      .bindingCount = static_cast<std::uint32_t>(bindings.size()),
      .pBindings = bindings.data(),
  };
  const VkResult result = vkCreateDescriptorSetLayout(device, &info, nullptr, &layout_);
  if (result != VK_SUCCESS) {
    layout_ = VK_NULL_HANDLE;
    ReportError("vkCreateDescriptorSetLayout failed ({})", VkResultName(result));
    return result;
  }
  device_ = device;
  return VK_SUCCESS;
}

void DescriptorSetLayout::Reset() {
  if (device_ != VK_NULL_HANDLE && layout_ != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
}

}  // namespace vkw

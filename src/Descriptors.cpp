#include "vkw/Descriptors.hpp"

#include "vkw/Assert.hpp"

namespace vkw {

auto DescriptorSetLayout::Init(VkDevice device,
                               std::span<const VkDescriptorSetLayoutBinding> bindings,
                               VkDescriptorSetLayoutCreateFlags flags,
                               std::span<const VkDescriptorBindingFlags> binding_flags)
    -> VkResult {
  VKW_ASSERT(device != VK_NULL_HANDLE);
  VKW_ASSERT(binding_flags.empty() || binding_flags.size() == bindings.size());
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
  VKW_ASSERT(vkCreateDescriptorSetLayout(device, &info, nullptr, &layout_) == VK_SUCCESS);
  device_ = device;
  bindings_.assign(bindings.begin(), bindings.end());
  binding_flags_.assign(binding_flags.begin(), binding_flags.end());
  return VK_SUCCESS;
}

void DescriptorSetLayout::Reset() {
  if (device_ != VK_NULL_HANDLE && layout_ != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, layout_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
  bindings_.clear();
  binding_flags_.clear();
}

}  // namespace vkw

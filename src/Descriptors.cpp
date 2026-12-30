#include "vkw/Descriptors.hpp"

#include "vkw/Assert.hpp"
#include "vkw/Common.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Device.hpp"

namespace vkw {

auto DescriptorSetLayout::Init(const Device &dev,
                               std::span<const VkDescriptorSetLayoutBinding> bindings,
                               VkDescriptorSetLayoutCreateFlags flags,
                               std::span<const VkDescriptorBindingFlags> binding_flags)
    -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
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
  VKW_ASSERT(dev->vkCreateDescriptorSetLayout(dev.Handle(), &info, nullptr, &layout_)
             == VK_SUCCESS);
  dev_ = &dev;
  bindings_.assign(bindings.begin(), bindings.end());
  binding_flags_.assign(binding_flags.begin(), binding_flags.end());
  return VK_SUCCESS;
}

void DescriptorSetLayout::Reset() {
  if (dev_ != nullptr && layout_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkDestroyDescriptorSetLayout(dev_->Handle(), layout_, nullptr);
  }
  dev_ = nullptr;
  layout_ = VK_NULL_HANDLE;
  bindings_.clear();
  binding_flags_.clear();
}

void DescriptorSet::Reset() {
  if (dev_ != nullptr && pool_ != VK_NULL_HANDLE && set_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkFreeDescriptorSets(dev_->Handle(), pool_, 1, &set_);
  }
  dev_ = nullptr;
  pool_ = VK_NULL_HANDLE;
  set_ = VK_NULL_HANDLE;
}

void DescriptorSet::Update(std::span<const VkWriteDescriptorSet> writes) const {
  if (writes.empty()) {
    return;
  }
  VKW_ASSERT(dev_ != nullptr);
  VKW_ASSERT(set_ != VK_NULL_HANDLE);
  dev_->DevTable().vkUpdateDescriptorSets(dev_->Handle(), static_cast<std::uint32_t>(writes.size()),
                                          writes.data(), 0, nullptr);
}

auto DescriptorSetLayoutBuilder::AddBinding(std::uint32_t binding, VkDescriptorType type,
                                            VkShaderStageFlags stages,
                                            std::uint32_t descriptor_count)
    -> DescriptorSetLayoutBuilder & {
  bindings_.push_back(VkDescriptorSetLayoutBinding{
      .binding = binding,
      .descriptorType = type,
      .descriptorCount = descriptor_count,
      .stageFlags = stages,
  });
  return *this;
}

auto DescriptorSetLayoutBuilder::AddBinding(const VkDescriptorSetLayoutBinding &binding)
    -> DescriptorSetLayoutBuilder & {
  bindings_.push_back(binding);
  return *this;
}

auto DescriptorSetLayoutBuilder::Clear() -> DescriptorSetLayoutBuilder & {
  bindings_.clear();
  return *this;
}

auto DescriptorSetLayoutBuilder::Build(
    const Device &dev, DescriptorSetLayout &out, VkDescriptorSetLayoutCreateFlags flags,
    std::span<const VkDescriptorBindingFlags> binding_flags) const -> VkResult {
  return out.Init(dev, bindings_, flags, binding_flags);
}

namespace {

auto IsImageDescriptorType(VkDescriptorType type) -> bool {
  return type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
         || type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || type == VK_DESCRIPTOR_TYPE_SAMPLER;
}

}  // namespace

auto DescriptorWriter::SampledImage(std::uint32_t binding, VkImageView view, VkImageLayout layout)
    -> DescriptorWriter & {
  entries_.push_back(Entry{
      .binding = binding,
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .image = {.imageView = view, .imageLayout = layout},
  });
  return *this;
}

auto DescriptorWriter::StorageImage(std::uint32_t binding, VkImageView view, VkImageLayout layout)
    -> DescriptorWriter & {
  entries_.push_back(Entry{
      .binding = binding,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .image = {.imageView = view, .imageLayout = layout},
  });
  return *this;
}

auto DescriptorWriter::CombinedImageSampler(std::uint32_t binding, VkImageView view,
                                            VkSampler sampler, VkImageLayout layout)
    -> DescriptorWriter & {
  entries_.push_back(Entry{
      .binding = binding,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .image = {.sampler = sampler, .imageView = view, .imageLayout = layout},
  });
  return *this;
}

auto DescriptorWriter::Sampler(std::uint32_t binding, VkSampler sampler) -> DescriptorWriter & {
  entries_.push_back(Entry{
      .binding = binding,
      .type = VK_DESCRIPTOR_TYPE_SAMPLER,
      .image = {.sampler = sampler},
  });
  return *this;
}

auto DescriptorWriter::UniformBuffer(std::uint32_t binding, VkBuffer buffer, VkDeviceSize offset,
                                     VkDeviceSize size) -> DescriptorWriter & {
  entries_.push_back(Entry{
      .binding = binding,
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .buffer = {.buffer = buffer, .offset = offset, .range = size},
  });
  return *this;
}

auto DescriptorWriter::StorageBuffer(std::uint32_t binding, VkBuffer buffer, VkDeviceSize offset,
                                     VkDeviceSize size) -> DescriptorWriter & {
  entries_.push_back(Entry{
      .binding = binding,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .buffer = {.buffer = buffer, .offset = offset, .range = size},
  });
  return *this;
}

void DescriptorWriter::Clear() {
  entries_.clear();
  writes_.clear();
}

auto DescriptorWriter::Writes(VkDescriptorSet dst_set) const
    -> std::span<const VkWriteDescriptorSet> {
  writes_.clear();
  writes_.reserve(entries_.size());
  for (const Entry &entry : entries_) {
    const bool image_type = IsImageDescriptorType(entry.type);
    writes_.push_back(VkWriteDescriptorSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dst_set,
        .dstBinding = entry.binding,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = entry.type,
        .pImageInfo = image_type ? &entry.image : nullptr,
        .pBufferInfo = image_type ? nullptr : &entry.buffer,
    });
  }
  return writes_;
}

void DescriptorWriter::Update(const DescriptorSet &set) const {
  const auto writes = Writes(set.Handle());
  if (!writes.empty()) {
    set.Update(writes);
  }
}

void DescriptorWriter::Push(const Device &dev, VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                            VkPipelineLayout layout, std::uint32_t set) const {
  const auto writes = Writes(VK_NULL_HANDLE);
  if (writes.empty()) {
    return;
  }
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(cmd != VK_NULL_HANDLE && layout != VK_NULL_HANDLE);
  dev->vkCmdPushDescriptorSet(cmd, bind_point, layout, set,
                              static_cast<std::uint32_t>(writes.size()), writes.data());
}

auto DescriptorPool::Init(const Device &dev, std::span<const VkDescriptorPoolSize> sizes,
                          std::uint32_t max_sets, VkDescriptorPoolCreateFlags flags) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  Reset();
  const VkDescriptorPoolCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      // Sets are freed individually by DescriptorSet::Reset().
      .flags = flags | VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = max_sets,
      .poolSizeCount = static_cast<std::uint32_t>(sizes.size()),
      .pPoolSizes = sizes.data(),
  };
  VKW_ASSERT(dev->vkCreateDescriptorPool(dev.Handle(), &info, nullptr, &pool_) == VK_SUCCESS);
  dev_ = &dev;
  return VK_SUCCESS;
}

void DescriptorPool::Reset() {
  if (dev_ != nullptr && pool_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkDestroyDescriptorPool(dev_->Handle(), pool_, nullptr);
  }
  dev_ = nullptr;
  pool_ = VK_NULL_HANDLE;
}

auto DescriptorPool::Allocate(const DescriptorSetLayout &layout) const -> DescriptorSet {
  return AllocateImpl(layout, nullptr);
}

auto DescriptorPool::AllocateVariable(const DescriptorSetLayout &layout,
                                      std::uint32_t variable_descriptor_count) const
    -> DescriptorSet {
  return AllocateImpl(layout, &variable_descriptor_count);
}

auto DescriptorPool::AllocateImpl(const DescriptorSetLayout &layout,
                                  const std::uint32_t *variable_count) const -> DescriptorSet {
  VKW_ASSERT(dev_ != nullptr);
  VKW_ASSERT(pool_ != VK_NULL_HANDLE);
  VKW_ASSERT(layout.Handle() != VK_NULL_HANDLE);
  VkDescriptorSetVariableDescriptorCountAllocateInfo variable_info{};
  if (variable_count != nullptr) {
    variable_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
    variable_info.descriptorSetCount = 1;
    variable_info.pDescriptorCounts = variable_count;
  }
  const VkDescriptorSetLayout layout_handle = layout.Handle();
  const VkDescriptorSetAllocateInfo info{
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .pNext = variable_count != nullptr ? &variable_info : nullptr,
      .descriptorPool = pool_,
      .descriptorSetCount = 1,
      .pSetLayouts = &layout_handle,
  };
  VkDescriptorSet set = VK_NULL_HANDLE;
  if (const VkResult result =
          dev_->DevTable().vkAllocateDescriptorSets(dev_->Handle(), &info, &set);
      result != VK_SUCCESS) {
    ReportError(*dev_, "vkAllocateDescriptorSets failed ({})", VkResultName(result));
    return {};
  }
  return DescriptorSet(*dev_, pool_, set);
}

auto BindlessTextures::Init(const Device &dev, std::uint32_t capacity, VkImageView dummy_view,
                            VkSampler dummy_sampler, VkShaderStageFlags stages) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(capacity > 0);
  VKW_ASSERT(dummy_view != VK_NULL_HANDLE);
  VKW_ASSERT(dummy_sampler != VK_NULL_HANDLE);
  Shutdown();
  dev_ = &dev;
  dummy_view_ = dummy_view;
  dummy_sampler_ = dummy_sampler;
  capacity_ = capacity;
  next_index_ = 1;

  const std::array<VkDescriptorSetLayoutBinding, 2> bindings = {{
      VkDescriptorSetLayoutBinding{
          .binding = 0,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .descriptorCount = capacity,
          .stageFlags = stages,
      },
      VkDescriptorSetLayoutBinding{
          .binding = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
          .descriptorCount = capacity,
          .stageFlags = stages,
      },
  }};
  const VkDescriptorBindingFlags binding_flags =
      VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT
      | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
  const std::array<VkDescriptorBindingFlags, 2> all_binding_flags = {
      {binding_flags, binding_flags}};
  if (const VkResult result =
          layout_.Init(dev, bindings, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                       all_binding_flags);
      result != VK_SUCCESS) {
    Shutdown();
    return result;
  }

  const std::array<VkDescriptorPoolSize, 2> sizes = {{
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, capacity},
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLER, capacity},
  }};
  if (const VkResult result =
          pool_.Init(dev, sizes, 1, VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT);
      result != VK_SUCCESS) {
    Shutdown();
    return result;
  }
  set_ = pool_.Allocate(layout_);
  if (set_.Handle() == VK_NULL_HANDLE) {
    Shutdown();
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  if (!Write(0, dummy_view, dummy_sampler)) {
    Shutdown();
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  return VK_SUCCESS;
}

void BindlessTextures::Shutdown() {
  set_.Reset();
  pool_.Reset();
  layout_.Reset();
  free_indices_.clear();
  capacity_ = 0;
  next_index_ = 1;
  dummy_view_ = VK_NULL_HANDLE;
  dummy_sampler_ = VK_NULL_HANDLE;
  dev_ = nullptr;
}

auto BindlessTextures::Register(VkImageView view, VkSampler sampler) -> std::uint32_t {
  if (set_.Handle() == VK_NULL_HANDLE || view == VK_NULL_HANDLE || sampler == VK_NULL_HANDLE) {
    return kInvalidIndex;
  }
  std::uint32_t index = kInvalidIndex;
  if (!free_indices_.empty()) {
    index = free_indices_.back();
    free_indices_.pop_back();
  } else if (next_index_ < capacity_) {
    index = next_index_++;
  } else {
    return kInvalidIndex;
  }
  if (!Write(index, view, sampler)) {
    free_indices_.push_back(index);
    return kInvalidIndex;
  }
  return index;
}

auto BindlessTextures::Write(std::uint32_t index, VkImageView view, VkSampler sampler) -> bool {
  if (set_.Handle() == VK_NULL_HANDLE || index >= capacity_ || view == VK_NULL_HANDLE
      || sampler == VK_NULL_HANDLE) {
    return false;
  }
  const VkDescriptorImageInfo image_info{
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
  };
  const VkDescriptorImageInfo sampler_info{
      .sampler = sampler,
  };
  const std::array<VkWriteDescriptorSet, 2> writes = {{
      VkWriteDescriptorSet{
          .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = set_.Handle(),
          .dstBinding = 0,
          .dstArrayElement = index,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .pImageInfo = &image_info,
      },
      VkWriteDescriptorSet{
          .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = set_.Handle(),
          .dstBinding = 1,
          .dstArrayElement = index,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
          .pImageInfo = &sampler_info,
      },
  }};
  set_.Update(writes);
  return true;
}

void BindlessTextures::Unregister(std::uint32_t index) {
  VKW_ASSERT(index != 0 && index < capacity_);
  static_cast<void>(Write(index, dummy_view_, dummy_sampler_));
  free_indices_.push_back(index);
}

}  // namespace vkw

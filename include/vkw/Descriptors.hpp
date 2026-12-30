#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <volk.h>

namespace vkw {

class Device;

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
      dev_ = std::exchange(other.dev_, nullptr);
      layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
      bindings_ = std::move(other.bindings_);
      binding_flags_ = std::move(other.binding_flags_);
    }
    return *this;
  }

  ~DescriptorSetLayout() { Reset(); }

  auto Init(const Device &dev, std::span<const VkDescriptorSetLayoutBinding> bindings,
            VkDescriptorSetLayoutCreateFlags flags = 0,
            std::span<const VkDescriptorBindingFlags> binding_flags = {}) -> VkResult;
  void Reset();

  [[nodiscard]]
  auto Handle() const -> VkDescriptorSetLayout {
    return layout_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return layout_ != VK_NULL_HANDLE;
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
  const Device *dev_ = nullptr;
  VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorSetLayoutBinding> bindings_;
  std::vector<VkDescriptorBindingFlags> binding_flags_;
};

// Move-only RAII wrapper over an allocated VkDescriptorSet. The set is freed
// back to its pool by Reset()/destruction; the owning DescriptorPool must
// outlive the set.
class DescriptorSet final {
 public:
  DescriptorSet() = default;
  DescriptorSet(const DescriptorSet &) = delete;
  auto operator=(const DescriptorSet &) -> DescriptorSet & = delete;

  DescriptorSet(DescriptorSet &&other) noexcept { *this = std::move(other); }

  auto operator=(DescriptorSet &&other) noexcept -> DescriptorSet & {
    if (this != &other) {
      Reset();
      dev_ = std::exchange(other.dev_, nullptr);
      pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
      set_ = std::exchange(other.set_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~DescriptorSet() { Reset(); }

  void Reset();

  // Applies descriptor writes via vkUpdateDescriptorSets.
  void Update(std::span<const VkWriteDescriptorSet> writes) const;

  [[nodiscard]]
  auto Handle() const -> VkDescriptorSet {
    return set_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return set_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Pool() const -> VkDescriptorPool {
    return pool_;
  }

 private:
  friend class DescriptorPool;

  DescriptorSet(const Device &dev, VkDescriptorPool pool, VkDescriptorSet set)
      : dev_(&dev), pool_(pool), set_(set) {}

  const Device *dev_ = nullptr;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
};

// Move-only RAII wrapper over a VkDescriptorPool.
class DescriptorPool final {
 public:
  DescriptorPool() = default;
  DescriptorPool(const DescriptorPool &) = delete;
  auto operator=(const DescriptorPool &) -> DescriptorPool & = delete;

  DescriptorPool(DescriptorPool &&other) noexcept { *this = std::move(other); }

  auto operator=(DescriptorPool &&other) noexcept -> DescriptorPool & {
    if (this != &other) {
      Reset();
      dev_ = std::exchange(other.dev_, nullptr);
      pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~DescriptorPool() { Reset(); }

  auto Init(const Device &dev, std::span<const VkDescriptorPoolSize> sizes, std::uint32_t max_sets,
            VkDescriptorPoolCreateFlags flags = 0) -> VkResult;
  void Reset();

  // Allocates one set. Returns an empty DescriptorSet on failure.
  [[nodiscard]]
  auto Allocate(const DescriptorSetLayout &layout) const -> DescriptorSet;

  // Allocates one set whose last runtime-sized array binding gets
  // `variable_descriptor_count` descriptors.
  [[nodiscard]]
  auto AllocateVariable(const DescriptorSetLayout &layout,
                        std::uint32_t variable_descriptor_count) const -> DescriptorSet;

  [[nodiscard]]
  auto Handle() const -> VkDescriptorPool {
    return pool_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return pool_ != VK_NULL_HANDLE;
  }

 private:
  auto AllocateImpl(const DescriptorSetLayout &layout, const std::uint32_t *variable_count) const
      -> DescriptorSet;

  const Device *dev_ = nullptr;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
};

// Fluent builder for VkDescriptorSetLayoutBinding arrays and descriptor set
// layouts. Bindings stay in insertion order; Build() forwards them (plus
// optional binding flags) to DescriptorSetLayout::Init.
class DescriptorSetLayoutBuilder final {
 public:
  auto AddBinding(std::uint32_t binding, VkDescriptorType type, VkShaderStageFlags stages,
                  std::uint32_t descriptor_count = 1) -> DescriptorSetLayoutBuilder &;
  auto AddBinding(const VkDescriptorSetLayoutBinding &binding) -> DescriptorSetLayoutBuilder &;
  auto Clear() -> DescriptorSetLayoutBuilder &;

  [[nodiscard]]
  auto Empty() const -> bool {
    return bindings_.empty();
  }

  [[nodiscard]]
  auto Bindings() const -> std::span<const VkDescriptorSetLayoutBinding> {
    return bindings_;
  }

  auto Build(const Device &dev, DescriptorSetLayout &out,
             VkDescriptorSetLayoutCreateFlags flags = 0,
             std::span<const VkDescriptorBindingFlags> binding_flags = {}) const -> VkResult;

 private:
  std::vector<VkDescriptorSetLayoutBinding> bindings_;
};

// Fluent writer for push descriptors and descriptor set updates. Entries are
// stored contiguously and VkWriteDescriptorSet pointers are materialized when
// Writes()/Update()/Push() is called, so chained calls never invalidate them.
class DescriptorWriter final {
 public:
  DescriptorWriter() = default;

  auto SampledImage(std::uint32_t binding, VkImageView view,
                    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) -> DescriptorWriter &;
  auto StorageImage(std::uint32_t binding, VkImageView view,
                    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) -> DescriptorWriter &;
  auto CombinedImageSampler(std::uint32_t binding, VkImageView view, VkSampler sampler,
                            VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) -> DescriptorWriter &;
  auto Sampler(std::uint32_t binding, VkSampler sampler) -> DescriptorWriter &;
  auto UniformBuffer(std::uint32_t binding, VkBuffer buffer, VkDeviceSize offset = 0,
                     VkDeviceSize size = VK_WHOLE_SIZE) -> DescriptorWriter &;
  auto StorageBuffer(std::uint32_t binding, VkBuffer buffer, VkDeviceSize offset = 0,
                     VkDeviceSize size = VK_WHOLE_SIZE) -> DescriptorWriter &;

  void Clear();

  [[nodiscard]]
  auto Empty() const -> bool {
    return entries_.empty();
  }

  // Materializes VkWriteDescriptorSet entries. `dst_set` is used for
  // vkUpdateDescriptorSets (ignored by push descriptors).
  [[nodiscard]]
  auto Writes(VkDescriptorSet dst_set = VK_NULL_HANDLE) const
      -> std::span<const VkWriteDescriptorSet>;

  void Update(const DescriptorSet &set) const;
  void Push(const Device &dev, VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
            VkPipelineLayout layout, std::uint32_t set) const;

 private:
  struct Entry {
    std::uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    VkDescriptorImageInfo image{};
    VkDescriptorBufferInfo buffer{};
  };

  std::vector<Entry> entries_;
  mutable std::vector<VkWriteDescriptorSet> writes_;
};

// Fixed-capacity bindless sampled-image + sampler registry backed by a single
// descriptor set (binding 0: sampled images, binding 1: samplers). Slot 0 is
// a caller-provided dummy used for "no texture" indices. Registration writes
// the descriptor in place; bindings are partially bound and update-after-bind
// so slots can be written at any time. The caller must ensure a slot is not
// unregistered/reused while a submitted draw may still sample it (wait for
// the uploading/rendering timeline value first).
class BindlessTextures final {
 public:
  static constexpr std::uint32_t kInvalidIndex = UINT32_MAX;

  BindlessTextures() = default;
  BindlessTextures(const BindlessTextures &) = delete;
  auto operator=(const BindlessTextures &) -> BindlessTextures & = delete;

  BindlessTextures(BindlessTextures &&other) noexcept { *this = std::move(other); }

  auto operator=(BindlessTextures &&other) noexcept -> BindlessTextures & {
    if (this != &other) {
      Shutdown();
      dev_ = std::exchange(other.dev_, nullptr);
      dummy_view_ = std::exchange(other.dummy_view_, VK_NULL_HANDLE);
      dummy_sampler_ = std::exchange(other.dummy_sampler_, VK_NULL_HANDLE);
      capacity_ = std::exchange(other.capacity_, 0);
      next_index_ = std::exchange(other.next_index_, 1);
      free_indices_ = std::move(other.free_indices_);
      layout_ = std::move(other.layout_);
      pool_ = std::move(other.pool_);
      set_ = std::move(other.set_);
    }
    return *this;
  }

  ~BindlessTextures() { Shutdown(); }

  // `capacity` counts both arrays including the dummy slot 0, which is
  // written from `dummy_view`/`dummy_sampler`.
  auto Init(const Device &dev, std::uint32_t capacity, VkImageView dummy_view,
            VkSampler dummy_sampler, VkShaderStageFlags stages = VK_SHADER_STAGE_FRAGMENT_BIT)
      -> VkResult;
  void Shutdown();

  // Allocates a slot and writes {view, sampler} into it. Returns
  // kInvalidIndex when the registry is full or not initialized.
  auto Register(VkImageView view, VkSampler sampler) -> std::uint32_t;

  // Writes an existing slot in place. Returns false when out of range.
  auto Write(std::uint32_t index, VkImageView view, VkSampler sampler) -> bool;

  // Restores the dummy descriptor and recycles the slot (never slot 0).
  void Unregister(std::uint32_t index);

  [[nodiscard]]
  auto Layout() const -> const DescriptorSetLayout & {
    return layout_;
  }

  [[nodiscard]]
  auto Set() const -> const DescriptorSet & {
    return set_;
  }

  // True while initialized: the backing descriptor set and all its owning
  // objects exist (cleared by Shutdown()).
  [[nodiscard]]
  explicit operator bool() const noexcept {
    return set_.Handle() != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Capacity() const -> std::uint32_t {
    return capacity_;
  }

 private:
  const Device *dev_ = nullptr;
  VkImageView dummy_view_ = VK_NULL_HANDLE;
  VkSampler dummy_sampler_ = VK_NULL_HANDLE;
  std::uint32_t capacity_ = 0;
  std::uint32_t next_index_ = 1;
  std::vector<std::uint32_t> free_indices_;
  DescriptorSetLayout layout_;
  DescriptorPool pool_;
  DescriptorSet set_;
};

}  // namespace vkw

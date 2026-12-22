#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "vkw/Descriptors.hpp"
#include "vkw/Pipeline.hpp"

#include <volk.h>

namespace vkw {

// One descriptor binding merged across all reflected shader stages. Bindings
// are sorted by (set, binding). `descriptor_count` is 0 for runtime-sized
// descriptor arrays, where the caller chooses the layout descriptorCount.
struct ReflectedBinding {
  std::uint32_t set = 0;
  std::uint32_t binding = 0;
  VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_SAMPLER;
  std::uint32_t descriptor_count = 0;
  VkShaderStageFlags stage_flags = 0;
  const char *name = nullptr;
};

// SPIR-V reflection built on the Vulkan SDK's SPIRV-Reflect. Add one entry
// point per shader stage, then either query the merged resources directly,
// generate Vulkan layouts from them, or validate hand-written layouts.
class ShaderReflection final {
 public:
  ShaderReflection();
  ~ShaderReflection();
  ShaderReflection(const ShaderReflection &) = delete;
  auto operator=(const ShaderReflection &) -> ShaderReflection & = delete;

  ShaderReflection(ShaderReflection &&other) noexcept;
  auto operator=(ShaderReflection &&other) noexcept -> ShaderReflection &;

  // Parses one SPIR-V module at `entry_point`, verifies that its execution
  // model matches `stage`, and merges its descriptor bindings and push
  // constant blocks with previously added stages. `name` fields in Bindings()
  // point into reflection-owned storage. On failure an error is reported and
  // the reflected state is left unchanged.
  auto AddStage(VkShaderStageFlagBits stage, std::span<const std::uint32_t> spirv,
                const char *entry_point = "main") -> bool;

  void Reset();

  // Merged descriptor bindings, sorted by (set, binding).
  [[nodiscard]]
  auto Bindings() const -> std::span<const ReflectedBinding>;

  // Number of descriptor sets to cover: max reflected set + 1 (0 if no
  // bindings are present). Sets without bindings still have empty entries.
  [[nodiscard]]
  auto DescriptorSetCount() const -> std::uint32_t;

  // Generated Vulkan layout bindings for `set`, sorted by binding.
  // Runtime-sized descriptor arrays have descriptorCount == 0.
  [[nodiscard]]
  auto DescriptorSetBindings(std::uint32_t set) const
      -> std::span<const VkDescriptorSetLayoutBinding>;

  // Generated push constant ranges. Each stage uses at most one range and
  // overlapping/touching per-stage ranges are merged with ORed stage flags.
  [[nodiscard]]
  auto PushConstantRanges() const -> std::span<const VkPushConstantRange>;

  // Creates a descriptor set layout from the reflected bindings of `set`.
  // `flags` and `binding_flags` are forwarded to DescriptorSetLayout::Init.
  // Fails with VK_ERROR_INITIALIZATION_FAILED when the set contains a
  // runtime-sized descriptor array (explicit descriptorCount required).
  auto InitDescriptorSetLayout(VkDevice device, std::uint32_t set, DescriptorSetLayout &out,
                               VkDescriptorSetLayoutCreateFlags flags = 0,
                               std::span<const VkDescriptorBindingFlags> binding_flags = {}) const
      -> VkResult;

  // Creates layouts for descriptor sets 0 .. DescriptorSetCount()-1, including
  // empty layouts for gaps. On failure `out_layouts` is cleared.
  auto InitDescriptorSetLayouts(VkDevice device, std::vector<DescriptorSetLayout> &out_layouts,
                                VkDescriptorSetLayoutCreateFlags flags = 0) const -> VkResult;

  // Creates a pipeline layout using the given set layouts and the reflected
  // push constant ranges.
  auto InitPipelineLayout(VkDevice device, std::span<const DescriptorSetLayout> set_layouts,
                          PipelineLayout &out) const -> VkResult;

  // Checks that `bindings` provide every descriptor required in `set` with a
  // compatible type, count, and shader stage flags. Extra layout bindings are
  // allowed. Missing or incompatible resources are reported and return false.
  auto ValidateDescriptorSetBindings(std::uint32_t set,
                                     std::span<const VkDescriptorSetLayoutBinding> bindings) const
      -> bool;

  // Checks that `ranges` cover every reflected push constant block for its
  // stage and contain no overlapping stage flags. Extra valid ranges are
  // allowed. Issues are reported and return false.
  auto ValidatePushConstantRanges(std::span<const VkPushConstantRange> ranges) const -> bool;

  // Validates descriptor set layouts indexed by set number and push constant
  // ranges against all reflected stages.
  auto Validate(std::span<const DescriptorSetLayout> set_layouts,
                std::span<const VkPushConstantRange> push_constant_ranges) const -> bool;

  auto Validate(std::span<const DescriptorSetLayout> set_layouts,
                const PipelineLayout &pipeline_layout) const -> bool;

 private:
  struct Impl;
  Impl *impl_ = nullptr;
};

}  // namespace vkw

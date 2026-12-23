#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "vkw/Descriptors.hpp"
#include "vkw/Pipeline.hpp"

#include <volk.h>

namespace vkw {

class Device;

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

// One non-built-in vertex shader input, sorted by location.
struct ReflectedVertexInput {
  std::uint32_t location = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  // Bytes occupied by one vertex attribute of `format`.
  std::uint32_t byte_size = 0;
  const char *name = nullptr;
};

enum class SpecializationConstantType : std::uint8_t {
  kBool,
  kInt,
  kUint,
  kFloat,
};

// One specialization constant reflected from a shader stage. `default_value`
// points to `data_size` bytes of reflection-owned SPIR-V default data.
struct ReflectedSpecializationConstant {
  std::uint32_t constant_id = 0;
  std::uint32_t data_size = 0;
  SpecializationConstantType type = SpecializationConstantType::kBool;
  VkShaderStageFlags stage_flags = 0;
  const char *name = nullptr;
  const void *default_value = nullptr;
};

// SPIR-V reflection built on the Vulkan SDK's SPIRV-Reflect. Add one entry
// point per shader stage, then either query the merged resources directly,
// generate Vulkan layouts from them, or validate hand-written layouts.
class SpirvReflection final {
 public:
  SpirvReflection();
  ~SpirvReflection();
  SpirvReflection(const SpirvReflection &) = delete;
  auto operator=(const SpirvReflection &) -> SpirvReflection & = delete;

  SpirvReflection(SpirvReflection &&other) noexcept;
  auto operator=(SpirvReflection &&other) noexcept -> SpirvReflection &;

  // Parses one SPIR-V module at `entry_point`, verifies that its execution
  // model matches `stage`, and merges its descriptor bindings, push constant
  // blocks, vertex inputs (vertex stage only), and specialization constants
  // with previously added stages. `name` and `default_value` fields in the
  // reflected results point into reflection-owned storage. On failure an error
  // is reported and the reflected state is left unchanged.
  auto AddStage(VkShaderStageFlagBits stage, std::span<const std::uint32_t> spirv,
                const char *entry_point = "main") -> bool;

  void Reset();

  // False only after being moved from; a default-constructed reflection is
  // valid and simply has no reflected stages yet.
  [[nodiscard]]
  explicit operator bool() const noexcept {
    return impl_ != nullptr;
  }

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
  auto DescriptorSetBindings(std::uint32_t set) const -> std::vector<VkDescriptorSetLayoutBinding>;

  // Generated push constant ranges. Each stage uses at most one range and
  // overlapping/touching per-stage ranges are merged with ORed stage flags.
  [[nodiscard]]
  auto PushConstantRanges() const -> std::vector<VkPushConstantRange>;

  // Non-built-in vertex shader inputs sorted by location.
  [[nodiscard]]
  auto VertexInputs() const -> std::span<const ReflectedVertexInput>;

  // Generated tightly packed single-binding (binding 0) vertex input layout.
  // Both vectors are empty when the reflected vertex stage has no inputs.
  [[nodiscard]]
  auto VertexInputBindings() const -> std::vector<VkVertexInputBindingDescription>;
  [[nodiscard]]
  auto VertexInputAttributes() const -> std::vector<VkVertexInputAttributeDescription>;

  // Checks that `attributes` cover all reflected vertex inputs with matching
  // location and format, reference an existing binding, and fit within that
  // binding's stride. Extra attributes or bindings are allowed.
  auto ValidateVertexInput(std::span<const VkVertexInputBindingDescription> bindings,
                           std::span<const VkVertexInputAttributeDescription> attributes) const
      -> bool;

  // Reflected specialization constants sorted by (stage_flags, constant_id).
  [[nodiscard]]
  auto SpecializationConstants() const -> std::span<const ReflectedSpecializationConstant>;
  [[nodiscard]]
  auto SpecializationConstants(VkShaderStageFlagBits stage) const
      -> std::span<const ReflectedSpecializationConstant>;

  // Validates specialization map entries/data for `stage`: every constant ID
  // must exist in that stage, sizes must match and entries must be unique and
  // lie within the data range. nullptr / empty entries use defaults and pass.
  auto ValidateSpecialization(VkShaderStageFlagBits stage,
                              const VkSpecializationInfo *specialization) const -> bool;
  auto ValidateSpecialization(VkShaderStageFlagBits stage,
                              std::span<const VkSpecializationMapEntry> entries,
                              std::span<const std::byte> data) const -> bool;

  // Creates a descriptor set layout from the reflected bindings of `set`.
  // `flags` and `binding_flags` are forwarded to DescriptorSetLayout::Init.
  // Fails with VK_ERROR_INITIALIZATION_FAILED when the set contains a
  // runtime-sized descriptor array (explicit descriptorCount required).
  auto InitDescriptorSetLayout(const Device &dev, std::uint32_t set, DescriptorSetLayout &out,
                               VkDescriptorSetLayoutCreateFlags flags = 0,
                               std::span<const VkDescriptorBindingFlags> binding_flags = {}) const
      -> VkResult;

  // Creates layouts for descriptor sets 0 .. DescriptorSetCount()-1, including
  // empty layouts for gaps. On failure `out_layouts` is cleared.
  auto InitDescriptorSetLayouts(const Device &dev, std::vector<DescriptorSetLayout> &out_layouts,
                                VkDescriptorSetLayoutCreateFlags flags = 0) const -> VkResult;

  // Creates a pipeline layout using the given set layouts and the reflected
  // push constant ranges.
  auto InitPipelineLayout(const Device &dev, std::span<const DescriptorSetLayout> set_layouts,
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

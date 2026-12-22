#include "vkw/Reflection.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include "vkw/Assert.hpp"
#include "vkw/DebugUtils.hpp"

#include <spirv_reflect.h>
#include <vulkan/vk_enum_string_helper.h>

namespace vkw {
namespace {

constexpr std::uint32_t kInvalidBinding = 0xFFFFFFFFU;

struct PushConstantRequirement {
  VkShaderStageFlags stage_flags = 0;
  std::uint32_t offset = 0;
  std::uint32_t size = 0;
};

struct PushConstantStageSpan {
  VkShaderStageFlags stage_flags = 0;
  std::uint32_t offset = 0;
  std::uint32_t end = 0;
};

auto ReflectResultName(SpvReflectResult result) -> const char * {
  switch (result) {
    case SPV_REFLECT_RESULT_SUCCESS:
      return "SPV_REFLECT_RESULT_SUCCESS";
    case SPV_REFLECT_RESULT_NOT_READY:
      return "SPV_REFLECT_RESULT_NOT_READY";
    case SPV_REFLECT_RESULT_ERROR_PARSE_FAILED:
      return "SPV_REFLECT_RESULT_ERROR_PARSE_FAILED";
    case SPV_REFLECT_RESULT_ERROR_ALLOC_FAILED:
      return "SPV_REFLECT_RESULT_ERROR_ALLOC_FAILED";
    case SPV_REFLECT_RESULT_ERROR_RANGE_EXCEEDED:
      return "SPV_REFLECT_RESULT_ERROR_RANGE_EXCEEDED";
    case SPV_REFLECT_RESULT_ERROR_NULL_POINTER:
      return "SPV_REFLECT_RESULT_ERROR_NULL_POINTER";
    case SPV_REFLECT_RESULT_ERROR_INTERNAL_ERROR:
      return "SPV_REFLECT_RESULT_ERROR_INTERNAL_ERROR";
    case SPV_REFLECT_RESULT_ERROR_COUNT_MISMATCH:
      return "SPV_REFLECT_RESULT_ERROR_COUNT_MISMATCH";
    case SPV_REFLECT_RESULT_ERROR_ELEMENT_NOT_FOUND:
      return "SPV_REFLECT_RESULT_ERROR_ELEMENT_NOT_FOUND";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_CODE_SIZE:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_CODE_SIZE";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_MAGIC_NUMBER:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_MAGIC_NUMBER";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_UNEXPECTED_EOF:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_UNEXPECTED_EOF";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_ID_REFERENCE:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_ID_REFERENCE";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_SET_NUMBER_OVERFLOW:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_SET_NUMBER_OVERFLOW";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_STORAGE_CLASS:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_STORAGE_CLASS";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_RECURSION:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_RECURSION";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_INSTRUCTION:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_INSTRUCTION";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_UNEXPECTED_BLOCK_DATA:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_UNEXPECTED_BLOCK_DATA";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_BLOCK_MEMBER_REFERENCE:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_BLOCK_MEMBER_REFERENCE";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_ENTRY_POINT:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_ENTRY_POINT";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_EXECUTION_MODE:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_INVALID_EXECUTION_MODE";
    case SPV_REFLECT_RESULT_ERROR_SPIRV_MAX_RECURSIVE_EXCEEDED:
      return "SPV_REFLECT_RESULT_ERROR_SPIRV_MAX_RECURSIVE_EXCEEDED";
    default:
      return "SPV_REFLECT_RESULT_UNKNOWN";
  }
}

auto IsSupportedDescriptorType(SpvReflectDescriptorType type) -> bool {
  const auto value = static_cast<std::uint32_t>(type);
  return value <= static_cast<std::uint32_t>(SPV_REFLECT_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
         || value
                == static_cast<std::uint32_t>(
                    SPV_REFLECT_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
}

auto VertexFormatSize(VkFormat format) -> std::uint32_t {
  switch (format) {
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT:
      return 2;
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16_SFLOAT:
      return 4;
    case VK_FORMAT_R16G16B16_UINT:
    case VK_FORMAT_R16G16B16_SINT:
    case VK_FORMAT_R16G16B16_SFLOAT:
      return 6;
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return 8;
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32_SFLOAT:
      return 4;
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32_SFLOAT:
      return 8;
    case VK_FORMAT_R32G32B32_UINT:
    case VK_FORMAT_R32G32B32_SINT:
    case VK_FORMAT_R32G32B32_SFLOAT:
      return 12;
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return 16;
    case VK_FORMAT_R64_UINT:
    case VK_FORMAT_R64_SINT:
    case VK_FORMAT_R64_SFLOAT:
      return 8;
    case VK_FORMAT_R64G64_UINT:
    case VK_FORMAT_R64G64_SINT:
    case VK_FORMAT_R64G64_SFLOAT:
      return 16;
    case VK_FORMAT_R64G64B64_UINT:
    case VK_FORMAT_R64G64B64_SINT:
    case VK_FORMAT_R64G64B64_SFLOAT:
      return 24;
    case VK_FORMAT_R64G64B64A64_UINT:
    case VK_FORMAT_R64G64B64A64_SINT:
    case VK_FORMAT_R64G64B64A64_SFLOAT:
      return 32;
    default:
      return 0;
  }
}

void BuildPackedVertexInput(const std::vector<ReflectedVertexInput> &inputs,
                            std::vector<VkVertexInputBindingDescription> &bindings,
                            std::vector<VkVertexInputAttributeDescription> &attributes) {
  bindings.clear();
  attributes.clear();
  if (inputs.empty()) {
    return;
  }
  attributes.reserve(inputs.size());
  std::uint32_t offset = 0;
  for (const ReflectedVertexInput &input : inputs) {
    attributes.push_back(VkVertexInputAttributeDescription{
        .location = input.location,
        .binding = 0,
        .format = input.format,
        .offset = offset,
    });
    offset += input.byte_size;
  }
  bindings.push_back(VkVertexInputBindingDescription{
      .binding = 0,
      .stride = offset,
      .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
  });
}

void CollectPushConstantSpan(const SpvReflectBlockVariable &block, std::uint32_t &min_offset,
                             std::uint32_t &max_end) {
  if (block.member_count == 0) {
    min_offset = std::min(min_offset, block.absolute_offset);
    max_end = std::max(max_end, block.absolute_offset + block.size);
    return;
  }
  for (std::uint32_t i = 0; i < block.member_count; ++i) {
    CollectPushConstantSpan(block.members[i], min_offset, max_end);
  }
}

auto BuildSetBindings(const std::vector<ReflectedBinding> &bindings)
    -> std::vector<std::vector<VkDescriptorSetLayoutBinding>> {
  std::uint32_t set_count = 0;
  for (const ReflectedBinding &binding : bindings) {
    set_count = std::max(set_count, binding.set + 1);
  }
  std::vector<std::vector<VkDescriptorSetLayoutBinding>> sets(set_count);
  for (const ReflectedBinding &binding : bindings) {
    sets[binding.set].push_back(VkDescriptorSetLayoutBinding{
        .binding = binding.binding,
        .descriptorType = binding.descriptor_type,
        .descriptorCount = binding.descriptor_count,
        .stageFlags = binding.stage_flags,
        .pImmutableSamplers = nullptr,
    });
  }
  return sets;
}

auto BuildPushConstantRanges(std::span<const PushConstantRequirement> requirements)
    -> std::vector<VkPushConstantRange> {
  std::vector<PushConstantStageSpan> spans;
  for (const PushConstantRequirement &requirement : requirements) {
    if (requirement.size == 0) {
      continue;
    }
    // Round generated range ends up to the 16-byte block alignment used by
    // SPIRV-Reflect so callers can safely push their padded C++ structs.
    const std::uint64_t raw_end = static_cast<std::uint64_t>(requirement.offset) + requirement.size;
    const auto end = static_cast<std::uint32_t>((raw_end + 15U) & ~15ULL);
    const auto found =
        std::find_if(spans.begin(), spans.end(), [&](const PushConstantStageSpan &span) {
          return span.stage_flags == requirement.stage_flags;
        });
    if (found == spans.end()) {
      spans.push_back(PushConstantStageSpan{
          .stage_flags = requirement.stage_flags,
          .offset = requirement.offset,
          .end = end,
      });
    } else {
      found->offset = std::min(found->offset, requirement.offset);
      found->end = std::max(found->end, end);
    }
  }
  std::sort(spans.begin(), spans.end(),
            [](const PushConstantStageSpan &a, const PushConstantStageSpan &b) {
              return a.offset != b.offset ? a.offset < b.offset : a.end < b.end;
            });

  std::vector<VkPushConstantRange> ranges;
  for (const PushConstantStageSpan &span : spans) {
    if (ranges.empty()) {
      ranges.push_back(VkPushConstantRange{
          .stageFlags = span.stage_flags,
          .offset = span.offset,
          .size = span.end - span.offset,
      });
      continue;
    }
    VkPushConstantRange &back = ranges.back();
    const std::uint32_t back_end = back.offset + back.size;
    if (span.offset <= back_end) {
      back.stageFlags |= span.stage_flags;
      back.size = std::max(back_end, span.end) - back.offset;
    } else {
      ranges.push_back(VkPushConstantRange{
          .stageFlags = span.stage_flags,
          .offset = span.offset,
          .size = span.end - span.offset,
      });
    }
  }
  return ranges;
}

auto EnumerateEntryPointBindings(const SpvReflectShaderModule &module, const char *entry_point,
                                 std::vector<SpvReflectDescriptorBinding *> &out) -> bool {
  std::uint32_t count = 0;
  SpvReflectResult result =
      spvReflectEnumerateEntryPointDescriptorBindings(&module, entry_point, &count, nullptr);
  if (result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("spvReflectEnumerateEntryPointDescriptorBindings failed ({})",
                ReflectResultName(result));
    return false;
  }
  out.resize(count);
  if (count == 0) {
    return true;
  }
  result =
      spvReflectEnumerateEntryPointDescriptorBindings(&module, entry_point, &count, out.data());
  if (result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("spvReflectEnumerateEntryPointDescriptorBindings failed ({})",
                ReflectResultName(result));
    return false;
  }
  return true;
}

auto EnumerateEntryPointPushConstants(const SpvReflectShaderModule &module, const char *entry_point,
                                      std::vector<SpvReflectBlockVariable *> &out) -> bool {
  std::uint32_t count = 0;
  SpvReflectResult result =
      spvReflectEnumerateEntryPointPushConstantBlocks(&module, entry_point, &count, nullptr);
  if (result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("spvReflectEnumerateEntryPointPushConstantBlocks failed ({})",
                ReflectResultName(result));
    return false;
  }
  out.resize(count);
  if (count == 0) {
    return true;
  }
  result =
      spvReflectEnumerateEntryPointPushConstantBlocks(&module, entry_point, &count, out.data());
  if (result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("spvReflectEnumerateEntryPointPushConstantBlocks failed ({})",
                ReflectResultName(result));
    return false;
  }
  return true;
}

auto EnumerateEntryPointInputVariables(const SpvReflectShaderModule &module,
                                       const char *entry_point,
                                       std::vector<SpvReflectInterfaceVariable *> &out) -> bool {
  std::uint32_t count = 0;
  SpvReflectResult result =
      spvReflectEnumerateEntryPointInputVariables(&module, entry_point, &count, nullptr);
  if (result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("spvReflectEnumerateEntryPointInputVariables failed ({})",
                ReflectResultName(result));
    return false;
  }
  out.resize(count);
  if (count == 0) {
    return true;
  }
  result = spvReflectEnumerateEntryPointInputVariables(&module, entry_point, &count, out.data());
  if (result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("spvReflectEnumerateEntryPointInputVariables failed ({})",
                ReflectResultName(result));
    return false;
  }
  return true;
}

auto EnumerateSpecializationConstants(const SpvReflectShaderModule &module,
                                      std::vector<SpvReflectSpecializationConstant *> &out)
    -> bool {
  std::uint32_t count = 0;
  SpvReflectResult result = spvReflectEnumerateSpecializationConstants(&module, &count, nullptr);
  if (result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("spvReflectEnumerateSpecializationConstants failed ({})",
                ReflectResultName(result));
    return false;
  }
  out.resize(count);
  if (count == 0) {
    return true;
  }
  result = spvReflectEnumerateSpecializationConstants(&module, &count, out.data());
  if (result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("spvReflectEnumerateSpecializationConstants failed ({})",
                ReflectResultName(result));
    return false;
  }
  return true;
}

}  // namespace

struct ShaderReflection::Impl final {
  struct Module {
    SpvReflectShaderModule value{};

    Module() = default;
    Module(const Module &) = delete;
    auto operator=(const Module &) -> Module & = delete;

    Module(Module &&other) noexcept : value(other.value) { other.value = {}; }

    auto operator=(Module &&other) noexcept -> Module & {
      if (this != &other) {
        if (value._internal != nullptr) {
          spvReflectDestroyShaderModule(&value);
        }
        value = other.value;
        other.value = {};
      }
      return *this;
    }

    ~Module() {
      if (value._internal != nullptr) {
        spvReflectDestroyShaderModule(&value);
      }
    }
  };

  std::vector<Module> modules;
  std::vector<ReflectedBinding> bindings;
  std::vector<std::vector<VkDescriptorSetLayoutBinding>> set_bindings;
  std::vector<PushConstantRequirement> push_constant_requirements;
  std::vector<VkPushConstantRange> push_constant_ranges;
  std::vector<ReflectedVertexInput> vertex_inputs;
  std::vector<VkVertexInputBindingDescription> vertex_bindings;
  std::vector<VkVertexInputAttributeDescription> vertex_attributes;
  std::vector<ReflectedSpecializationConstant> specialization_constants;
};

ShaderReflection::ShaderReflection() : impl_(new Impl()) {}

ShaderReflection::~ShaderReflection() { delete impl_; }

ShaderReflection::ShaderReflection(ShaderReflection &&other) noexcept
    : impl_(std::exchange(other.impl_, nullptr)) {}

auto ShaderReflection::operator=(ShaderReflection &&other) noexcept -> ShaderReflection & {
  if (this != &other) {
    delete impl_;
    impl_ = std::exchange(other.impl_, nullptr);
  }
  return *this;
}

auto ShaderReflection::AddStage(VkShaderStageFlagBits stage, std::span<const std::uint32_t> spirv,
                                const char *entry_point) -> bool {
  VKW_ASSERT(!spirv.empty());
  VKW_ASSERT(entry_point != nullptr);
  if (impl_ == nullptr) {
    impl_ = new Impl();
  }

  Impl::Module module;
  const std::size_t byte_size = spirv.size() * sizeof(std::uint32_t);
  const SpvReflectResult create_result =
      spvReflectCreateShaderModule(byte_size, spirv.data(), &module.value);
  if (create_result != SPV_REFLECT_RESULT_SUCCESS) {
    ReportError("SPIR-V reflection failed for stage 0x{:X} ({})", static_cast<unsigned>(stage),
                ReflectResultName(create_result));
    return false;
  }

  const SpvReflectEntryPoint *entry = spvReflectGetEntryPoint(&module.value, entry_point);
  if (entry == nullptr) {
    ReportError("SPIR-V reflection: entry point '{}' not found for stage 0x{:X}", entry_point,
                static_cast<unsigned>(stage));
    return false;
  }
  const auto reflected_stage = static_cast<VkShaderStageFlags>(entry->shader_stage);
  const auto requested_stage = static_cast<VkShaderStageFlags>(stage);
  if ((reflected_stage & requested_stage) == 0) {
    ReportError("SPIR-V reflection: entry point '{}' has stage 0x{:X}, expected 0x{:X}",
                entry_point, static_cast<unsigned>(reflected_stage),
                static_cast<unsigned>(requested_stage));
    return false;
  }

  std::vector<SpvReflectDescriptorBinding *> raw_bindings;
  if (!EnumerateEntryPointBindings(module.value, entry_point, raw_bindings)) {
    return false;
  }

  std::vector<ReflectedBinding> next_bindings = impl_->bindings;
  for (const SpvReflectDescriptorBinding *raw : raw_bindings) {
    if (raw == nullptr) {
      continue;
    }
    if (!IsSupportedDescriptorType(raw->descriptor_type)) {
      ReportError("SPIR-V reflection: unsupported descriptor type {} at set {} binding {}",
                  static_cast<std::uint32_t>(raw->descriptor_type), raw->set, raw->binding);
      return false;
    }
    if (raw->binding == kInvalidBinding || raw->set >= SPV_REFLECT_MAX_DESCRIPTOR_SETS) {
      ReportError("SPIR-V reflection: invalid descriptor binding at set {} binding {}", raw->set,
                  raw->binding);
      return false;
    }

    const ReflectedBinding incoming{
        .set = raw->set,
        .binding = raw->binding,
        .descriptor_type = static_cast<VkDescriptorType>(raw->descriptor_type),
        .descriptor_count = raw->count,
        .stage_flags = requested_stage,
        .name = raw->name,
    };
    const auto existing = std::find_if(
        next_bindings.begin(), next_bindings.end(), [&](const ReflectedBinding &binding) {
          return binding.set == incoming.set && binding.binding == incoming.binding;
        });
    if (existing == next_bindings.end()) {
      next_bindings.push_back(incoming);
      continue;
    }
    if (existing->descriptor_type != incoming.descriptor_type) {
      ReportError(
          "SPIR-V reflection: descriptor set {} binding {} type mismatch across stages "
          "({} vs {})",
          incoming.set, incoming.binding, string_VkDescriptorType(existing->descriptor_type),
          string_VkDescriptorType(incoming.descriptor_type));
      return false;
    }
    existing->stage_flags |= incoming.stage_flags;
    if (existing->descriptor_count != 0 && incoming.descriptor_count != 0) {
      existing->descriptor_count = std::max(existing->descriptor_count, incoming.descriptor_count);
    } else {
      existing->descriptor_count = 0;
    }
    if (existing->name == nullptr) {
      existing->name = incoming.name;
    }
  }
  std::sort(next_bindings.begin(), next_bindings.end(),
            [](const ReflectedBinding &a, const ReflectedBinding &b) {
              return a.set != b.set ? a.set < b.set : a.binding < b.binding;
            });

  std::vector<SpvReflectBlockVariable *> raw_push_constants;
  if (!EnumerateEntryPointPushConstants(module.value, entry_point, raw_push_constants)) {
    return false;
  }

  std::vector<PushConstantRequirement> next_push_requirements = impl_->push_constant_requirements;
  for (const SpvReflectBlockVariable *block : raw_push_constants) {
    if (block == nullptr) {
      continue;
    }
    std::uint32_t min_offset = UINT32_MAX;
    std::uint32_t max_end = 0;
    CollectPushConstantSpan(*block, min_offset, max_end);
    if (min_offset == UINT32_MAX || max_end <= min_offset) {
      continue;
    }
    const std::uint32_t aligned_offset = min_offset & ~3U;
    const std::uint32_t aligned_end =
        static_cast<std::uint32_t>((static_cast<std::uint64_t>(max_end) + 3U) & ~3ULL);
    next_push_requirements.push_back(PushConstantRequirement{
        .stage_flags = requested_stage,
        .offset = aligned_offset,
        .size = aligned_end - aligned_offset,
    });
  }

  std::vector<ReflectedVertexInput> next_vertex_inputs = impl_->vertex_inputs;
  if ((requested_stage & static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_VERTEX_BIT)) != 0) {
    std::vector<SpvReflectInterfaceVariable *> raw_inputs;
    if (!EnumerateEntryPointInputVariables(module.value, entry_point, raw_inputs)) {
      return false;
    }
    for (const SpvReflectInterfaceVariable *raw : raw_inputs) {
      if (raw == nullptr) {
        continue;
      }
      if ((raw->decoration_flags & SPV_REFLECT_DECORATION_BUILT_IN) != 0 || raw->built_in >= 0) {
        continue;
      }
      if (raw->location == kInvalidBinding) {
        ReportError("SPIR-V reflection: vertex input '{}' has no location",
                    raw->name != nullptr ? raw->name : "<unnamed>");
        return false;
      }
      const auto format = static_cast<VkFormat>(raw->format);
      const std::uint32_t byte_size = VertexFormatSize(format);
      if (format == VK_FORMAT_UNDEFINED || byte_size == 0) {
        ReportError(
            "SPIR-V reflection: unsupported vertex input format at location {} for stage "
            "0x{:X}",
            raw->location, static_cast<unsigned>(requested_stage));
        return false;
      }
      const auto existing = std::find_if(
          next_vertex_inputs.begin(), next_vertex_inputs.end(),
          [&](const ReflectedVertexInput &input) { return input.location == raw->location; });
      if (existing != next_vertex_inputs.end()) {
        ReportError("SPIR-V reflection: duplicate vertex input location {}", raw->location);
        return false;
      }
      next_vertex_inputs.push_back(ReflectedVertexInput{
          .location = raw->location,
          .format = format,
          .byte_size = byte_size,
          .name = raw->name,
      });
    }
    std::sort(next_vertex_inputs.begin(), next_vertex_inputs.end(),
              [](const ReflectedVertexInput &a, const ReflectedVertexInput &b) {
                return a.location < b.location;
              });
  }

  std::vector<ReflectedSpecializationConstant> next_specialization_constants =
      impl_->specialization_constants;
  std::vector<SpvReflectSpecializationConstant *> raw_specialization_constants;
  if (!EnumerateSpecializationConstants(module.value, raw_specialization_constants)) {
    return false;
  }
  for (const SpvReflectSpecializationConstant *raw : raw_specialization_constants) {
    if (raw == nullptr) {
      continue;
    }
    if (raw->type_description == nullptr || raw->default_value == nullptr
        || raw->default_value_size == 0) {
      ReportError("SPIR-V reflection: unsupported specialization constant '{}'",
                  raw->name != nullptr ? raw->name : "<unnamed>");
      return false;
    }
    SpecializationConstantType type = SpecializationConstantType::Bool;
    const SpvReflectTypeFlags type_flags = raw->type_description->type_flags;
    if ((type_flags & SPV_REFLECT_TYPE_FLAG_BOOL) != 0) {
      type = SpecializationConstantType::Bool;
    } else if ((type_flags & SPV_REFLECT_TYPE_FLAG_FLOAT) != 0) {
      type = SpecializationConstantType::Float;
    } else if ((type_flags & SPV_REFLECT_TYPE_FLAG_INT) != 0) {
      type = raw->type_description->traits.numeric.scalar.signedness != 0
                 ? SpecializationConstantType::Int
                 : SpecializationConstantType::Uint;
    } else {
      ReportError("SPIR-V reflection: unsupported specialization constant type for '{}'",
                  raw->name != nullptr ? raw->name : "<unnamed>");
      return false;
    }
    const auto duplicate =
        std::find_if(next_specialization_constants.begin(), next_specialization_constants.end(),
                     [&](const ReflectedSpecializationConstant &constant) {
                       return constant.constant_id == raw->constant_id
                              && (constant.stage_flags & requested_stage) != 0;
                     });
    if (duplicate != next_specialization_constants.end()) {
      ReportError("SPIR-V reflection: duplicate specialization constant ID {} for stage 0x{:X}",
                  raw->constant_id, static_cast<unsigned>(requested_stage));
      return false;
    }
    next_specialization_constants.push_back(ReflectedSpecializationConstant{
        .constant_id = raw->constant_id,
        .data_size = raw->default_value_size,
        .type = type,
        .stage_flags = requested_stage,
        .name = raw->name,
        .default_value = raw->default_value,
    });
  }
  std::sort(next_specialization_constants.begin(), next_specialization_constants.end(),
            [](const ReflectedSpecializationConstant &a, const ReflectedSpecializationConstant &b) {
              return a.stage_flags != b.stage_flags ? a.stage_flags < b.stage_flags
                                                    : a.constant_id < b.constant_id;
            });

  std::vector<VkVertexInputBindingDescription> next_vertex_bindings;
  std::vector<VkVertexInputAttributeDescription> next_vertex_attributes;
  BuildPackedVertexInput(next_vertex_inputs, next_vertex_bindings, next_vertex_attributes);

  std::vector<std::vector<VkDescriptorSetLayoutBinding>> next_set_bindings =
      BuildSetBindings(next_bindings);
  std::vector<VkPushConstantRange> next_push_ranges =
      BuildPushConstantRanges(next_push_requirements);

  impl_->bindings = std::move(next_bindings);
  impl_->set_bindings = std::move(next_set_bindings);
  impl_->push_constant_requirements = std::move(next_push_requirements);
  impl_->push_constant_ranges = std::move(next_push_ranges);
  impl_->vertex_inputs = std::move(next_vertex_inputs);
  impl_->vertex_bindings = std::move(next_vertex_bindings);
  impl_->vertex_attributes = std::move(next_vertex_attributes);
  impl_->specialization_constants = std::move(next_specialization_constants);
  impl_->modules.push_back(std::move(module));
  return true;
}

void ShaderReflection::Reset() {
  if (impl_ == nullptr) {
    return;
  }
  impl_->bindings.clear();
  impl_->set_bindings.clear();
  impl_->push_constant_requirements.clear();
  impl_->push_constant_ranges.clear();
  impl_->vertex_inputs.clear();
  impl_->vertex_bindings.clear();
  impl_->vertex_attributes.clear();
  impl_->specialization_constants.clear();
  impl_->modules.clear();
}

auto ShaderReflection::Bindings() const -> std::span<const ReflectedBinding> {
  return impl_ != nullptr ? std::span<const ReflectedBinding>(impl_->bindings)
                          : std::span<const ReflectedBinding>{};
}

auto ShaderReflection::DescriptorSetCount() const -> std::uint32_t {
  return impl_ != nullptr ? static_cast<std::uint32_t>(impl_->set_bindings.size()) : 0;
}

auto ShaderReflection::DescriptorSetBindings(std::uint32_t set) const
    -> std::span<const VkDescriptorSetLayoutBinding> {
  if (impl_ == nullptr || set >= impl_->set_bindings.size()) {
    return {};
  }
  return impl_->set_bindings[set];
}

auto ShaderReflection::PushConstantRanges() const -> std::span<const VkPushConstantRange> {
  return impl_ != nullptr ? std::span<const VkPushConstantRange>(impl_->push_constant_ranges)
                          : std::span<const VkPushConstantRange>{};
}

auto ShaderReflection::VertexInputs() const -> std::span<const ReflectedVertexInput> {
  return impl_ != nullptr ? std::span<const ReflectedVertexInput>(impl_->vertex_inputs)
                          : std::span<const ReflectedVertexInput>{};
}

auto ShaderReflection::VertexInputBindings() const
    -> std::span<const VkVertexInputBindingDescription> {
  return impl_ != nullptr ? std::span<const VkVertexInputBindingDescription>(impl_->vertex_bindings)
                          : std::span<const VkVertexInputBindingDescription>{};
}

auto ShaderReflection::VertexInputAttributes() const
    -> std::span<const VkVertexInputAttributeDescription> {
  return impl_ != nullptr
             ? std::span<const VkVertexInputAttributeDescription>(impl_->vertex_attributes)
             : std::span<const VkVertexInputAttributeDescription>{};
}

auto ShaderReflection::ValidateVertexInput(
    std::span<const VkVertexInputBindingDescription> bindings,
    std::span<const VkVertexInputAttributeDescription> attributes) const -> bool {
  if (impl_ == nullptr) {
    return true;
  }
  for (const ReflectedVertexInput &required : impl_->vertex_inputs) {
    const VkVertexInputAttributeDescription *attribute = nullptr;
    for (const VkVertexInputAttributeDescription &candidate : attributes) {
      if (candidate.location == required.location) {
        attribute = &candidate;
        break;
      }
    }
    if (attribute == nullptr) {
      ReportError("shader reflection: vertex input location {} ({}) is missing from attributes",
                  required.location, string_VkFormat(required.format));
      return false;
    }
    if (attribute->format != required.format) {
      ReportError(
          "shader reflection: vertex input location {} format mismatch (shader {}, layout {})",
          required.location, string_VkFormat(required.format), string_VkFormat(attribute->format));
      return false;
    }
    const VkVertexInputBindingDescription *binding = nullptr;
    for (const VkVertexInputBindingDescription &candidate : bindings) {
      if (candidate.binding == attribute->binding) {
        binding = &candidate;
        break;
      }
    }
    if (binding == nullptr) {
      ReportError("shader reflection: vertex input location {} references missing binding {}",
                  required.location, attribute->binding);
      return false;
    }
    if (binding->stride == 0) {
      ReportError("shader reflection: vertex binding {} has zero stride", binding->binding);
      return false;
    }
    const std::uint64_t attribute_end =
        static_cast<std::uint64_t>(attribute->offset) + required.byte_size;
    if (attribute_end > binding->stride) {
      ReportError(
          "shader reflection: vertex input location {} range [offset={}, size={}) exceeds "
          "binding {} stride {}",
          required.location, attribute->offset, required.byte_size, binding->binding,
          binding->stride);
      return false;
    }
  }
  return true;
}

auto ShaderReflection::SpecializationConstants() const
    -> std::span<const ReflectedSpecializationConstant> {
  return impl_ != nullptr
             ? std::span<const ReflectedSpecializationConstant>(impl_->specialization_constants)
             : std::span<const ReflectedSpecializationConstant>{};
}

auto ShaderReflection::SpecializationConstants(VkShaderStageFlagBits stage) const
    -> std::span<const ReflectedSpecializationConstant> {
  if (impl_ == nullptr) {
    return {};
  }
  const auto stage_flags = static_cast<VkShaderStageFlags>(stage);
  const auto begin = std::lower_bound(
      impl_->specialization_constants.begin(), impl_->specialization_constants.end(), stage_flags,
      [](const ReflectedSpecializationConstant &constant, VkShaderStageFlags value) {
        return constant.stage_flags < value;
      });
  const auto end = std::upper_bound(
      begin, impl_->specialization_constants.end(), stage_flags,
      [](VkShaderStageFlags value, const ReflectedSpecializationConstant &constant) {
        return value < constant.stage_flags;
      });
  return std::span<const ReflectedSpecializationConstant>(begin, end);
}

auto ShaderReflection::ValidateSpecialization(VkShaderStageFlagBits stage,
                                              const VkSpecializationInfo *specialization) const
    -> bool {
  if (specialization == nullptr) {
    return true;
  }
  if (specialization->mapEntryCount > 0 && specialization->pMapEntries == nullptr) {
    ReportError("shader reflection: specialization info has entries but no map entries");
    return false;
  }
  if (specialization->dataSize > 0 && specialization->pData == nullptr) {
    ReportError("shader reflection: specialization info has dataSize but no data pointer");
    return false;
  }
  const std::span<const VkSpecializationMapEntry> entries =
      specialization->mapEntryCount == 0
          ? std::span<const VkSpecializationMapEntry>{}
          : std::span<const VkSpecializationMapEntry>(specialization->pMapEntries,
                                                      specialization->mapEntryCount);
  const std::span<const std::byte> data =
      specialization->dataSize == 0
          ? std::span<const std::byte>{}
          : std::span<const std::byte>(static_cast<const std::byte *>(specialization->pData),
                                       specialization->dataSize);
  return ValidateSpecialization(stage, entries, data);
}

auto ShaderReflection::ValidateSpecialization(VkShaderStageFlagBits stage,
                                              std::span<const VkSpecializationMapEntry> entries,
                                              std::span<const std::byte> data) const -> bool {
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const VkSpecializationMapEntry &entry = entries[i];
    for (std::size_t j = 0; j < i; ++j) {
      if (entries[j].constantID == entry.constantID) {
        ReportError("shader reflection: duplicate specialization constant ID {} for stage 0x{:X}",
                    entry.constantID, static_cast<unsigned>(stage));
        return false;
      }
    }
    const std::uint64_t entry_end = static_cast<std::uint64_t>(entry.offset) + entry.size;
    if (entry_end > data.size()) {
      ReportError(
          "shader reflection: specialization constant {} range [offset={}, size={}) exceeds "
          "data size {}",
          entry.constantID, entry.offset, entry.size, data.size());
      return false;
    }
    const ReflectedSpecializationConstant *found = nullptr;
    if (impl_ != nullptr) {
      const auto stage_flags = static_cast<VkShaderStageFlags>(stage);
      for (const ReflectedSpecializationConstant &constant : impl_->specialization_constants) {
        if (constant.constant_id == entry.constantID && (constant.stage_flags & stage_flags) != 0) {
          found = &constant;
          break;
        }
      }
    }
    if (found == nullptr) {
      ReportError("shader reflection: stage 0x{:X} has no specialization constant {}",
                  static_cast<unsigned>(stage), entry.constantID);
      return false;
    }
    if (entry.size != found->data_size) {
      ReportError(
          "shader reflection: specialization constant {} size mismatch (layout {}, shader {})",
          entry.constantID, entry.size, found->data_size);
      return false;
    }
  }
  return true;
}

auto ShaderReflection::InitDescriptorSetLayout(
    VkDevice device, std::uint32_t set, DescriptorSetLayout &out,
    VkDescriptorSetLayoutCreateFlags flags,
    std::span<const VkDescriptorBindingFlags> binding_flags) const -> VkResult {
  VKW_ASSERT(device != VK_NULL_HANDLE);
  const std::span<const VkDescriptorSetLayoutBinding> reflected = DescriptorSetBindings(set);
  std::vector<VkDescriptorSetLayoutBinding> bindings(reflected.begin(), reflected.end());
  for (const VkDescriptorSetLayoutBinding &binding : bindings) {
    if (binding.descriptorCount == 0) {
      ReportError(
          "shader reflection: set {} binding {} is a runtime-sized descriptor array; specify "
          "descriptorCount explicitly",
          set, binding.binding);
      out.Reset();
      return VK_ERROR_INITIALIZATION_FAILED;
    }
  }
  return out.Init(device, bindings, flags, binding_flags);
}

auto ShaderReflection::InitDescriptorSetLayouts(VkDevice device,
                                                std::vector<DescriptorSetLayout> &out_layouts,
                                                VkDescriptorSetLayoutCreateFlags flags) const
    -> VkResult {
  VKW_ASSERT(device != VK_NULL_HANDLE);
  out_layouts.clear();
  out_layouts.resize(DescriptorSetCount());
  for (std::uint32_t set = 0; set < static_cast<std::uint32_t>(out_layouts.size()); ++set) {
    if (const VkResult result = InitDescriptorSetLayout(device, set, out_layouts[set], flags);
        result != VK_SUCCESS) {
      out_layouts.clear();
      return result;
    }
  }
  return VK_SUCCESS;
}

auto ShaderReflection::InitPipelineLayout(VkDevice device,
                                          std::span<const DescriptorSetLayout> set_layouts,
                                          PipelineLayout &out) const -> VkResult {
  VKW_ASSERT(device != VK_NULL_HANDLE);
  std::vector<VkDescriptorSetLayout> handles;
  handles.reserve(set_layouts.size());
  for (const DescriptorSetLayout &layout : set_layouts) {
    VKW_ASSERT(layout.Handle() != VK_NULL_HANDLE);
    handles.push_back(layout.Handle());
  }
  return out.Init(device, handles, PushConstantRanges());
}

auto ShaderReflection::ValidateDescriptorSetBindings(
    std::uint32_t set, std::span<const VkDescriptorSetLayoutBinding> bindings) const -> bool {
  if (impl_ == nullptr) {
    return true;
  }
  for (const ReflectedBinding &required : impl_->bindings) {
    if (required.set != set) {
      continue;
    }
    const VkDescriptorSetLayoutBinding *found = nullptr;
    for (const VkDescriptorSetLayoutBinding &binding : bindings) {
      if (binding.binding == required.binding) {
        found = &binding;
        break;
      }
    }
    if (found == nullptr) {
      ReportError("shader reflection: descriptor set {} binding {} ({}) is missing from layout",
                  set, required.binding, string_VkDescriptorType(required.descriptor_type));
      return false;
    }
    if (found->descriptorType != required.descriptor_type) {
      ReportError(
          "shader reflection: descriptor set {} binding {} type mismatch (shader {}, layout {})",
          set, required.binding, string_VkDescriptorType(required.descriptor_type),
          string_VkDescriptorType(found->descriptorType));
      return false;
    }
    if (required.descriptor_count == 0) {
      if (found->descriptorCount == 0) {
        ReportError(
            "shader reflection: descriptor set {} binding {} has descriptorCount 0 in layout", set,
            required.binding);
        return false;
      }
    } else if (found->descriptorCount < required.descriptor_count) {
      ReportError(
          "shader reflection: descriptor set {} binding {} descriptorCount {} is smaller than "
          "shader array size {}",
          set, required.binding, found->descriptorCount, required.descriptor_count);
      return false;
    }
    if ((found->stageFlags & required.stage_flags) != required.stage_flags) {
      ReportError(
          "shader reflection: descriptor set {} binding {} stageFlags 0x{:X} do not include "
          "required stages 0x{:X}",
          set, required.binding, static_cast<unsigned>(found->stageFlags),
          static_cast<unsigned>(required.stage_flags));
      return false;
    }
  }
  return true;
}

auto ShaderReflection::ValidatePushConstantRanges(std::span<const VkPushConstantRange> ranges) const
    -> bool {
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    const VkPushConstantRange &range = ranges[i];
    if (range.stageFlags == 0 || range.size == 0 || (range.offset % 4) != 0
        || (range.size % 4) != 0) {
      ReportError(
          "shader reflection: invalid push constant range (stages=0x{:X}, offset={}, "
          "size={})",
          static_cast<unsigned>(range.stageFlags), range.offset, range.size);
      return false;
    }
    for (std::size_t j = i + 1; j < ranges.size(); ++j) {
      if ((range.stageFlags & ranges[j].stageFlags) != 0) {
        ReportError("shader reflection: push constant ranges overlap stage flags 0x{:X}",
                    static_cast<unsigned>(range.stageFlags & ranges[j].stageFlags));
        return false;
      }
    }
  }
  if (impl_ == nullptr) {
    return true;
  }
  for (const PushConstantRequirement &required : impl_->push_constant_requirements) {
    const std::uint64_t required_end = static_cast<std::uint64_t>(required.offset) + required.size;
    bool covered = false;
    for (const VkPushConstantRange &range : ranges) {
      if ((range.stageFlags & required.stage_flags) == 0) {
        continue;
      }
      const std::uint64_t range_end = static_cast<std::uint64_t>(range.offset) + range.size;
      if (range.offset <= required.offset && range_end >= required_end) {
        covered = true;
        break;
      }
    }
    if (!covered) {
      ReportError(
          "shader reflection: push constant range [offset={}, size={}) for stage 0x{:X} is not "
          "covered by layout ranges",
          required.offset, required.size, static_cast<unsigned>(required.stage_flags));
      return false;
    }
  }
  return true;
}

auto ShaderReflection::Validate(std::span<const DescriptorSetLayout> set_layouts,
                                std::span<const VkPushConstantRange> push_constant_ranges) const
    -> bool {
  if (impl_ == nullptr) {
    return true;
  }
  for (std::uint32_t set = 0; set < static_cast<std::uint32_t>(impl_->set_bindings.size()); ++set) {
    if (set >= set_layouts.size()) {
      ReportError(
          "shader reflection: layout provides {} descriptor set layouts, but shader reflection "
          "requires descriptor set {}",
          set_layouts.size(), set);
      return false;
    }
    if (!ValidateDescriptorSetBindings(set, set_layouts[set].Bindings())) {
      return false;
    }
  }
  return ValidatePushConstantRanges(push_constant_ranges);
}

auto ShaderReflection::Validate(std::span<const DescriptorSetLayout> set_layouts,
                                const PipelineLayout &pipeline_layout) const -> bool {
  return Validate(set_layouts, pipeline_layout.PushConstantRanges());
}

}  // namespace vkw

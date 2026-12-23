#include "vkw/Pipeline.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include "vkw/Assert.hpp"
#include "vkw/Common.hpp"
#include "vkw/DebugUtils.hpp"
#include "vkw/Device.hpp"

namespace vkw {
namespace {

void BuildSpirvStageInfos(std::span<const ShaderStage> stages,
                          std::vector<VkShaderModuleCreateInfo> &module_infos,
                          std::vector<VkPipelineShaderStageCreateInfo> &stage_infos) {
  module_infos.clear();
  stage_infos.clear();
  module_infos.reserve(stages.size());
  stage_infos.reserve(stages.size());
  for (const ShaderStage &stage : stages) {
    VKW_ASSERT(stage.entry_point != nullptr);
    VKW_ASSERT(!stage.spirv.empty());
    module_infos.push_back(VkShaderModuleCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = stage.spirv.size_bytes(),
        .pCode = stage.spirv.data(),
    });
  }
  for (std::size_t i = 0; i < stages.size(); ++i) {
    const ShaderStage &stage = stages[i];
    stage_infos.push_back(VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = &module_infos[i],
        .stage = stage.stage,
        .module = VK_NULL_HANDLE,
        .pName = stage.entry_point,
        .pSpecializationInfo = stage.specialization,
    });
  }
}

void BuildIdentifierStageInfos(
    std::span<const ShaderStage> stages,
    std::vector<VkPipelineShaderStageModuleIdentifierCreateInfoEXT> &identifier_infos,
    std::vector<VkPipelineShaderStageCreateInfo> &stage_infos) {
  identifier_infos.clear();
  stage_infos.clear();
  identifier_infos.reserve(stages.size());
  stage_infos.reserve(stages.size());
  for (const ShaderStage &stage : stages) {
    VKW_ASSERT(stage.entry_point != nullptr);
    VKW_ASSERT(!stage.spirv.empty());
    VKW_ASSERT(!stage.identifier.Empty());
    VKW_ASSERT(stage.identifier.size <= stage.identifier.bytes.size());
    identifier_infos.push_back(VkPipelineShaderStageModuleIdentifierCreateInfoEXT{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT,
        .identifierSize = stage.identifier.size,
        .pIdentifier = stage.identifier.bytes.data(),
    });
  }
  for (std::size_t i = 0; i < stages.size(); ++i) {
    const ShaderStage &stage = stages[i];
    stage_infos.push_back(VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = &identifier_infos[i],
        .stage = stage.stage,
        .module = VK_NULL_HANDLE,
        .pName = stage.entry_point,
        .pSpecializationInfo = stage.specialization,
    });
  }
}

}  // namespace

auto ShaderModuleIdentifier::operator==(const ShaderModuleIdentifier &other) const -> bool {
  if (size != other.size || size > bytes.size()) {
    return false;
  }
  for (std::uint32_t i = 0; i < size; ++i) {
    if (bytes[i] != other.bytes[i]) {
      return false;
    }
  }
  return true;
}

auto GetShaderModuleIdentifier(const Device &dev, std::span<const std::uint32_t> spirv)
    -> ShaderModuleIdentifier {
  VKW_ASSERT(!spirv.empty());
  if (!dev.ShaderModuleIdentifierSupported()) {
    return {};
  }
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(dev->vkGetShaderModuleCreateInfoIdentifierEXT != nullptr);
  const VkShaderModuleCreateInfo create_info{
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spirv.size_bytes(),
      .pCode = spirv.data(),
  };
  VkShaderModuleIdentifierEXT raw_identifier{
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT,
  };
  dev->vkGetShaderModuleCreateInfoIdentifierEXT(dev.Handle(), &create_info, &raw_identifier);
  VKW_ASSERT(raw_identifier.identifierSize > 0
             && raw_identifier.identifierSize <= VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT);
  ShaderModuleIdentifier identifier;
  identifier.size = raw_identifier.identifierSize;
  std::copy_n(raw_identifier.identifier, identifier.size, identifier.bytes.begin());
  return identifier;
}

auto PipelineLayout::Init(const Device &dev, std::span<const VkDescriptorSetLayout> set_layouts,
                          std::span<const VkPushConstantRange> push_constant_ranges) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  Reset();
  const VkPipelineLayoutCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = static_cast<std::uint32_t>(set_layouts.size()),
      .pSetLayouts = set_layouts.data(),
      .pushConstantRangeCount = static_cast<std::uint32_t>(push_constant_ranges.size()),
      .pPushConstantRanges = push_constant_ranges.data(),
  };
  VKW_ASSERT(dev->vkCreatePipelineLayout(dev.Handle(), &info, nullptr, &layout_) == VK_SUCCESS);
  dev_ = &dev;
  push_constant_ranges_.assign(push_constant_ranges.begin(), push_constant_ranges.end());
  return VK_SUCCESS;
}

auto PipelineLayout::Init(const Device &dev, std::span<const VkDescriptorSetLayout> set_layouts,
                          VkShaderStageFlags push_stages, std::uint32_t push_size) -> VkResult {
  if (push_size == 0) {
    return Init(dev, set_layouts, std::span<const VkPushConstantRange>{});
  }
  const std::array<VkPushConstantRange, 1> ranges = {VkPushConstantRange{
      .stageFlags = push_stages,
      .offset = 0,
      .size = push_size,
  }};
  return Init(dev, set_layouts, ranges);
}

void PipelineLayout::Reset() {
  if (dev_ != nullptr && layout_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkDestroyPipelineLayout(dev_->Handle(), layout_, nullptr);
  }
  dev_ = nullptr;
  layout_ = VK_NULL_HANDLE;
  push_constant_ranges_.clear();
}

GraphicsPipelineBuilder::GraphicsPipelineBuilder(VkPipelineLayout layout,
                                                 std::span<const ShaderStage> stages)
    : layout_(layout), stages_(stages.begin(), stages.end()) {}

GraphicsPipelineBuilder::GraphicsPipelineBuilder(VkPipelineLayout layout,
                                                 std::span<const std::uint32_t> vert_spirv,
                                                 std::span<const std::uint32_t> frag_spirv)
    : layout_(layout) {
  stages_.push_back(ShaderStage{.stage = VK_SHADER_STAGE_VERTEX_BIT, .spirv = vert_spirv});
  stages_.push_back(ShaderStage{.stage = VK_SHADER_STAGE_FRAGMENT_BIT, .spirv = frag_spirv});
}

auto GraphicsPipelineBuilder::Build(const Device &dev, GraphicsPipeline &out,
                                    VkPipelineCache cache) const -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(layout_ != VK_NULL_HANDLE);
  VKW_ASSERT(!stages_.empty());
  out.Reset();

  const bool dynamic_vertex_input = dynamic_vertex_input_;
  if (dynamic_vertex_input && !dev.VertexInputDynamicStateSupported()) {
    ReportError(dev, "dynamic vertex input requires VK_EXT_vertex_input_dynamic_state");
    return VK_ERROR_FEATURE_NOT_PRESENT;
  }

  // Maintenance5 (Vulkan 1.4 core): VkShaderModuleCreateInfo can be chained
  // directly into VkPipelineShaderStageCreateInfo::pNext, so no intermediate
  // VkShaderModule object needs to be created or destroyed.
  const bool try_identifiers =
      dev.ShaderModuleIdentifierSupported()
      && std::all_of(stages_.begin(), stages_.end(),
                     [](const ShaderStage &stage) -> bool { return !stage.identifier.Empty(); });
  std::vector<VkShaderModuleCreateInfo> module_infos;
  std::vector<VkPipelineShaderStageCreateInfo> stage_infos;
  BuildSpirvStageInfos(stages_, module_infos, stage_infos);
  std::vector<VkPipelineShaderStageModuleIdentifierCreateInfoEXT> identifier_infos;
  std::vector<VkPipelineShaderStageCreateInfo> identifier_stage_infos;
  if (try_identifiers) {
    BuildIdentifierStageInfos(stages_, identifier_infos, identifier_stage_infos);
  }

  const VkPipelineVertexInputStateCreateInfo vertex_input{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount =
          dynamic_vertex_input ? 0 : static_cast<std::uint32_t>(vertex_bindings_.size()),
      .pVertexBindingDescriptions = dynamic_vertex_input ? nullptr : vertex_bindings_.data(),
      .vertexAttributeDescriptionCount =
          dynamic_vertex_input ? 0 : static_cast<std::uint32_t>(vertex_attributes_.size()),
      .pVertexAttributeDescriptions = dynamic_vertex_input ? nullptr : vertex_attributes_.data(),
  };
  const VkPipelineInputAssemblyStateCreateInfo input_assembly{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = topology_,
      .primitiveRestartEnable = primitive_restart_ ? VK_TRUE : VK_FALSE,
  };

  const auto has_extra_dynamic_state = [this](VkDynamicState state) -> bool {
    return std::find(extra_dynamic_states_.begin(), extra_dynamic_states_.end(), state)
           != extra_dynamic_states_.end();
  };
  for (const VkDynamicState state : extra_dynamic_states_) {
    VKW_ASSERT(state != VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
  }
  const bool viewport_with_count = has_extra_dynamic_state(VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT);
  const bool scissor_with_count = has_extra_dynamic_state(VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT);
  VKW_ASSERT(!(viewport_with_count && has_extra_dynamic_state(VK_DYNAMIC_STATE_VIEWPORT)));
  VKW_ASSERT(!(scissor_with_count && has_extra_dynamic_state(VK_DYNAMIC_STATE_SCISSOR)));

  std::vector<VkDynamicState> dynamic_states;
  dynamic_states.reserve(extra_dynamic_states_.size() + 2);
  const auto add_dynamic_state = [&dynamic_states](VkDynamicState state) {
    if (std::find(dynamic_states.begin(), dynamic_states.end(), state) == dynamic_states.end()) {
      dynamic_states.push_back(state);
    }
  };
  add_dynamic_state(viewport_with_count ? VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT
                                        : VK_DYNAMIC_STATE_VIEWPORT);
  add_dynamic_state(scissor_with_count ? VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT
                                       : VK_DYNAMIC_STATE_SCISSOR);
  if (dynamic_vertex_input) {
    add_dynamic_state(VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
  }
  for (const VkDynamicState state : extra_dynamic_states_) {
    add_dynamic_state(state);
  }
  const VkPipelineDynamicStateCreateInfo dynamic_state{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = static_cast<std::uint32_t>(dynamic_states.size()),
      .pDynamicStates = dynamic_states.data(),
  };
  const VkPipelineViewportStateCreateInfo viewport_state{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = viewport_with_count ? 0U : 1U,
      .scissorCount = scissor_with_count ? 0U : 1U,
  };
  const VkPipelineRasterizationStateCreateInfo rasterization{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .depthClampEnable = VK_FALSE,
      .rasterizerDiscardEnable = VK_FALSE,
      .polygonMode = polygon_mode_,
      .cullMode = cull_mode_,
      .frontFace = front_face_,
      .depthBiasEnable = VK_FALSE,
      .lineWidth = 1.0F,
  };
  const VkPipelineMultisampleStateCreateInfo multisample{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples_,
      .sampleShadingEnable = VK_FALSE,
      .minSampleShading = 0.0F,
      .pSampleMask = nullptr,
      .alphaToCoverageEnable = VK_FALSE,
      .alphaToOneEnable = VK_FALSE,
  };
  const VkPipelineDepthStencilStateCreateInfo depth_stencil{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = depth_test_ ? VK_TRUE : VK_FALSE,
      .depthWriteEnable = depth_write_ ? VK_TRUE : VK_FALSE,
      .depthCompareOp = depth_op_,
      .depthBoundsTestEnable = depth_bounds_test_ ? VK_TRUE : VK_FALSE,
      .stencilTestEnable = stencil_test_ ? VK_TRUE : VK_FALSE,
      .front = front_,
      .back = back_,
      .minDepthBounds = min_depth_bounds_,
      .maxDepthBounds = max_depth_bounds_,
  };

  std::vector<VkPipelineColorBlendAttachmentState> default_blend_attachments;
  const std::vector<VkPipelineColorBlendAttachmentState> *blend_attachments = &blend_attachments_;
  if (blend_attachments_.empty()) {
    VkPipelineColorBlendAttachmentState attachment{};
    attachment.blendEnable = alpha_blend_ ? VK_TRUE : VK_FALSE;
    attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    attachment.colorBlendOp = VK_BLEND_OP_ADD;
    attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    attachment.alphaBlendOp = VK_BLEND_OP_ADD;
    attachment.colorWriteMask = static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_R_BIT)
                                | static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_G_BIT)
                                | static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_B_BIT)
                                | static_cast<VkColorComponentFlags>(VK_COLOR_COMPONENT_A_BIT);
    default_blend_attachments.assign(color_formats_.size(), attachment);
    blend_attachments = &default_blend_attachments;
  }
  const VkPipelineColorBlendStateCreateInfo color_blend{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .logicOpEnable = logic_op_enable_ ? VK_TRUE : VK_FALSE,
      .logicOp = logic_op_,
      .attachmentCount = static_cast<std::uint32_t>(blend_attachments->size()),
      .pAttachments = blend_attachments->empty() ? nullptr : blend_attachments->data(),
      .blendConstants = {blend_constants_[0], blend_constants_[1], blend_constants_[2],
                         blend_constants_[3]},
  };

  const VkPipelineRenderingCreateInfo rendering_info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = static_cast<std::uint32_t>(color_formats_.size()),
      .pColorAttachmentFormats = color_formats_.data(),
      .depthAttachmentFormat = depth_format_,
      .stencilAttachmentFormat = stencil_format_,
  };
  VkGraphicsPipelineCreateInfo pipeline_info{
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering_info,
      .flags = flags_,
      .stageCount = static_cast<std::uint32_t>(stage_infos.size()),
      .pStages = stage_infos.data(),
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &input_assembly,
      .pTessellationState = nullptr,
      .pViewportState = &viewport_state,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pDepthStencilState = &depth_stencil,
      .pColorBlendState = &color_blend,
      .pDynamicState = &dynamic_state,
      .layout = layout_,
      .renderPass = VK_NULL_HANDLE,
      .subpass = 0,
  };
  const auto create_pipeline =
      [&](VkPipelineCreateFlags flags,
          std::span<const VkPipelineShaderStageCreateInfo> stages) -> VkResult {
    pipeline_info.flags = flags;
    pipeline_info.stageCount = static_cast<std::uint32_t>(stages.size());
    pipeline_info.pStages = stages.data();
    out.pipeline_ = VK_NULL_HANDLE;
    return dev->vkCreateGraphicsPipelines(dev.Handle(), cache, 1, &pipeline_info, nullptr,
                                          &out.pipeline_);
  };
  VkResult result = VK_SUCCESS;
  if (try_identifiers) {
    result = create_pipeline(flags_ | VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
                             identifier_stage_infos);
    if (result == VK_PIPELINE_COMPILE_REQUIRED) {
      result = create_pipeline(flags_, stage_infos);
    }
  } else {
    result = create_pipeline(flags_, stage_infos);
  }
  if (result != VK_SUCCESS) {
    out.pipeline_ = VK_NULL_HANDLE;
    ReportError(dev, "vkCreateGraphicsPipelines failed ({})", VkResultName(result));
    return result;
  }
  out.dev_ = &dev;
  out.layout_ = layout_;
  out.dynamic_vertex_input_ = dynamic_vertex_input;
  return VK_SUCCESS;
}

void GraphicsPipeline::Reset() {
  if (dev_ != nullptr && pipeline_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkDestroyPipeline(dev_->Handle(), pipeline_, nullptr);
  }
  dev_ = nullptr;
  pipeline_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
  dynamic_vertex_input_ = false;
}

auto ComputePipeline::Init(const Device &dev, VkPipelineLayout layout,
                           std::span<const std::uint32_t> spirv, const char *entry_point,
                           const VkSpecializationInfo *specialization, VkPipelineCache cache,
                           VkPipelineCreateFlags flags) -> VkResult {
  return InitImpl(dev, layout, spirv, {}, false, entry_point, specialization, cache, flags);
}

auto ComputePipeline::Init(const Device &dev, VkPipelineLayout layout,
                           std::span<const std::uint32_t> spirv, ShaderModuleIdentifier identifier,
                           const char *entry_point, const VkSpecializationInfo *specialization,
                           VkPipelineCache cache, VkPipelineCreateFlags flags) -> VkResult {
  return InitImpl(dev, layout, spirv, identifier,
                  dev.ShaderModuleIdentifierSupported() && !identifier.Empty(), entry_point,
                  specialization, cache, flags);
}

auto ComputePipeline::InitImpl(const Device &dev, VkPipelineLayout layout,
                               std::span<const std::uint32_t> spirv,
                               ShaderModuleIdentifier identifier, bool try_identifier,
                               const char *entry_point, const VkSpecializationInfo *specialization,
                               VkPipelineCache cache, VkPipelineCreateFlags flags) -> VkResult {
  Reset();
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(layout != VK_NULL_HANDLE);
  VKW_ASSERT(entry_point != nullptr);
  VKW_ASSERT(!spirv.empty());
  const ShaderStage stage{
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .spirv = spirv,
      .entry_point = entry_point,
      .specialization = specialization,
      .identifier = identifier,
  };
  const std::array<ShaderStage, 1> stages = {stage};
  std::vector<VkShaderModuleCreateInfo> module_infos;
  std::vector<VkPipelineShaderStageCreateInfo> stage_infos;
  BuildSpirvStageInfos(stages, module_infos, stage_infos);
  std::vector<VkPipelineShaderStageModuleIdentifierCreateInfoEXT> identifier_infos;
  std::vector<VkPipelineShaderStageCreateInfo> identifier_stage_infos;
  if (try_identifier) {
    BuildIdentifierStageInfos(stages, identifier_infos, identifier_stage_infos);
  }
  const auto create_pipeline =
      [&](VkPipelineCreateFlags create_flags,
          std::span<const VkPipelineShaderStageCreateInfo> stages_view) -> VkResult {
    const VkComputePipelineCreateInfo pipeline_info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = create_flags,
        .stage = stages_view[0],
        .layout = layout,
    };
    pipeline_ = VK_NULL_HANDLE;
    return dev->vkCreateComputePipelines(dev.Handle(), cache, 1, &pipeline_info, nullptr,
                                         &pipeline_);
  };
  VkResult result = VK_SUCCESS;
  if (try_identifier) {
    result = create_pipeline(flags | VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
                             identifier_stage_infos);
    if (result == VK_PIPELINE_COMPILE_REQUIRED) {
      result = create_pipeline(flags, stage_infos);
    }
  } else {
    result = create_pipeline(flags, stage_infos);
  }
  if (result != VK_SUCCESS) {
    pipeline_ = VK_NULL_HANDLE;
    ReportError(dev, "vkCreateComputePipelines failed ({})", VkResultName(result));
    return result;
  }
  dev_ = &dev;
  layout_ = layout;
  return VK_SUCCESS;
}

void ComputePipeline::Reset() {
  if (dev_ != nullptr && pipeline_ != VK_NULL_HANDLE) {
    dev_->DevTable().vkDestroyPipeline(dev_->Handle(), pipeline_, nullptr);
  }
  dev_ = nullptr;
  pipeline_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
}

}  // namespace vkw

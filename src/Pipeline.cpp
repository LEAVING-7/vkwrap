#include "vkw/Pipeline.hpp"

#include <array>
#include <cstddef>
#include <cstdio>
#include <format>
#include <vector>

#include "vkw/Common.hpp"
#include "vkw/DebugUtils.hpp"

namespace vkw {
namespace {

constexpr std::uint32_t kSpirvMagic = 0x07230203U;

}  // namespace

auto LoadSpirv(const std::filesystem::path &path) -> std::vector<std::uint32_t> {
  std::FILE *file = std::fopen(path.string().c_str(), "rb");
  if (file == nullptr) {
    ReportError("cannot open shader {}", path.string());
    return {};
  }
  if (std::fseek(file, 0, SEEK_END) != 0) {
    std::fclose(file);
    ReportError("cannot seek shader {}", path.string());
    return {};
  }
  const long raw_size = std::ftell(file);
  if (raw_size <= 0) {
    std::fclose(file);
    ReportError("invalid SPIR-V size {} in {}", raw_size, path.string());
    return {};
  }
  const auto size = static_cast<std::size_t>(raw_size);
  if (size < sizeof(std::uint32_t) || size % sizeof(std::uint32_t) != 0) {
    std::fclose(file);
    ReportError("invalid SPIR-V size {} in {}", size, path.string());
    return {};
  }
  if (std::fseek(file, 0, SEEK_SET) != 0) {
    std::fclose(file);
    ReportError("cannot seek shader {}", path.string());
    return {};
  }
  std::vector<std::uint32_t> words(size / sizeof(std::uint32_t));
  const std::size_t read_size = std::fread(words.data(), 1, size, file);
  std::fclose(file);
  if (read_size != size) {
    ReportError("failed to read shader {}", path.string());
    return {};
  }
  if (words[0] != kSpirvMagic) {
    ReportError("{} is not a SPIR-V binary", path.string());
    return {};
  }
  return words;
}

auto PipelineLayout::Init(VkDevice device, std::span<const VkDescriptorSetLayout> set_layouts,
                          std::span<const VkPushConstantRange> push_constant_ranges) -> VkResult {
  if (device == VK_NULL_HANDLE) {
    ReportError("PipelineLayout::Init: null device");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  Reset();
  const VkPipelineLayoutCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = static_cast<std::uint32_t>(set_layouts.size()),
      .pSetLayouts = set_layouts.data(),
      .pushConstantRangeCount = static_cast<std::uint32_t>(push_constant_ranges.size()),
      .pPushConstantRanges = push_constant_ranges.data(),
  };
  const VkResult result = vkCreatePipelineLayout(device, &info, nullptr, &layout_);
  if (result != VK_SUCCESS) {
    layout_ = VK_NULL_HANDLE;
    ReportError("vkCreatePipelineLayout failed ({})", VkResultName(result));
    return result;
  }
  device_ = device;
  return VK_SUCCESS;
}

auto PipelineLayout::Init(VkDevice device, std::span<const VkDescriptorSetLayout> set_layouts,
                          VkShaderStageFlags push_stages, std::uint32_t push_size) -> VkResult {
  if (push_size == 0) {
    return Init(device, set_layouts, std::span<const VkPushConstantRange>{});
  }
  const std::array<VkPushConstantRange, 1> ranges = {VkPushConstantRange{
      .stageFlags = push_stages,
      .offset = 0,
      .size = push_size,
  }};
  return Init(device, set_layouts, ranges);
}

void PipelineLayout::Reset() {
  if (device_ != VK_NULL_HANDLE && layout_ != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device_, layout_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
}

auto GraphicsPipeline::Init(VkDevice device, VkPipelineLayout layout,
                            std::span<const ShaderStage> stages, const GraphicsPipelineDesc &desc,
                            VkPipelineCache cache) -> VkResult {
  Reset();
  if (device == VK_NULL_HANDLE || layout == VK_NULL_HANDLE) {
    ReportError("GraphicsPipeline::Init: null device or layout");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  if (stages.empty()) {
    ReportError("GraphicsPipeline::Init: no shader stages");
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  // Maintenance5 (Vulkan 1.4 core): VkShaderModuleCreateInfo can be chained
  // directly into VkPipelineShaderStageCreateInfo::pNext, so no intermediate
  // VkShaderModule object needs to be created or destroyed.
  std::vector<VkPipelineShaderStageCreateInfo> stage_infos;
  std::vector<VkShaderModuleCreateInfo> module_infos;
  stage_infos.reserve(stages.size());
  module_infos.reserve(stages.size());
  for (const ShaderStage &stage : stages) {
    if (stage.entry_point == nullptr) {
      ReportError("GraphicsPipeline::Init: null entry point");
      return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (stage.spirv.empty()) {
      ReportError("shader SPIR-V is empty");
      return VK_ERROR_INITIALIZATION_FAILED;
    }
    module_infos.push_back(VkShaderModuleCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = stage.spirv.size() * sizeof(std::uint32_t),
        .pCode = stage.spirv.data(),
    });
    stage_infos.push_back(VkPipelineShaderStageCreateInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = nullptr,
        .stage = stage.stage,
        .module = VK_NULL_HANDLE,
        .pName = stage.entry_point,
        .pSpecializationInfo = stage.specialization,
    });
  }
  for (std::size_t i = 0; i < stage_infos.size(); ++i) {
    stage_infos[i].pNext = &module_infos[i];
  }

  const VkPipelineVertexInputStateCreateInfo vertex_input{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
  };
  const VkPipelineInputAssemblyStateCreateInfo input_assembly{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = desc.topology,
      .primitiveRestartEnable = desc.primitive_restart ? VK_TRUE : VK_FALSE,
  };
  const VkPipelineViewportStateCreateInfo viewport_state{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
  };
  const VkPipelineRasterizationStateCreateInfo rasterization{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .depthClampEnable = VK_FALSE,
      .rasterizerDiscardEnable = VK_FALSE,
      .polygonMode = desc.polygon_mode,
      .cullMode = desc.cull_mode,
      .frontFace = desc.front_face,
      .depthBiasEnable = VK_FALSE,
      .lineWidth = 1.0F,
  };
  const VkPipelineMultisampleStateCreateInfo multisample{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = desc.samples,
      .sampleShadingEnable = VK_FALSE,
      .minSampleShading = 0.0F,
      .pSampleMask = nullptr,
      .alphaToCoverageEnable = VK_FALSE,
      .alphaToOneEnable = VK_FALSE,
  };
  const VkPipelineDepthStencilStateCreateInfo depth_stencil{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = desc.depth_test ? VK_TRUE : VK_FALSE,
      .depthWriteEnable = desc.depth_write ? VK_TRUE : VK_FALSE,
      .depthCompareOp = desc.depth_op,
      .depthBoundsTestEnable = desc.depth_bounds_test ? VK_TRUE : VK_FALSE,
      .stencilTestEnable = desc.stencil_test ? VK_TRUE : VK_FALSE,
      .front = desc.front,
      .back = desc.back,
      .minDepthBounds = desc.min_depth_bounds,
      .maxDepthBounds = desc.max_depth_bounds,
  };

  std::vector<VkPipelineColorBlendAttachmentState> blend_storage;
  std::span<const VkPipelineColorBlendAttachmentState> blend_attachments = desc.blend_attachments;
  if (blend_attachments.empty()) {
    VkPipelineColorBlendAttachmentState attachment{};
    attachment.blendEnable = desc.alpha_blend ? VK_TRUE : VK_FALSE;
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
    blend_storage.assign(desc.color_formats.size(), attachment);
    blend_attachments = blend_storage;
  }
  const VkPipelineColorBlendStateCreateInfo color_blend{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .logicOpEnable = desc.logic_op_enable ? VK_TRUE : VK_FALSE,
      .logicOp = desc.logic_op,
      .attachmentCount = static_cast<std::uint32_t>(blend_attachments.size()),
      .pAttachments = blend_attachments.empty() ? nullptr : blend_attachments.data(),
      .blendConstants = {desc.blend_constants[0], desc.blend_constants[1], desc.blend_constants[2],
                         desc.blend_constants[3]},
  };

  constexpr std::array<VkDynamicState, 3> kDynamicStates = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_VERTEX_INPUT_EXT,
  };
  const VkPipelineDynamicStateCreateInfo dynamic_state{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = static_cast<std::uint32_t>(kDynamicStates.size()),
      .pDynamicStates = kDynamicStates.data(),
  };
  const VkPipelineRenderingCreateInfo rendering_info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = static_cast<std::uint32_t>(desc.color_formats.size()),
      .pColorAttachmentFormats = desc.color_formats.data(),
      .depthAttachmentFormat = desc.depth_format,
      .stencilAttachmentFormat = desc.stencil_format,
  };
  const VkGraphicsPipelineCreateInfo pipeline_info{
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering_info,
      .flags = desc.flags,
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
      .layout = layout,
      .renderPass = VK_NULL_HANDLE,
      .subpass = 0,
  };
  const VkResult result =
      vkCreateGraphicsPipelines(device, cache, 1, &pipeline_info, nullptr, &pipeline_);
  if (result != VK_SUCCESS) {
    pipeline_ = VK_NULL_HANDLE;
    ReportError("vkCreateGraphicsPipelines failed ({})", VkResultName(result));
    return result;
  }
  device_ = device;
  layout_ = layout;
  return VK_SUCCESS;
}

auto GraphicsPipeline::Init(VkDevice device, VkPipelineLayout layout,
                            std::span<const std::uint32_t> vert_spirv,
                            std::span<const std::uint32_t> frag_spirv,
                            const GraphicsPipelineDesc &desc, VkPipelineCache cache) -> VkResult {
  const std::array<ShaderStage, 2> stages = {
      ShaderStage{.stage = VK_SHADER_STAGE_VERTEX_BIT, .spirv = vert_spirv},
      ShaderStage{.stage = VK_SHADER_STAGE_FRAGMENT_BIT, .spirv = frag_spirv},
  };
  return Init(device, layout, stages, desc, cache);
}

void GraphicsPipeline::Reset() {
  if (device_ != VK_NULL_HANDLE && pipeline_ != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, pipeline_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  pipeline_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
}

auto ComputePipeline::Init(VkDevice device, VkPipelineLayout layout,
                           std::span<const std::uint32_t> spirv, const char *entry_point,
                           const VkSpecializationInfo *specialization, VkPipelineCache cache,
                           VkPipelineCreateFlags flags) -> VkResult {
  Reset();
  if (device == VK_NULL_HANDLE || layout == VK_NULL_HANDLE) {
    ReportError("ComputePipeline::Init: null device or layout");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  if (entry_point == nullptr) {
    ReportError("ComputePipeline::Init: null entry point");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  if (spirv.empty()) {
    ReportError("shader SPIR-V is empty");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  // Maintenance5 (Vulkan 1.4 core): inline VkShaderModuleCreateInfo through
  // pNext instead of creating a VkShaderModule.
  const VkShaderModuleCreateInfo module_info{
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spirv.size() * sizeof(std::uint32_t),
      .pCode = spirv.data(),
  };
  const VkPipelineShaderStageCreateInfo stage_info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &module_info,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = VK_NULL_HANDLE,
      .pName = entry_point,
      .pSpecializationInfo = specialization,
  };
  const VkComputePipelineCreateInfo pipeline_info{
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .flags = flags,
      .stage = stage_info,
      .layout = layout,
  };
  const VkResult result =
      vkCreateComputePipelines(device, cache, 1, &pipeline_info, nullptr, &pipeline_);
  if (result != VK_SUCCESS) {
    pipeline_ = VK_NULL_HANDLE;
    ReportError("vkCreateComputePipelines failed ({})", VkResultName(result));
    return result;
  }
  device_ = device;
  layout_ = layout;
  return VK_SUCCESS;
}

void ComputePipeline::Reset() {
  if (device_ != VK_NULL_HANDLE && pipeline_ != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, pipeline_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  pipeline_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
}

}  // namespace vkw

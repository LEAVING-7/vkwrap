#pragma once

#include <volk.h>

namespace vkw::stage {

// VK_PIPELINE_STAGE_2_* flag bit aliases. They are plain
// VkPipelineStageFlags2 values, so `|` combines them and they can be passed
// straight to Vulkan structures and barrier helpers.
inline constexpr VkPipelineStageFlags2 kNone = VK_PIPELINE_STAGE_2_NONE;
inline constexpr VkPipelineStageFlags2 kTopOfPipe = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
inline constexpr VkPipelineStageFlags2 kDrawIndirect = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
inline constexpr VkPipelineStageFlags2 kVertexInput = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
inline constexpr VkPipelineStageFlags2 kVertexShader = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
inline constexpr VkPipelineStageFlags2 kTessellationControlShader =
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT;
inline constexpr VkPipelineStageFlags2 kTessellationEvaluationShader =
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT;
inline constexpr VkPipelineStageFlags2 kGeometryShader = VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT;
inline constexpr VkPipelineStageFlags2 kFragmentShader = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
inline constexpr VkPipelineStageFlags2 kEarlyFragmentTests =
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
inline constexpr VkPipelineStageFlags2 kLateFragmentTests =
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
inline constexpr VkPipelineStageFlags2 kColorAttachmentOutput =
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
inline constexpr VkPipelineStageFlags2 kComputeShader = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
inline constexpr VkPipelineStageFlags2 kTransfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
inline constexpr VkPipelineStageFlags2 kBottomOfPipe = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
inline constexpr VkPipelineStageFlags2 kHost = VK_PIPELINE_STAGE_2_HOST_BIT;
inline constexpr VkPipelineStageFlags2 kAllGraphics = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
inline constexpr VkPipelineStageFlags2 kAllCommands = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
inline constexpr VkPipelineStageFlags2 kCopy = VK_PIPELINE_STAGE_2_COPY_BIT;
inline constexpr VkPipelineStageFlags2 kResolve = VK_PIPELINE_STAGE_2_RESOLVE_BIT;
inline constexpr VkPipelineStageFlags2 kBlit = VK_PIPELINE_STAGE_2_BLIT_BIT;
inline constexpr VkPipelineStageFlags2 kClear = VK_PIPELINE_STAGE_2_CLEAR_BIT;
inline constexpr VkPipelineStageFlags2 kIndexInput = VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
inline constexpr VkPipelineStageFlags2 kVertexAttributeInput =
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
inline constexpr VkPipelineStageFlags2 kPreRasterizationShaders =
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;

}  // namespace vkw::stage

namespace vkw::access {

// VK_ACCESS_2_* flag bit aliases. They are plain VkAccessFlags2 values, so `|`
// combines them and they can be passed straight to Vulkan structures and
// barrier helpers.
inline constexpr VkAccessFlags2 kNone = VK_ACCESS_2_NONE;
inline constexpr VkAccessFlags2 kIndirectCommandRead = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
inline constexpr VkAccessFlags2 kIndexRead = VK_ACCESS_2_INDEX_READ_BIT;
inline constexpr VkAccessFlags2 kVertexAttributeRead = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
inline constexpr VkAccessFlags2 kUniformRead = VK_ACCESS_2_UNIFORM_READ_BIT;
inline constexpr VkAccessFlags2 kInputAttachmentRead = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
inline constexpr VkAccessFlags2 kShaderRead = VK_ACCESS_2_SHADER_READ_BIT;
inline constexpr VkAccessFlags2 kShaderWrite = VK_ACCESS_2_SHADER_WRITE_BIT;
inline constexpr VkAccessFlags2 kColorAttachmentRead = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
inline constexpr VkAccessFlags2 kColorAttachmentWrite = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
inline constexpr VkAccessFlags2 kDepthStencilAttachmentRead =
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
inline constexpr VkAccessFlags2 kDepthStencilAttachmentWrite =
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
inline constexpr VkAccessFlags2 kTransferRead = VK_ACCESS_2_TRANSFER_READ_BIT;
inline constexpr VkAccessFlags2 kTransferWrite = VK_ACCESS_2_TRANSFER_WRITE_BIT;
inline constexpr VkAccessFlags2 kHostRead = VK_ACCESS_2_HOST_READ_BIT;
inline constexpr VkAccessFlags2 kHostWrite = VK_ACCESS_2_HOST_WRITE_BIT;
inline constexpr VkAccessFlags2 kMemoryRead = VK_ACCESS_2_MEMORY_READ_BIT;
inline constexpr VkAccessFlags2 kMemoryWrite = VK_ACCESS_2_MEMORY_WRITE_BIT;
inline constexpr VkAccessFlags2 kShaderSampledRead = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
inline constexpr VkAccessFlags2 kShaderStorageRead = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
inline constexpr VkAccessFlags2 kShaderStorageWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

}  // namespace vkw::access

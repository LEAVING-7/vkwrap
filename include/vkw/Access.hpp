#pragma once

#include <volk.h>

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

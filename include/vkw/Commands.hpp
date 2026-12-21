#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "vkw/Context.hpp"

#include <volk.h>

namespace vkw {

// Move-only RAII wrapper over a VkCommandPool.
class CommandPool final {
 public:
  CommandPool() = default;
  CommandPool(const CommandPool &) = delete;
  auto operator=(const CommandPool &) -> CommandPool & = delete;

  CommandPool(CommandPool &&other) noexcept { *this = std::move(other); }

  auto operator=(CommandPool &&other) noexcept -> CommandPool & {
    if (this != &other) {
      Shutdown();
      device_ = std::exchange(other.device_, VK_NULL_HANDLE);
      pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~CommandPool();

  auto Init(VkDevice device, std::uint32_t queue_family_index,
            VkCommandPoolCreateFlags flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT)
      -> VkResult;
  void Shutdown();

  auto Allocate(VkCommandBufferLevel level = VK_COMMAND_BUFFER_LEVEL_PRIMARY) -> VkCommandBuffer;
  auto AllocateMany(VkCommandBufferLevel level, std::uint32_t count)
      -> std::vector<VkCommandBuffer>;
  auto Reset(VkCommandPoolResetFlags flags = 0) -> VkResult;

  [[nodiscard]]
  auto Handle() const -> VkCommandPool {
    return pool_;
  }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkCommandPool pool_ = VK_NULL_HANDLE;
};

// Records `record` into a transient command buffer and submits it on `queue`
// (the graphics queue when null), blocking on a fence until the GPU finishes.
auto ImmediateSubmit(const Context &context, const std::function<void(VkCommandBuffer)> &record,
                     const QueueInfo *queue = nullptr) -> VkResult;

// ---------------------------------------------------------------------------
// Dynamic rendering helpers (no render passes / framebuffers).
// ---------------------------------------------------------------------------

inline auto ClearColor(float red, float green, float blue, float alpha = 1.0F) -> VkClearValue {
  return VkClearValue{.color = {.float32 = {red, green, blue, alpha}}};
}

inline auto ClearDepth(float depth, std::uint32_t stencil = 0) -> VkClearValue {
  return VkClearValue{.depthStencil = {.depth = depth, .stencil = stencil}};
}

inline auto MakeColorAttachment(VkImageView view, VkClearValue clear,
                                VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL)
    -> VkRenderingAttachmentInfo {
  return VkRenderingAttachmentInfo{
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = layout,
      .loadOp = load_op,
      .storeOp = store_op,
      .clearValue = clear,
  };
}

inline auto MakeColorAttachment(VkImageView view) -> VkRenderingAttachmentInfo {
  return MakeColorAttachment(view, ClearColor(0.0F, 0.0F, 0.0F, 1.0F));
}

inline auto MakeDepthAttachment(VkImageView view, float clear_depth = 1.0F,
                                VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_STORE,
                                VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL)
    -> VkRenderingAttachmentInfo {
  return VkRenderingAttachmentInfo{
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = layout,
      .loadOp = load_op,
      .storeOp = store_op,
      .clearValue = ClearDepth(clear_depth),
  };
}

inline void CmdBeginRendering(VkCommandBuffer cmd, VkExtent2D extent,
                              std::span<const VkRenderingAttachmentInfo> color_attachments,
                              const VkRenderingAttachmentInfo *depth_attachment = nullptr,
                              const VkRenderingAttachmentInfo *stencil_attachment = nullptr,
                              VkRenderingFlags flags = 0) {
  const VkRenderingInfo info{
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = flags,
      .renderArea = {.offset = {0, 0}, .extent = extent},
      .layerCount = 1,
      .viewMask = 0,
      .colorAttachmentCount = static_cast<std::uint32_t>(color_attachments.size()),
      .pColorAttachments = color_attachments.data(),
      .pDepthAttachment = depth_attachment,
      .pStencilAttachment = stencil_attachment,
  };
  vkCmdBeginRendering(cmd, &info);
}

inline void CmdEndRendering(VkCommandBuffer cmd) { vkCmdEndRendering(cmd); }

// ---------------------------------------------------------------------------
// Synchronization helpers (synchronization2, Vulkan 1.3 core).
// ---------------------------------------------------------------------------

inline void CmdMemoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage,
                             VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                             VkAccessFlags2 dst_access) {
  const VkMemoryBarrier2 barrier{
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
  };
  const VkDependencyInfo dependency{
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &barrier,
  };
  vkCmdPipelineBarrier2(cmd, &dependency);
}

inline void CmdBufferBarrier(VkCommandBuffer cmd, VkBuffer buffer, VkPipelineStageFlags2 src_stage,
                             VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                             VkAccessFlags2 dst_access, VkDeviceSize offset = 0,
                             VkDeviceSize size = VK_WHOLE_SIZE) {
  const VkBufferMemoryBarrier2 barrier{
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .offset = offset,
      .size = size,
  };
  const VkDependencyInfo dependency{
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &barrier,
  };
  vkCmdPipelineBarrier2(cmd, &dependency);
}

inline void CmdImageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                            VkImageLayout old_layout, VkImageLayout new_layout,
                            VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                            VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                            std::uint32_t base_mip = 0,
                            std::uint32_t mip_count = VK_REMAINING_MIP_LEVELS,
                            std::uint32_t base_layer = 0,
                            std::uint32_t layer_count = VK_REMAINING_ARRAY_LAYERS) {
  const VkImageMemoryBarrier2 barrier{
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange =
          {
              .aspectMask = aspect,
              .baseMipLevel = base_mip,
              .levelCount = mip_count,
              .baseArrayLayer = base_layer,
              .layerCount = layer_count,
          },
  };
  const VkDependencyInfo dependency{
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &barrier,
  };
  vkCmdPipelineBarrier2(cmd, &dependency);
}

// Convenience convention used by the examples: every owned render/offscreen
// image lives in VK_IMAGE_LAYOUT_GENERAL, which is legal for color/depth
// attachments, sampling, storage and transfer accesses alike.
inline void CmdInitImageGeneral(VkCommandBuffer cmd, VkImage image,
                                VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) {
  CmdImageBarrier(
      cmd, image, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT
          | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

// Swapchain images are the only ones that change layout: UNDEFINED -> GENERAL
// after acquire, GENERAL -> PRESENT_SRC_KHR before present.
inline void CmdTransitionSwapchainToGeneral(VkCommandBuffer cmd, VkImage image) {
  CmdImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, 0, 1, 0, 1);
}

inline void CmdTransitionSwapchainToPresent(VkCommandBuffer cmd, VkImage image) {
  CmdImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                  VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                      | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT
                      | VK_ACCESS_2_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE, 0, 1, 0, 1);
}

// ---------------------------------------------------------------------------
// Dynamic state helpers.
// ---------------------------------------------------------------------------

inline void CmdSetViewportScissor(VkCommandBuffer cmd, VkExtent2D extent) {
  const VkViewport viewport{
      .x = 0.0F,
      .y = 0.0F,
      .width = static_cast<float>(extent.width),
      .height = static_cast<float>(extent.height),
      .minDepth = 0.0F,
      .maxDepth = 1.0F,
  };
  const VkRect2D scissor{.offset = {0, 0}, .extent = extent};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  vkCmdSetScissor(cmd, 0, 1, &scissor);
}

// Vulkan 1.3+ core extended dynamic state setters (extended dynamic state 1
// and the core-promoted subset of extended dynamic state 2). These states are
// mandatory in Vulkan 1.3+ and pair with
// GraphicsPipelineBuilder::DynamicState(VK_DYNAMIC_STATE_...). Optional EDS2
// states (logicOp / patchControlPoints) and EDS3 states require their extension
// and feature bits to be enabled through ContextCreateInfo and are called
// through their extension commands directly.

inline void CmdSetCullMode(VkCommandBuffer cmd, VkCullModeFlags cull_mode) {
  vkCmdSetCullMode(cmd, cull_mode);
}

inline void CmdSetFrontFace(VkCommandBuffer cmd, VkFrontFace front_face) {
  vkCmdSetFrontFace(cmd, front_face);
}

inline void CmdSetPrimitiveTopology(VkCommandBuffer cmd, VkPrimitiveTopology topology) {
  vkCmdSetPrimitiveTopology(cmd, topology);
}

inline void CmdSetViewportWithCount(VkCommandBuffer cmd, std::span<const VkViewport> viewports) {
  vkCmdSetViewportWithCount(cmd, static_cast<std::uint32_t>(viewports.size()), viewports.data());
}

inline void CmdSetScissorWithCount(VkCommandBuffer cmd, std::span<const VkRect2D> scissors) {
  vkCmdSetScissorWithCount(cmd, static_cast<std::uint32_t>(scissors.size()), scissors.data());
}

inline void CmdSetDepthTestEnable(VkCommandBuffer cmd, bool enable) {
  vkCmdSetDepthTestEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetDepthWriteEnable(VkCommandBuffer cmd, bool enable) {
  vkCmdSetDepthWriteEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetDepthCompareOp(VkCommandBuffer cmd, VkCompareOp compare_op) {
  vkCmdSetDepthCompareOp(cmd, compare_op);
}

inline void CmdSetDepthBoundsTestEnable(VkCommandBuffer cmd, bool enable) {
  vkCmdSetDepthBoundsTestEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetStencilTestEnable(VkCommandBuffer cmd, bool enable) {
  vkCmdSetStencilTestEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetStencilOp(VkCommandBuffer cmd, VkStencilFaceFlags face_mask, VkStencilOp fail_op,
                            VkStencilOp pass_op, VkStencilOp depth_fail_op,
                            VkCompareOp compare_op) {
  vkCmdSetStencilOp(cmd, face_mask, fail_op, pass_op, depth_fail_op, compare_op);
}

inline void CmdSetRasterizerDiscardEnable(VkCommandBuffer cmd, bool enable) {
  vkCmdSetRasterizerDiscardEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetDepthBiasEnable(VkCommandBuffer cmd, bool enable) {
  vkCmdSetDepthBiasEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetPrimitiveRestartEnable(VkCommandBuffer cmd, bool enable) {
  vkCmdSetPrimitiveRestartEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

// VK_EXT_vertex_input_dynamic_state: complete vertex input state is bound at
// draw time via vkCmdSetVertexInputEXT.
inline auto VertexInputBinding(std::uint32_t binding, std::uint32_t stride,
                               VkVertexInputRate input_rate = VK_VERTEX_INPUT_RATE_VERTEX,
                               std::uint32_t divisor = 1) -> VkVertexInputBindingDescription2EXT {
  return VkVertexInputBindingDescription2EXT{
      .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT,
      .binding = binding,
      .stride = stride,
      .inputRate = input_rate,
      .divisor = divisor,
  };
}

inline auto VertexInputAttribute(std::uint32_t location, std::uint32_t binding, VkFormat format,
                                 std::uint32_t offset) -> VkVertexInputAttributeDescription2EXT {
  return VkVertexInputAttributeDescription2EXT{
      .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
      .location = location,
      .binding = binding,
      .format = format,
      .offset = offset,
  };
}

inline void CmdSetVertexInput(VkCommandBuffer cmd,
                              std::span<const VkVertexInputBindingDescription2EXT> bindings,
                              std::span<const VkVertexInputAttributeDescription2EXT> attributes) {
  vkCmdSetVertexInputEXT(cmd, static_cast<std::uint32_t>(bindings.size()), bindings.data(),
                         static_cast<std::uint32_t>(attributes.size()), attributes.data());
}

// Binds a vertex buffer and offset only. Strides come from the pipeline's
// static vertex input state or from the dynamic vertex input state set with
// CmdSetVertexInput().
inline void CmdBindVertexBuffer(VkCommandBuffer cmd, std::uint32_t binding, VkBuffer buffer,
                                VkDeviceSize offset = 0) {
  vkCmdBindVertexBuffers(cmd, binding, 1, &buffer, &offset);
}

// vkCmdBindVertexBuffers2 with explicit size and stride. Using a dynamic stride
// requires VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE on the bound pipeline.
inline void CmdBindVertexBuffer2(VkCommandBuffer cmd, std::uint32_t binding, VkBuffer buffer,
                                 VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE,
                                 VkDeviceSize stride = 0) {
  vkCmdBindVertexBuffers2(cmd, binding, 1, &buffer, &offset, &size, &stride);
}

// vkCmdBindIndexBuffer2 (maintenance5 / Vulkan 1.4 core) with explicit size.
inline void CmdBindIndexBuffer(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset,
                               VkDeviceSize size, VkIndexType index_type) {
  vkCmdBindIndexBuffer2(cmd, buffer, offset, size, index_type);
}

// ---------------------------------------------------------------------------
// Push constants and push descriptors (push descriptors are core in 1.4).
// ---------------------------------------------------------------------------

inline void CmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout,
                             VkShaderStageFlags stages, const void *data, std::size_t size,
                             std::uint32_t offset = 0) {
  vkCmdPushConstants(cmd, layout, stages, offset, static_cast<std::uint32_t>(size), data);
}

template <typename T>
inline void CmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout,
                             VkShaderStageFlags stages, const T &value, std::uint32_t offset = 0) {
  CmdPushConstants(cmd, layout, stages, &value, sizeof(T), offset);
}

inline void CmdPushDescriptors(VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                               VkPipelineLayout layout, std::uint32_t set,
                               std::span<const VkWriteDescriptorSet> writes) {
  vkCmdPushDescriptorSet(cmd, bind_point, layout, set, static_cast<std::uint32_t>(writes.size()),
                         writes.data());
}

}  // namespace vkw

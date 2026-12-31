#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "vkw/Assert.hpp"
#include "vkw/Common.hpp"
#include "vkw/Descriptors.hpp"
#include "vkw/Device.hpp"
#include "vkw/Enum.hpp"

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
      dev_ = std::exchange(other.dev_, nullptr);
      pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~CommandPool();

  auto Init(const Device &dev, std::uint32_t queue_family_index,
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

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return pool_ != VK_NULL_HANDLE;
  }

 private:
  const Device *dev_ = nullptr;
  VkCommandPool pool_ = VK_NULL_HANDLE;
};

// Records `record` into `cmd` and submits it on `queue`, blocking on `fence`
// until the GPU finishes. The command pool, command buffer and fence are
// owned by the caller and reused across calls (no temporaries are created
// here): `cmd` must be a primary buffer allocated from `pool` (which must be
// created with VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT) and must be
// idle on entry; `fence` must not be associated with pending work. On success
// `cmd` is reset before returning so it can be recorded again.
auto ImmediateSubmit(const Device &dev, const QueueInfo &queue, CommandPool &pool,
                     VkCommandBuffer cmd, VkFence fence,
                     const std::function<void(VkCommandBuffer)> &record) -> VkResult;

inline auto CreateVkSemaphore(const Device &dev, VkSemaphoreCreateFlags flags = 0) -> VkSemaphore {
  VKW_ASSERT(static_cast<bool>(dev));
  const VkSemaphoreCreateInfo create_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .flags = flags,
  };
  VkSemaphore semaphore = VK_NULL_HANDLE;
  VKW_ASSERT(dev->vkCreateSemaphore(dev.Handle(), &create_info, nullptr, &semaphore) == VK_SUCCESS);
  return semaphore;
}

inline auto CreateVkTimelineSemaphore(const Device &dev, std::uint64_t initial_value = 0)
    -> VkSemaphore {
  VKW_ASSERT(static_cast<bool>(dev));
  const VkSemaphoreTypeCreateInfo type_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = initial_value,
  };
  const VkSemaphoreCreateInfo create_info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &type_info,
  };
  VkSemaphore semaphore = VK_NULL_HANDLE;
  VKW_ASSERT(dev->vkCreateSemaphore(dev.Handle(), &create_info, nullptr, &semaphore) == VK_SUCCESS);
  return semaphore;
}

inline auto CreateVkFence(const Device &dev, VkFenceCreateFlags flags = 0) -> VkFence {
  VKW_ASSERT(static_cast<bool>(dev));
  const VkFenceCreateInfo create_info{
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
      .flags = flags,
  };
  VkFence fence = VK_NULL_HANDLE;
  VKW_ASSERT(dev->vkCreateFence(dev.Handle(), &create_info, nullptr, &fence) == VK_SUCCESS);
  return fence;
}

// Submits one batch through vkQueueSubmit2. Callers pass already populated
// Vulkan submit structs via vectors or arrays (converted to spans).
inline auto QueueSubmit2(const Device &dev, const QueueInfo &queue,
                         std::span<const VkSemaphoreSubmitInfo> waits,
                         std::span<const VkCommandBufferSubmitInfo> commands,
                         std::span<const VkSemaphoreSubmitInfo> signals = {},
                         VkFence fence = VK_NULL_HANDLE) -> VkResult {
  VKW_ASSERT(static_cast<bool>(dev));
  VKW_ASSERT(queue.queue != VK_NULL_HANDLE);
  const VkSubmitInfo2 submit_info{
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = static_cast<std::uint32_t>(waits.size()),
      .pWaitSemaphoreInfos = waits.empty() ? nullptr : waits.data(),
      .commandBufferInfoCount = static_cast<std::uint32_t>(commands.size()),
      .pCommandBufferInfos = commands.empty() ? nullptr : commands.data(),
      .signalSemaphoreInfoCount = static_cast<std::uint32_t>(signals.size()),
      .pSignalSemaphoreInfos = signals.empty() ? nullptr : signals.data(),
  };
  return dev->vkQueueSubmit2(queue.queue, 1, &submit_info, fence);
}

// ---------------------------------------------------------------------------
// Common Vulkan struct helpers.
// ---------------------------------------------------------------------------

inline constexpr auto MakeImageSubresourceRange(
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT, std::uint32_t base_mip = 0,
    std::uint32_t mip_count = 1, std::uint32_t base_layer = 0, std::uint32_t layer_count = 1)
    -> VkImageSubresourceRange {
  return VkImageSubresourceRange{
      .aspectMask = aspect,
      .baseMipLevel = base_mip,
      .levelCount = mip_count,
      .baseArrayLayer = base_layer,
      .layerCount = layer_count,
  };
}

inline constexpr auto MakeImageSubresourceLayers(
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT, std::uint32_t mip_level = 0,
    std::uint32_t base_layer = 0, std::uint32_t layer_count = 1) -> VkImageSubresourceLayers {
  return VkImageSubresourceLayers{
      .aspectMask = aspect,
      .mipLevel = mip_level,
      .baseArrayLayer = base_layer,
      .layerCount = layer_count,
  };
}

inline constexpr auto MakeClearColorValue(float red, float green, float blue, float alpha = 1.0F)
    -> VkClearColorValue {
  return VkClearColorValue{.float32 = {red, green, blue, alpha}};
}

inline constexpr auto MakeImageCopy(
    VkExtent2D extent, VkImageSubresourceLayers src_layers = MakeImageSubresourceLayers(),
    VkImageSubresourceLayers dst_layers = MakeImageSubresourceLayers(), VkOffset3D src_offset = {},
    VkOffset3D dst_offset = {}) -> VkImageCopy {
  return VkImageCopy{
      .srcSubresource = src_layers,
      .srcOffset = src_offset,
      .dstSubresource = dst_layers,
      .dstOffset = dst_offset,
      .extent = {extent.width, extent.height, 1},
  };
}

inline constexpr auto MakeBufferImageCopy(
    VkExtent2D extent, VkImageSubresourceLayers image_subresource = MakeImageSubresourceLayers(),
    VkOffset3D image_offset = {}, VkDeviceSize buffer_offset = 0,
    std::uint32_t buffer_row_length = 0, std::uint32_t buffer_image_height = 0)
    -> VkBufferImageCopy {
  return VkBufferImageCopy{
      .bufferOffset = buffer_offset,
      .bufferRowLength = buffer_row_length,
      .bufferImageHeight = buffer_image_height,
      .imageSubresource = image_subresource,
      .imageOffset = image_offset,
      .imageExtent = {extent.width, extent.height, 1},
  };
}

// ---------------------------------------------------------------------------
// Dynamic rendering helpers (no render passes / framebuffers).
// ---------------------------------------------------------------------------

inline constexpr auto ClearColor(float red, float green, float blue, float alpha = 1.0F)
    -> VkClearValue {
  return VkClearValue{.color = MakeClearColorValue(red, green, blue, alpha)};
}

inline constexpr auto ClearDepth(float depth, std::uint32_t stencil = 0) -> VkClearValue {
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
                                VkImageLayout layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL)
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

inline void CmdBeginRendering(const Device &dev, VkCommandBuffer cmd, VkRect2D render_area,
                              std::uint32_t layer_count,
                              std::span<const VkRenderingAttachmentInfo> color_attachments,
                              const VkRenderingAttachmentInfo *depth_attachment = nullptr,
                              const VkRenderingAttachmentInfo *stencil_attachment = nullptr,
                              VkRenderingFlags flags = 0) {
  const VkRenderingInfo info{
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = flags,
      .renderArea = render_area,
      .layerCount = layer_count,
      .viewMask = 0,
      .colorAttachmentCount = static_cast<std::uint32_t>(color_attachments.size()),
      .pColorAttachments = color_attachments.empty() ? nullptr : color_attachments.data(),
      .pDepthAttachment = depth_attachment,
      .pStencilAttachment = stencil_attachment,
  };
  dev->vkCmdBeginRendering(cmd, &info);
}

inline void CmdBeginRendering(const Device &dev, VkCommandBuffer cmd, VkExtent2D extent,
                              std::span<const VkRenderingAttachmentInfo> color_attachments,
                              const VkRenderingAttachmentInfo *depth_attachment = nullptr,
                              const VkRenderingAttachmentInfo *stencil_attachment = nullptr,
                              VkRenderingFlags flags = 0) {
  CmdBeginRendering(dev, cmd, VkRect2D{.offset = {0, 0}, .extent = extent}, 1, color_attachments,
                    depth_attachment, stencil_attachment, flags);
}

inline void CmdEndRendering(const Device &dev, VkCommandBuffer cmd) { dev->vkCmdEndRendering(cmd); }

// ---------------------------------------------------------------------------
// Command buffer recording helpers.
// ---------------------------------------------------------------------------

inline void CmdResetCommandBuffer(const Device &dev, VkCommandBuffer cmd,
                                  VkCommandBufferResetFlags flags = 0) {
  VKW_ASSERT(dev->vkResetCommandBuffer(cmd, flags) == VK_SUCCESS);
}

inline void CmdBeginCommandBuffer(
    const Device &dev, VkCommandBuffer cmd,
    VkCommandBufferUsageFlags flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) {
  const VkCommandBufferBeginInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = flags,
  };
  VKW_ASSERT(dev->vkBeginCommandBuffer(cmd, &info) == VK_SUCCESS);
}

inline void CmdEndCommandBuffer(const Device &dev, VkCommandBuffer cmd) {
  VKW_ASSERT(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS);
}

// ---------------------------------------------------------------------------
// Synchronization helpers (synchronization2, Vulkan 1.3 core).
// ---------------------------------------------------------------------------

inline void CmdPipelineBarrier2(const Device &dev, VkCommandBuffer cmd,
                                std::span<const VkMemoryBarrier2> memory_barriers = {},
                                std::span<const VkBufferMemoryBarrier2> buffer_barriers = {},
                                std::span<const VkImageMemoryBarrier2> image_barriers = {},
                                VkDependencyFlags dependency_flags = 0) {
  const VkDependencyInfo dependency{
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = dependency_flags,
      .memoryBarrierCount = static_cast<std::uint32_t>(memory_barriers.size()),
      .pMemoryBarriers = memory_barriers.empty() ? nullptr : memory_barriers.data(),
      .bufferMemoryBarrierCount = static_cast<std::uint32_t>(buffer_barriers.size()),
      .pBufferMemoryBarriers = buffer_barriers.empty() ? nullptr : buffer_barriers.data(),
      .imageMemoryBarrierCount = static_cast<std::uint32_t>(image_barriers.size()),
      .pImageMemoryBarriers = image_barriers.empty() ? nullptr : image_barriers.data(),
  };
  dev->vkCmdPipelineBarrier2(cmd, &dependency);
}

inline void CmdMemoryBarrier(const Device &dev, VkCommandBuffer cmd,
                             VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                             VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
  const std::array<VkMemoryBarrier2, 1> barriers = {VkMemoryBarrier2{
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
  }};
  CmdPipelineBarrier2(dev, cmd, barriers);
}

inline void CmdBufferBarrier(const Device &dev, VkCommandBuffer cmd, VkBuffer buffer,
                             VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                             VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                             VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE) {
  const std::array<VkBufferMemoryBarrier2, 1> barriers = {VkBufferMemoryBarrier2{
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
  }};
  CmdPipelineBarrier2(dev, cmd, {}, barriers);
}

inline void CmdImageBarrier(const Device &dev, VkCommandBuffer cmd, VkImage image,
                            VkImageAspectFlags aspect, VkImageLayout old_layout,
                            VkImageLayout new_layout, VkPipelineStageFlags2 src_stage,
                            VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                            VkAccessFlags2 dst_access, std::uint32_t base_mip = 0,
                            std::uint32_t mip_count = VK_REMAINING_MIP_LEVELS,
                            std::uint32_t base_layer = 0,
                            std::uint32_t layer_count = VK_REMAINING_ARRAY_LAYERS) {
  const std::array<VkImageMemoryBarrier2, 1> barriers = {VkImageMemoryBarrier2{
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
  }};
  CmdPipelineBarrier2(dev, cmd, {}, {}, barriers);
}

// Convenience convention used by the examples: every owned render/offscreen
// image lives in VK_IMAGE_LAYOUT_GENERAL, which is legal for color/depth
// attachments, sampling, storage and transfer accesses alike.
inline void CmdInitImageGeneral(const Device &dev, VkCommandBuffer cmd, VkImage image,
                                VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT) {
  CmdImageBarrier(dev, cmd, image, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                  stage::kTopOfPipe, access::kNone,
                  stage::kComputeShader | stage::kTransfer | stage::kAllGraphics,
                  access::kMemoryRead | access::kMemoryWrite | access::kTransferWrite);
}

// Swapchain images are the only ones that change layout: UNDEFINED -> GENERAL
// after acquire, GENERAL -> PRESENT_SRC_KHR before present. Swapchain images
// are created with COLOR_ATTACHMENT usage only, so these helpers cover just
// color-attachment rendering; copy/blit/readback on a swapchain image is not
// supported (that usage bit is not requested at creation).
inline void CmdTransitionSwapchainToGeneral(const Device &dev, VkCommandBuffer cmd, VkImage image) {
  CmdImageBarrier(dev, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                  VK_IMAGE_LAYOUT_GENERAL, stage::kColorAttachmentOutput, access::kNone,
                  stage::kColorAttachmentOutput, access::kColorAttachmentWrite, 0, 1, 0, 1);
}

inline void CmdTransitionSwapchainToPresent(const Device &dev, VkCommandBuffer cmd, VkImage image) {
  CmdImageBarrier(dev, cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                  VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, stage::kColorAttachmentOutput,
                  access::kColorAttachmentWrite, stage::kColorAttachmentOutput, access::kNone, 0, 1,
                  0, 1);
}

// ---------------------------------------------------------------------------
// Transfer, draw and dispatch helpers.
// ---------------------------------------------------------------------------

inline void CmdCopyBuffer(const Device &dev, VkCommandBuffer cmd, VkBuffer src, VkBuffer dst,
                          std::span<const VkBufferCopy> regions) {
  dev->vkCmdCopyBuffer(cmd, src, dst, static_cast<std::uint32_t>(regions.size()), regions.data());
}

inline void CmdCopyBuffer(const Device &dev, VkCommandBuffer cmd, VkBuffer src, VkBuffer dst,
                          VkDeviceSize size, VkDeviceSize src_offset = 0,
                          VkDeviceSize dst_offset = 0) {
  const std::array<VkBufferCopy, 1> regions = {VkBufferCopy{
      .srcOffset = src_offset,
      .dstOffset = dst_offset,
      .size = size,
  }};
  CmdCopyBuffer(dev, cmd, src, dst, regions);
}

inline void CmdCopyBufferToImage(const Device &dev, VkCommandBuffer cmd, VkBuffer src, VkImage dst,
                                 VkImageLayout dst_layout,
                                 std::span<const VkBufferImageCopy> regions) {
  dev->vkCmdCopyBufferToImage(cmd, src, dst, dst_layout, static_cast<std::uint32_t>(regions.size()),
                              regions.data());
}

inline void CmdCopyBufferToImage(const Device &dev, VkCommandBuffer cmd, VkBuffer src, VkImage dst,
                                 VkImageLayout dst_layout, const VkBufferImageCopy &region) {
  const std::array<VkBufferImageCopy, 1> regions = {region};
  CmdCopyBufferToImage(dev, cmd, src, dst, dst_layout, regions);
}

inline void CmdCopyImageToBuffer(const Device &dev, VkCommandBuffer cmd, VkImage src,
                                 VkImageLayout src_layout, VkBuffer dst,
                                 std::span<const VkBufferImageCopy> regions) {
  dev->vkCmdCopyImageToBuffer(cmd, src, src_layout, dst, static_cast<std::uint32_t>(regions.size()),
                              regions.data());
}

inline void CmdCopyImageToBuffer(const Device &dev, VkCommandBuffer cmd, VkImage src,
                                 VkImageLayout src_layout, VkBuffer dst,
                                 const VkBufferImageCopy &region) {
  const std::array<VkBufferImageCopy, 1> regions = {region};
  CmdCopyImageToBuffer(dev, cmd, src, src_layout, dst, regions);
}

inline void CmdBlitImage(const Device &dev, VkCommandBuffer cmd, VkImage src,
                         VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout,
                         std::span<const VkImageBlit> regions, VkFilter filter) {
  dev->vkCmdBlitImage(cmd, src, src_layout, dst, dst_layout,
                      static_cast<std::uint32_t>(regions.size()), regions.data(), filter);
}

inline void CmdBlitImage(const Device &dev, VkCommandBuffer cmd, VkImage src,
                         VkImageLayout src_layout, VkImage dst, VkImageLayout dst_layout,
                         const VkImageBlit &region, VkFilter filter) {
  const std::array<VkImageBlit, 1> regions = {region};
  CmdBlitImage(dev, cmd, src, src_layout, dst, dst_layout, regions, filter);
}

inline void CmdBindPipeline(const Device &dev, VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                            VkPipeline pipeline) {
  dev->vkCmdBindPipeline(cmd, bind_point, pipeline);
}

inline void CmdFillBuffer(const Device &dev, VkCommandBuffer cmd, VkBuffer buffer,
                          VkDeviceSize offset, VkDeviceSize size, std::uint32_t data) {
  dev->vkCmdFillBuffer(cmd, buffer, offset, size, data);
}

inline void CmdDraw(const Device &dev, VkCommandBuffer cmd, std::uint32_t vertex_count,
                    std::uint32_t instance_count = 1, std::uint32_t first_vertex = 0,
                    std::uint32_t first_instance = 0) {
  dev->vkCmdDraw(cmd, vertex_count, instance_count, first_vertex, first_instance);
}

inline void CmdDrawIndexed(const Device &dev, VkCommandBuffer cmd, std::uint32_t index_count,
                           std::uint32_t instance_count = 1, std::uint32_t first_index = 0,
                           std::int32_t vertex_offset = 0, std::uint32_t first_instance = 0) {
  dev->vkCmdDrawIndexed(cmd, index_count, instance_count, first_index, vertex_offset,
                        first_instance);
}

inline void CmdDrawIndexedIndirectCount(const Device &dev, VkCommandBuffer cmd, VkBuffer buffer,
                                        VkDeviceSize offset, VkBuffer count_buffer,
                                        VkDeviceSize count_offset, std::uint32_t max_draw_count,
                                        std::uint32_t stride) {
  dev->vkCmdDrawIndexedIndirectCount(cmd, buffer, offset, count_buffer, count_offset,
                                     max_draw_count, stride);
}

inline void CmdDispatch(const Device &dev, VkCommandBuffer cmd, std::uint32_t group_count_x,
                        std::uint32_t group_count_y = 1, std::uint32_t group_count_z = 1) {
  dev->vkCmdDispatch(cmd, group_count_x, group_count_y, group_count_z);
}

// ---------------------------------------------------------------------------
// Dynamic state helpers.
// ---------------------------------------------------------------------------

inline void CmdSetViewport(const Device &dev, VkCommandBuffer cmd, std::uint32_t first_viewport,
                           std::span<const VkViewport> viewports) {
  dev->vkCmdSetViewport(cmd, first_viewport, static_cast<std::uint32_t>(viewports.size()),
                        viewports.data());
}

inline void CmdSetScissor(const Device &dev, VkCommandBuffer cmd, std::uint32_t first_scissor,
                          std::span<const VkRect2D> scissors) {
  dev->vkCmdSetScissor(cmd, first_scissor, static_cast<std::uint32_t>(scissors.size()),
                       scissors.data());
}

inline void CmdSetViewportWithCount(const Device &dev, VkCommandBuffer cmd,
                                    std::span<const VkViewport> viewports) {
  dev->vkCmdSetViewportWithCount(cmd, static_cast<std::uint32_t>(viewports.size()),
                                 viewports.data());
}

inline void CmdSetScissorWithCount(const Device &dev, VkCommandBuffer cmd,
                                   std::span<const VkRect2D> scissors) {
  dev->vkCmdSetScissorWithCount(cmd, static_cast<std::uint32_t>(scissors.size()), scissors.data());
}

inline void CmdSetViewportScissor(const Device &dev, VkCommandBuffer cmd, VkExtent2D extent) {
  const std::array<VkViewport, 1> viewports = {VkViewport{
      .x = 0.0F,
      .y = 0.0F,
      .width = static_cast<float>(extent.width),
      .height = static_cast<float>(extent.height),
      .minDepth = 0.0F,
      .maxDepth = 1.0F,
  }};
  const std::array<VkRect2D, 1> scissors = {VkRect2D{
      .offset = {0, 0},
      .extent = extent,
  }};
  CmdSetViewport(dev, cmd, 0, viewports);
  CmdSetScissor(dev, cmd, 0, scissors);
}

inline void CmdSetCullMode(const Device &dev, VkCommandBuffer cmd, VkCullModeFlags cull_mode) {
  dev->vkCmdSetCullMode(cmd, cull_mode);
}

inline void CmdSetFrontFace(const Device &dev, VkCommandBuffer cmd, VkFrontFace front_face) {
  dev->vkCmdSetFrontFace(cmd, front_face);
}

inline void CmdSetPrimitiveTopology(const Device &dev, VkCommandBuffer cmd,
                                    VkPrimitiveTopology topology) {
  dev->vkCmdSetPrimitiveTopology(cmd, topology);
}

inline void CmdSetDepthTestEnable(const Device &dev, VkCommandBuffer cmd, bool enable) {
  dev->vkCmdSetDepthTestEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetDepthWriteEnable(const Device &dev, VkCommandBuffer cmd, bool enable) {
  dev->vkCmdSetDepthWriteEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetDepthCompareOp(const Device &dev, VkCommandBuffer cmd, VkCompareOp compare_op) {
  dev->vkCmdSetDepthCompareOp(cmd, compare_op);
}

inline void CmdSetDepthBoundsTestEnable(const Device &dev, VkCommandBuffer cmd, bool enable) {
  dev->vkCmdSetDepthBoundsTestEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetDepthBounds(const Device &dev, VkCommandBuffer cmd, float min_depth_bounds,
                              float max_depth_bounds) {
  dev->vkCmdSetDepthBounds(cmd, min_depth_bounds, max_depth_bounds);
}

inline void CmdSetStencilTestEnable(const Device &dev, VkCommandBuffer cmd, bool enable) {
  dev->vkCmdSetStencilTestEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetStencilOp(const Device &dev, VkCommandBuffer cmd, VkStencilFaceFlags face_mask,
                            VkStencilOp fail_op, VkStencilOp pass_op, VkStencilOp depth_fail_op,
                            VkCompareOp compare_op) {
  dev->vkCmdSetStencilOp(cmd, face_mask, fail_op, pass_op, depth_fail_op, compare_op);
}

inline void CmdSetStencilCompareMask(const Device &dev, VkCommandBuffer cmd,
                                     VkStencilFaceFlags face_mask, std::uint32_t compare_mask) {
  dev->vkCmdSetStencilCompareMask(cmd, face_mask, compare_mask);
}

inline void CmdSetStencilWriteMask(const Device &dev, VkCommandBuffer cmd,
                                   VkStencilFaceFlags face_mask, std::uint32_t write_mask) {
  dev->vkCmdSetStencilWriteMask(cmd, face_mask, write_mask);
}

inline void CmdSetStencilReference(const Device &dev, VkCommandBuffer cmd,
                                   VkStencilFaceFlags face_mask, std::uint32_t reference) {
  dev->vkCmdSetStencilReference(cmd, face_mask, reference);
}

inline void CmdSetRasterizerDiscardEnable(const Device &dev, VkCommandBuffer cmd, bool enable) {
  dev->vkCmdSetRasterizerDiscardEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetDepthBiasEnable(const Device &dev, VkCommandBuffer cmd, bool enable) {
  dev->vkCmdSetDepthBiasEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetDepthBias(const Device &dev, VkCommandBuffer cmd, float constant_factor,
                            float clamp, float slope_factor) {
  dev->vkCmdSetDepthBias(cmd, constant_factor, clamp, slope_factor);
}

inline void CmdSetPrimitiveRestartEnable(const Device &dev, VkCommandBuffer cmd, bool enable) {
  dev->vkCmdSetPrimitiveRestartEnable(cmd, enable ? VK_TRUE : VK_FALSE);
}

inline void CmdSetLineWidth(const Device &dev, VkCommandBuffer cmd, float line_width) {
  dev->vkCmdSetLineWidth(cmd, line_width);
}

inline void CmdSetBlendConstants(const Device &dev, VkCommandBuffer cmd,
                                 const std::array<float, 4> &blend_constants) {
  dev->vkCmdSetBlendConstants(cmd, blend_constants.data());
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

inline void CmdSetVertexInput(const Device &dev, VkCommandBuffer cmd,
                              std::span<const VkVertexInputBindingDescription2EXT> bindings,
                              std::span<const VkVertexInputAttributeDescription2EXT> attributes) {
  dev->vkCmdSetVertexInputEXT(cmd, static_cast<std::uint32_t>(bindings.size()), bindings.data(),
                              static_cast<std::uint32_t>(attributes.size()), attributes.data());
}

inline void CmdBindVertexBuffers(const Device &dev, VkCommandBuffer cmd,
                                 std::uint32_t first_binding, std::span<const VkBuffer> buffers,
                                 std::span<const VkDeviceSize> offsets) {
  VKW_ASSERT(buffers.size() == offsets.size());
  dev->vkCmdBindVertexBuffers(cmd, first_binding, static_cast<std::uint32_t>(buffers.size()),
                              buffers.data(), offsets.data());
}

// Binds a single vertex buffer and offset. Strides come from the pipeline's
// static vertex input state or from the dynamic vertex input state set with
// CmdSetVertexInput().
inline void CmdBindVertexBuffer(const Device &dev, VkCommandBuffer cmd, std::uint32_t binding,
                                VkBuffer buffer, VkDeviceSize offset = 0) {
  const std::array<VkBuffer, 1> buffers = {buffer};
  const std::array<VkDeviceSize, 1> offsets = {offset};
  CmdBindVertexBuffers(dev, cmd, binding, buffers, offsets);
}

inline void CmdBindVertexBuffers2(const Device &dev, VkCommandBuffer cmd,
                                  std::uint32_t first_binding, std::span<const VkBuffer> buffers,
                                  std::span<const VkDeviceSize> offsets,
                                  std::span<const VkDeviceSize> sizes = {},
                                  std::span<const VkDeviceSize> strides = {}) {
  VKW_ASSERT(buffers.size() == offsets.size());
  VKW_ASSERT(sizes.empty() || sizes.size() == buffers.size());
  VKW_ASSERT(strides.empty() || strides.size() == buffers.size());
  dev->vkCmdBindVertexBuffers2(cmd, first_binding, static_cast<std::uint32_t>(buffers.size()),
                               buffers.data(), offsets.data(),
                               sizes.empty() ? nullptr : sizes.data(),
                               strides.empty() ? nullptr : strides.data());
}

// vkCmdBindVertexBuffers2 with explicit size and stride. Using a dynamic stride
// requires VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE on the bound pipeline.
inline void CmdBindVertexBuffer2(const Device &dev, VkCommandBuffer cmd, std::uint32_t binding,
                                 VkBuffer buffer, VkDeviceSize offset = 0,
                                 VkDeviceSize size = VK_WHOLE_SIZE, VkDeviceSize stride = 0) {
  const std::array<VkBuffer, 1> buffers = {buffer};
  const std::array<VkDeviceSize, 1> offsets = {offset};
  const std::array<VkDeviceSize, 1> sizes = {size};
  const std::array<VkDeviceSize, 1> strides = {stride};
  CmdBindVertexBuffers2(dev, cmd, binding, buffers, offsets, sizes, strides);
}

// vkCmdBindIndexBuffer2 (maintenance5 / Vulkan 1.4 core) with explicit size.
inline void CmdBindIndexBuffer(const Device &dev, VkCommandBuffer cmd, VkBuffer buffer,
                               VkDeviceSize offset, VkDeviceSize size, VkIndexType index_type) {
  dev->vkCmdBindIndexBuffer2(cmd, buffer, offset, size, index_type);
}

// ---------------------------------------------------------------------------
// Push constants and push descriptors (push descriptors are core in 1.4).
// ---------------------------------------------------------------------------

inline void CmdPushConstants(const Device &dev, VkCommandBuffer cmd, VkPipelineLayout layout,
                             VkShaderStageFlags stages, std::span<const std::byte> data,
                             std::uint32_t offset = 0) {
  dev->vkCmdPushConstants(cmd, layout, stages, offset, static_cast<std::uint32_t>(data.size()),
                          data.data());
}

template <typename T>
inline void CmdPushConstants(const Device &dev, VkCommandBuffer cmd, VkPipelineLayout layout,
                             VkShaderStageFlags stages, const T &value, std::uint32_t offset = 0) {
  dev->vkCmdPushConstants(cmd, layout, stages, offset, static_cast<std::uint32_t>(sizeof(T)),
                          &value);
}

inline void CmdPushDescriptors(const Device &dev, VkCommandBuffer cmd,
                               VkPipelineBindPoint bind_point, VkPipelineLayout layout,
                               std::uint32_t set, std::span<const VkWriteDescriptorSet> writes) {
  dev->vkCmdPushDescriptorSet(cmd, bind_point, layout, set,
                              static_cast<std::uint32_t>(writes.size()), writes.data());
}

// Binds one allocated descriptor set (no dynamic offsets).
inline void CmdBindDescriptorSet(const Device &dev, VkCommandBuffer cmd,
                                 VkPipelineBindPoint bind_point, VkPipelineLayout layout,
                                 std::uint32_t set, const DescriptorSet &descriptor_set) {
  const VkDescriptorSet handle = descriptor_set.Handle();
  dev->vkCmdBindDescriptorSets(cmd, bind_point, layout, set, 1, &handle, 0, nullptr);
}

}  // namespace vkw

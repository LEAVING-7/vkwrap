#include <array>
#include <cstdint>
#include <cstdio>

#include "vkw/Allocator.hpp"
#include "vkw/Assert.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Device.hpp"
#include "vkw/Instance.hpp"
#include "vkw/RenderGraph.hpp"

#include <volk.h>

namespace {

struct FenceGuard {
  const vkw::Device *dev = nullptr;
  VkFence fence = VK_NULL_HANDLE;

  ~FenceGuard() {
    if (dev != nullptr && fence != VK_NULL_HANDLE) {
      dev->DevTable().vkDestroyFence(dev->Handle(), fence, nullptr);
    }
  }
};

}  // namespace

auto main() -> int {
  vkw::Instance instance;
  if (instance.Init(vkw::InstanceCreateInfo{.app_name = "vkw_render_graph"}) != VK_SUCCESS) {
    return 1;
  }
  vkw::Device device;
  if (device.Init(instance, vkw::DeviceCreateInfo{}) != VK_SUCCESS) {
    return 1;
  }
  vkw::Allocator allocator;
  if (allocator.Init(device) != VK_SUCCESS) {
    return 1;
  }

  constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_UNORM;
  constexpr VkExtent2D kExtent{64, 32};
  constexpr std::uint32_t kPixelBytes = 4;
  constexpr VkDeviceSize kReadbackSize =
      static_cast<VkDeviceSize>(kExtent.width) * kExtent.height * kPixelBytes;

  vkw::Image output_image = allocator.CreateImage(
      vkw::MakeImageCreateInfo2D(kFormat, kExtent,
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                                     | VK_IMAGE_USAGE_SAMPLED_BIT));
  if (!output_image) {
    vkw::ReportError("failed to create output image");
    return 1;
  }
  vkw::ImageView output_view = allocator.CreateImageView(
      vkw::MakeImageViewCreateInfo2D(output_image.Handle(), kFormat, VK_IMAGE_ASPECT_COLOR_BIT));
  if (!output_view) {
    vkw::ReportError("failed to create output image view");
    return 1;
  }
  vkw::Buffer readback = allocator.CreateBuffer(vkw::BufferDesc{
      .size = kReadbackSize,
      .usage = VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
      .memory_usage = VMA_MEMORY_USAGE_AUTO,
      .flags = static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT)
               | static_cast<VmaAllocationCreateFlags>(VMA_ALLOCATION_CREATE_MAPPED_BIT),
  });
  if (!readback) {
    vkw::ReportError("failed to create readback buffer");
    return 1;
  }

  vkw::CommandPool pool;
  if (pool.Init(device, device.GraphicsQueue().family_index) != VK_SUCCESS) {
    return 1;
  }
  const VkCommandBuffer cmd = pool.Allocate();
  FenceGuard fence{.dev = &device, .fence = vkw::CreateVkFence(device)};
  if (cmd == VK_NULL_HANDLE || fence.fence == VK_NULL_HANDLE) {
    return 1;
  }

  // The graph must be destroyed before the allocator, so declare it after it.
  vkw::RenderGraph graph;
  graph.BeginFrame();

  const vkw::ImageHandle output = graph.ImportFrameImage(
      vkw::RenderImageDesc{
          .name = "output",
          .format = kFormat,
          .extent = kExtent,
          .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
          .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                   | VK_IMAGE_USAGE_SAMPLED_BIT,
      },
      output_image.Handle(), output_view.Handle(), VK_IMAGE_LAYOUT_UNDEFINED);

  const vkw::BufferHandle readback_handle = graph.ImportBuffer(
      vkw::RenderBufferDesc{
          .name = "readback",
          .size = kReadbackSize,
          .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      },
      readback.Handle());

  // Graph-owned transient image: usage (TRANSFER_DST | TRANSFER_SRC) and
  // barriers are inferred from the accesses below.
  const vkw::ImageHandle hdr = graph.CreateImage(vkw::RenderImageDesc{
      .name = "hdr",
      .format = kFormat,
      .extent = kExtent,
      .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
  });

  graph.AddPass("clear", [&](vkw::PassBuilder &pass) {
    pass.Write(hdr, vkw::ImageAccess{
                        .stage = vkw::stage::kClear,
                        .access = vkw::access::kTransferWrite,
                        .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    });
    pass.Record([&](vkw::PassContext &ctx) {
      const VkClearColorValue color{.float32 = {0.25F, 0.5F, 0.75F, 1.0F}};
      const VkImageSubresourceRange range{
          .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
          .baseMipLevel = 0,
          .levelCount = 1,
          .baseArrayLayer = 0,
          .layerCount = 1,
      };
      ctx.Device()->vkCmdClearColorImage(ctx.Cmd(), ctx.Image(hdr),
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
    });
  });

  graph.AddPass("copy", [&](vkw::PassBuilder &pass) {
    pass.Read(hdr, vkw::ImageAccess{
                       .stage = vkw::stage::kCopy,
                       .access = vkw::access::kTransferRead,
                       .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   });
    pass.Write(output, vkw::ImageAccess{
                           .stage = vkw::stage::kCopy,
                           .access = vkw::access::kTransferWrite,
                           .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       });
    pass.Record([&](vkw::PassContext &ctx) {
      const VkImageCopy region{
          .srcSubresource =
              {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .mipLevel = 0,
                  .baseArrayLayer = 0,
                  .layerCount = 1,
              },
          .srcOffset = {0, 0, 0},
          .dstSubresource =
              {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .mipLevel = 0,
                  .baseArrayLayer = 0,
                  .layerCount = 1,
              },
          .dstOffset = {0, 0, 0},
          .extent = {kExtent.width, kExtent.height, 1},
      };
      ctx.Device()->vkCmdCopyImage(ctx.Cmd(), ctx.Image(hdr), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   ctx.Image(output), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &region);
    });
  });

  graph.AddPass("readback", [&](vkw::PassBuilder &pass) {
    pass.Read(output, vkw::ImageAccess{
                          .stage = vkw::stage::kCopy,
                          .access = vkw::access::kTransferRead,
                          .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      });
    pass.Write(readback_handle, vkw::BufferAccess{
                                    .stage = vkw::stage::kCopy,
                                    .access = vkw::access::kTransferWrite,
                                });
    pass.Record([&](vkw::PassContext &ctx) {
      const VkBufferImageCopy region{
          .bufferOffset = 0,
          .bufferRowLength = 0,
          .bufferImageHeight = 0,
          .imageSubresource =
              {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .mipLevel = 0,
                  .baseArrayLayer = 0,
                  .layerCount = 1,
              },
          .imageOffset = {0, 0, 0},
          .imageExtent = {kExtent.width, kExtent.height, 1},
      };
      ctx.Device()->vkCmdCopyImageToBuffer(ctx.Cmd(), ctx.Image(output),
                                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           ctx.Buffer(readback_handle), 1, &region);
    });
  });

  graph.ReleaseImage(output, VK_IMAGE_LAYOUT_GENERAL);

  if (!graph.Compile()) {
    std::fprintf(stderr, "render graph compile failed: %.*s\n",
                 static_cast<int>(graph.LastError().size()), graph.LastError().data());
    return 1;
  }
  std::printf("%s", graph.Dump().c_str());

  bool record_ok = true;
  const VkResult submit = vkw::ImmediateSubmit(
      device, device.GraphicsQueue(), pool, cmd, fence.fence, [&](VkCommandBuffer command_buffer) {
        record_ok = graph.Record(command_buffer, device, &allocator);
      });
  if (submit != VK_SUCCESS || !record_ok) {
    std::fprintf(stderr, "render graph record failed: %.*s\n",
                 static_cast<int>(graph.LastError().size()), graph.LastError().data());
    return 1;
  }

  if (!readback.Invalidate()) {
    vkw::ReportError("failed to invalidate readback buffer");
    return 1;
  }
  const auto *pixels = static_cast<const std::uint8_t *>(readback.Mapped());
  if (pixels == nullptr) {
    vkw::ReportError("readback buffer is not mapped");
    return 1;
  }
  std::printf("readback pixel[0] RGBA: (%u, %u, %u, %u)\n", static_cast<unsigned>(pixels[0]),
              static_cast<unsigned>(pixels[1]), static_cast<unsigned>(pixels[2]),
              static_cast<unsigned>(pixels[3]));

  constexpr std::array<int, 4> kExpected = {64, 128, 191, 255};
  for (std::size_t i = 0; i < kExpected.size(); ++i) {
    if (static_cast<int>(pixels[i]) < kExpected[i] - 2
        || static_cast<int>(pixels[i]) > kExpected[i] + 2) {
      vkw::ReportError("unexpected clear color at channel {}: got {}, expected ~{}", i,
                       static_cast<int>(pixels[i]), kExpected[i]);
      return 1;
    }
  }
  std::printf("render graph example ok\n");
  return 0;
}

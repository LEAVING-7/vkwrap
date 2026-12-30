#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "vkw/Device.hpp"
#include "vkw/Enum.hpp"
#include "vkw/SlotPool.hpp"

#include <volk.h>

namespace vkw {

class Allocator;

// RPS-style render graph compiler and recorder built on Vulkan
// synchronization2 and vkw::Allocator.
//
// The graph separates compilation from recording:
//
//   BeginFrame
//     ImportImage / ImportBuffer        persistent resources (cross-frame state)
//     ImportFrameImage/ImportFrameBuffer per-frame external resources
//     CreateImage / CreateBuffer        transient graph-owned resources
//     AddPass(name, setup)              declare reads/writes with Vulkan sync2
//     ReleaseImage(swapchain, PRESENT)  final external layout
//   Compile                              DAG + schedule + cull + lifetime + barriers
//   Record                               emit synchronization2 barriers + callbacks
//
// Passes declare plain Vulkan synchronization2 stage/access/layout values
// (vkw::stage::* / vkw::access::* provide short aliases), e.g.:
//
//   pass.Read(hdr, ImageAccess{
//                       .stage = vkw::stage::kFragmentShader,
//                       .access = vkw::access::kShaderRead,
//                       .layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
//
// The compiler lowers declarations into per-subresource hazards and barrier
// batches. Pointers returned by PassContext stay valid for the duration of one
// Record call only. The RenderPass / dynamic-rendering scope is owned by the
// pass callback, not by the graph.

// Typed generational handles backed by vkw::SlotPool. A default-constructed
// handle is invalid; releasing a resource invalidates all outstanding copies.
struct ImageTag;
struct BufferTag;
using ImageHandle = SlotPool<ImageTag>::Handle;
using BufferHandle = SlotPool<BufferTag>::Handle;

enum class ResourceKind : std::uint8_t {
  Image,
  Buffer,
};

enum class ResourceOrigin : std::uint8_t {
  Persistent,  // imported once, survives BeginFrame
  Frame,       // imported per frame, state starts at initial_layout
  Transient,   // created per frame, owned by the graph
};

// ---------------------------------------------------------------------------
// Vulkan synchronization2 access declarations
// ---------------------------------------------------------------------------

[[nodiscard]]
constexpr auto IsWriteAccess(VkAccessFlags2 access) -> bool {
  return (access
          & (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
             | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
             | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT
             | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT))
         != 0;
}

[[nodiscard]]
constexpr auto HasReadAccess(VkAccessFlags2 access) -> bool {
  return (access
          & (VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT
             | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT
             | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT
             | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
             | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
             | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_HOST_READ_BIT
             | VK_ACCESS_2_MEMORY_READ_BIT))
         != 0;
}

inline constexpr std::uint32_t kAllMipLevels = 0xFFFFFFFFu;
inline constexpr std::uint32_t kAllArrayLayers = 0xFFFFFFFFu;

// Image subresource selection, used for per-mip/per-layer state tracking and
// barrier emission. Defaults to the whole image.
struct SubresourceRange {
  std::uint32_t base_mip = 0;
  std::uint32_t mip_count = kAllMipLevels;
  std::uint32_t base_layer = 0;
  std::uint32_t layer_count = kAllArrayLayers;

  [[nodiscard]]
  static constexpr auto Full() -> SubresourceRange {
    return {};
  }

  [[nodiscard]]
  static constexpr auto Mip(std::uint32_t base, std::uint32_t count = 1) -> SubresourceRange {
    return {base, count, 0, kAllArrayLayers};
  }

  [[nodiscard]]
  static constexpr auto Layer(std::uint32_t base, std::uint32_t count = 1) -> SubresourceRange {
    return {0, kAllMipLevels, base, count};
  }
};

struct ImageAccess {
  VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
  VkAccessFlags2 access = VK_ACCESS_2_NONE;
  // Layout of the image during this access; must not be VK_IMAGE_LAYOUT_UNDEFINED.
  VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
  SubresourceRange range{};

  [[nodiscard]]
  auto WithRange(SubresourceRange range_in) const -> ImageAccess {
    auto copy = *this;
    copy.range = range_in;
    return copy;
  }

  [[nodiscard]]
  auto WithLayout(VkImageLayout layout_in) const -> ImageAccess {
    auto copy = *this;
    copy.layout = layout_in;
    return copy;
  }
};

struct BufferAccess {
  VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
  VkAccessFlags2 access = VK_ACCESS_2_NONE;
};

// ---------------------------------------------------------------------------
// Resource descriptions
// ---------------------------------------------------------------------------

struct RenderImageDesc {
  std::string name;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{};
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  // 0: inferred from the accesses of the resource (transient resources only).
  VkImageUsageFlags usage = 0;
  std::uint32_t mip_levels = 1;
  std::uint32_t array_layers = 1;
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
};

struct RenderBufferDesc {
  std::string name;
  VkDeviceSize size = 0;
  // 0: inferred from the accesses of the resource (transient resources only).
  VkBufferUsageFlags usage = 0;
};

struct CompileOptions {
  // Keep declaration order whenever the dependency DAG allows it.
  bool keep_program_order = true;
  // Remove passes that do not contribute to a persistent/frame/released
  // output and are not marked SideEffect().
  bool enable_dead_code_elimination = true;
};

struct RecordOptions {
  bool debug_labels = true;
};

// ---------------------------------------------------------------------------
// Compiled plan introspection (Dump / tests / tools)
// ---------------------------------------------------------------------------

struct BarrierPlan {
  std::string resource;
  ResourceKind kind = ResourceKind::Image;
  VkPipelineStageFlags2 src_stage = 0;
  VkAccessFlags2 src_access = 0;
  VkPipelineStageFlags2 dst_stage = 0;
  VkAccessFlags2 dst_access = 0;
  VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  SubresourceRange range{};
};

struct PassPlan {
  std::string name;
  std::uint32_t declaration_index = 0;
  bool side_effect = false;
  std::vector<BarrierPlan> barriers_before;
};

struct ResourcePlan {
  std::string name;
  ResourceKind kind = ResourceKind::Image;
  ResourceOrigin origin = ResourceOrigin::Transient;
  bool used = false;
  // Indices into GraphPlan::passes, inclusive.
  std::uint32_t first_pass = 0;
  std::uint32_t last_pass = 0;
};

struct GraphPlan {
  // Live passes in scheduled order.
  std::vector<PassPlan> passes;
  // Pass names removed by dead code elimination.
  std::vector<std::string> eliminated_passes;
  // All resources registered this frame (plus persistent resources).
  std::vector<ResourcePlan> resources;
  // Final external transitions requested with ReleaseImage().
  std::vector<BarrierPlan> release_barriers;
  std::uint32_t total_barriers = 0;
};

namespace detail {
struct RenderGraphImpl;
}

class PassContext final {
 public:
  [[nodiscard]]
  auto Cmd() const -> VkCommandBuffer;
  [[nodiscard]]
  auto Device() const -> const vkw::Device &;

  [[nodiscard]]
  auto Image(ImageHandle image) const -> VkImage;
  [[nodiscard]]
  auto ImageView(ImageHandle image) const -> VkImageView;
  [[nodiscard]]
  auto ImageDesc(ImageHandle image) const -> const vkw::RenderImageDesc &;
  [[nodiscard]]
  auto Extent(ImageHandle image) const -> VkExtent2D;

  [[nodiscard]]
  auto Buffer(BufferHandle buffer) const -> VkBuffer;
  [[nodiscard]]
  auto BufferAddress(BufferHandle buffer) const -> VkDeviceAddress;
  [[nodiscard]]
  auto BufferDesc(BufferHandle buffer) const -> const vkw::RenderBufferDesc &;

 private:
  friend struct detail::RenderGraphImpl;

  PassContext(detail::RenderGraphImpl &impl, VkCommandBuffer cmd, const vkw::Device &device);

  detail::RenderGraphImpl *impl_ = nullptr;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  const vkw::Device *device_ = nullptr;
};

class PassBuilder final {
 public:
  // Read / Write / ReadWrite describe the hazard kind. Access flags must match:
  // Read takes read-only flags, Write requires a write flag, ReadWrite requires
  // both a read and a write flag.
  auto Read(ImageHandle image, ImageAccess access) -> PassBuilder &;
  auto Write(ImageHandle image, ImageAccess access) -> PassBuilder &;
  auto ReadWrite(ImageHandle image, ImageAccess access) -> PassBuilder &;

  auto Read(BufferHandle buffer, BufferAccess access) -> PassBuilder &;
  auto Write(BufferHandle buffer, BufferAccess access) -> PassBuilder &;
  auto ReadWrite(BufferHandle buffer, BufferAccess access) -> PassBuilder &;

  auto Record(std::function<void(PassContext &)> callback) -> PassBuilder &;
  // Explicit ordering edge (resolved by pass name after all passes are added).
  auto After(std::string_view pass_name) -> PassBuilder &;
  // Keep the pass alive even if it has no side-effect-visible outputs.
  auto SideEffect() -> PassBuilder &;

 private:
  friend class RenderGraph;
  friend struct detail::RenderGraphImpl;

  PassBuilder(detail::RenderGraphImpl &impl, std::uint32_t pass_index);

  detail::RenderGraphImpl *impl_ = nullptr;
  std::uint32_t pass_index_ = 0;
};

class RenderGraph final {
 public:
  RenderGraph();
  ~RenderGraph();
  RenderGraph(const RenderGraph &) = delete;
  auto operator=(const RenderGraph &) -> RenderGraph & = delete;

  // Starts a new frame: clears frame resources, passes and compiled plan.
  // Persistent resources and their cross-frame access state are preserved.
  void BeginFrame();

  // Persistent resources: imported once, kept across BeginFrame.
  auto ImportImage(RenderImageDesc desc, VkImage image, VkImageView view,
                   VkImageLayout initial_layout = VK_IMAGE_LAYOUT_GENERAL) -> ImageHandle;
  auto ImportBuffer(RenderBufferDesc desc, VkBuffer buffer, VkDeviceAddress address = 0)
      -> BufferHandle;
  // Rebinds a persistent resource (e.g. after resize) and resets its state.
  void UpdateImage(ImageHandle image, RenderImageDesc desc, VkImage handle, VkImageView view,
                   VkImageLayout initial_layout = VK_IMAGE_LAYOUT_GENERAL);
  void UpdateBuffer(BufferHandle buffer, RenderBufferDesc desc, VkBuffer handle,
                    VkDeviceAddress address = 0);

  // Per-frame external resources (e.g. the acquired swapchain image).
  auto ImportFrameImage(RenderImageDesc desc, VkImage image, VkImageView view,
                        VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED) -> ImageHandle;
  auto ImportFrameBuffer(RenderBufferDesc desc, VkBuffer buffer, VkDeviceAddress address = 0)
      -> BufferHandle;

  // Graph-owned transient resources. Created at Record() through the allocator
  // and resolved through PassContext. Their usage is inferred from accesses
  // when desc.usage is 0.
  // Note: this prototype pools transient resources by descriptor and reuses
  // entries across frames; RPS-style heap suballocation/aliasing is not
  // implemented yet (ResourcePlan lifetimes are exposed for that future
  // scheduler). Keep the graph alive until the allocator/device work completes.
  auto CreateImage(RenderImageDesc desc) -> ImageHandle;
  auto CreateBuffer(RenderBufferDesc desc) -> BufferHandle;

  void AddPass(std::string_view name, std::function<void(PassBuilder &)> setup);

  // Requests a final external layout transition after all passes (e.g.
  // swapchain -> PRESENT_SRC_KHR).
  void ReleaseImage(ImageHandle image,
                    VkImageLayout final_layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

  // Builds the dependency DAG from declared accesses, culls dead passes,
  // schedules live passes, computes resource lifetimes and the barrier plan
  // (including persistent cross-frame access state). Call once per frame.
  auto Compile(const CompileOptions &options = {}) -> bool;

  // Replays the compiled plan: emits synchronization2 barriers and invokes
  // pass callbacks. Transient resources require a non-null allocator.
  auto Record(VkCommandBuffer cmd, const vkw::Device &device, vkw::Allocator *allocator = nullptr,
              const RecordOptions &options = {}) -> bool;

  [[nodiscard]]
  auto Plan() const -> const GraphPlan &;

  // Human-readable pass order, lifetimes and barrier plan.
  [[nodiscard]]
  auto Dump() const -> std::string;

  [[nodiscard]]
  auto LastError() const -> std::string_view;

 private:
  std::unique_ptr<detail::RenderGraphImpl> impl_;
};

}  // namespace vkw

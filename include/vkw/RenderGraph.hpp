#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "vkw/Device.hpp"
#include "vkw/Enum.hpp"
#include "vkw/SlotPool.hpp"
#include "vkw/detail/SmallFunction.hpp"

#include <volk.h>

namespace vkw {

class Allocator;

// RPS-style render graph compiler and recorder built on Vulkan
// synchronization2 and vkw::Allocator.
//
// The graph separates compilation from recording:
//
//   BeginFrame[(completed_frame_index)]
//     ImportImage / ImportBuffer        persistent resources (cross-frame state)
//     ImportFrameImage/ImportFrameBuffer per-frame external resources
//     CreateImage / CreateBuffer        transient graph-owned resources
//     AddPass(name, setup)              declare reads/writes with Vulkan sync2
//     AddClear* / AddCopy* / AddResolve* built-in passes (optional)
//     ReleaseImage(swapchain, PRESENT)  final external layout
//     SetFinalLayout(image, layout)     opt-in automatic postamble transition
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
// A pass that declares ColorTarget()/DepthStencilTarget() gets a graph-managed
// dynamic rendering scope (implicit vkCmdBeginRendering/EndRendering around
// the callback, automatic viewport/scissor, loadOp/storeOp/clear/resolve from
// the declarations) unless CustomRendering() opts out. Passes without targets
// stay plain command callbacks. AddPass() accepts any callable and invokes it
// inline; PassBuilder::Record() stores callbacks in detail::SmallFunction
// (inline small-buffer storage with heap fallback for large captures),
// avoiding per-frame allocations for typical reference-capturing lambdas.
//
// Plan() exposes the compiled plan as structured data (pass accesses, resource
// metadata/effective usage, dependency edges, barriers, command batches);
// the GraphPlan snapshot is built lazily on Plan()/Dump()/DumpDot(). If the
// declared structure is identical to the previous compiled frame (handles and
// pass callbacks may change), Compile() reuses the cached topology (validation,
// DAG, DCE, schedule, usage inference and batches) and only recomputes the
// per-frame barriers. Dump()/DumpDot() render the plan as text or Graphviz DOT.
// PassBuilder::Queue()
// hints a queue slot; Compile groups consecutive same-queue passes into
// GraphPlan::batches with cross-queue wait_batches; RecordBatches() records
// each batch into its own command buffer (waits and submission remain the
// caller's responsibility).
//
// The compiler lowers declarations into per-subresource hazards and barrier
// batches (mip/layer, plus independent depth/stencil aspect tracking when an
// image has both). Pointers returned by PassContext stay valid for the
// duration of one Record call only. Transient resources are pooled by
// descriptor signature; entries used by frames that have not completed
// (BeginFrame(completed_frame)) are never reused.
//
// Semantic access helpers are available in vkw::image_access / vkw::buffer_access
// (e.g. image_access::SampledRead(), buffer_access::UniformRead()); raw sync2
// declarations remain supported. ImageAccess::view / BufferAccess::view declare
// per-access views (format/view type/components or buffer view format/range)
// created and cached by Record; PassContext::ImageView() returns the pass view.
// Devices are required to enable VK_EXT_load_store_op_none, so
// VK_ATTACHMENT_STORE_OP_NONE is always valid.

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

// Image subresource selection, used for per-mip/per-layer/per-aspect state
// tracking and barrier emission. Defaults to the whole image. `aspect` 0 means
// the image's aspect from RenderImageDesc; depth and stencil aspects are
// tracked/transitioned independently when an image has both.
struct SubresourceRange {
  std::uint32_t base_mip = 0;
  std::uint32_t mip_count = kAllMipLevels;
  std::uint32_t base_layer = 0;
  std::uint32_t layer_count = kAllArrayLayers;
  VkImageAspectFlags aspect = 0;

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

  [[nodiscard]]
  static constexpr auto Aspect(VkImageAspectFlags aspect_mask) -> SubresourceRange {
    return {0, kAllMipLevels, 0, kAllArrayLayers, aspect_mask};
  }

  [[nodiscard]]
  constexpr auto WithAspect(VkImageAspectFlags aspect_mask) const -> SubresourceRange {
    auto copy = *this;
    copy.aspect = aspect_mask;
    return copy;
  }
};

// Optional per-access image view override. Any non-default field makes the
// graph create a dedicated VkImageView for this access (cached per frame and
// destroyed once the frame has completed); `PassContext::ImageView(image)`
// returns it inside the pass. view_type == VK_IMAGE_VIEW_TYPE_MAX_ENUM infers
// the type from the image description and access range; format
// VK_FORMAT_UNDEFINED uses the image format.
struct ImageViewDesc {
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_MAX_ENUM;
  VkComponentMapping components{};
};

// Optional per-access buffer view. A non-UNDEFINED format makes the graph
// create a dedicated VkBufferView for this access, returned by
// PassContext::BufferView(buffer).
struct BufferViewDesc {
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkDeviceSize offset = 0;
  VkDeviceSize range = VK_WHOLE_SIZE;
};

struct ImageAccess {
  VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
  VkAccessFlags2 access = VK_ACCESS_2_NONE;
  // Layout of the image during this access; must not be VK_IMAGE_LAYOUT_UNDEFINED.
  VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
  SubresourceRange range{};
  ImageViewDesc view{};

  [[nodiscard]]
  constexpr auto WithRange(SubresourceRange range_in) const -> ImageAccess {
    auto copy = *this;
    copy.range = range_in;
    return copy;
  }

  [[nodiscard]]
  constexpr auto WithAspect(VkImageAspectFlags aspect_mask) const -> ImageAccess {
    auto copy = *this;
    copy.range = copy.range.WithAspect(aspect_mask);
    return copy;
  }

  [[nodiscard]]
  constexpr auto WithLayout(VkImageLayout layout_in) const -> ImageAccess {
    auto copy = *this;
    copy.layout = layout_in;
    return copy;
  }

  [[nodiscard]]
  constexpr auto WithView(ImageViewDesc view_in) const -> ImageAccess {
    auto copy = *this;
    copy.view = view_in;
    return copy;
  }
};

struct BufferAccess {
  VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
  VkAccessFlags2 access = VK_ACCESS_2_NONE;
  BufferViewDesc view{};

  [[nodiscard]]
  constexpr auto WithView(BufferViewDesc view_in) const -> BufferAccess {
    auto copy = *this;
    copy.view = view_in;
    return copy;
  }
};

// ---------------------------------------------------------------------------
// Semantic access helpers (additive convenience over raw stage/access/layout)
// ---------------------------------------------------------------------------

namespace image_access {

[[nodiscard]]
inline constexpr auto ColorAttachment(VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL)
    -> ImageAccess {
  return ImageAccess{.stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     .access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     .layout = layout};
}

[[nodiscard]]
inline constexpr auto ColorAttachmentReadWrite(VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL)
    -> ImageAccess {
  return ImageAccess{
      .stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
      .layout = layout};
}

[[nodiscard]]
inline constexpr auto DepthStencilAttachment(
    VkImageLayout layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL) -> ImageAccess {
  return ImageAccess{
      .stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
               | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .layout = layout,
  };
}

[[nodiscard]]
inline constexpr auto DepthStencilRead(
    VkImageLayout layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) -> ImageAccess {
  return ImageAccess{
      .stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
               | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
      .layout = layout,
  };
}

[[nodiscard]]
inline constexpr auto SampledRead(VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
    -> ImageAccess {
  return ImageAccess{
      .stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .layout = layout,
  };
}

[[nodiscard]]
inline constexpr auto StorageRead(VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) -> ImageAccess {
  return ImageAccess{
      .stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .layout = layout,
  };
}

[[nodiscard]]
inline constexpr auto StorageReadWrite(VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL)
    -> ImageAccess {
  return ImageAccess{
      .stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .layout = layout,
  };
}

[[nodiscard]]
inline constexpr auto TransferSrc(VkImageLayout layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    -> ImageAccess {
  return ImageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     .access = VK_ACCESS_2_TRANSFER_READ_BIT,
                     .layout = layout};
}

[[nodiscard]]
inline constexpr auto TransferDst(VkImageLayout layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
    -> ImageAccess {
  return ImageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     .access = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     .layout = layout};
}

}  // namespace image_access

namespace buffer_access {

[[nodiscard]]
inline constexpr auto UniformRead(
    VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
                                  | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) -> BufferAccess {
  return BufferAccess{.stage = stage, .access = VK_ACCESS_2_UNIFORM_READ_BIT};
}

[[nodiscard]]
inline constexpr auto StorageRead(
    VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
                                  | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) -> BufferAccess {
  return BufferAccess{.stage = stage, .access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
}

[[nodiscard]]
inline constexpr auto StorageReadWrite(
    VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
                                  | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) -> BufferAccess {
  return BufferAccess{
      .stage = stage,
      .access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
}

[[nodiscard]]
inline constexpr auto VertexRead() -> BufferAccess {
  return BufferAccess{.stage = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
                      .access = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT};
}

[[nodiscard]]
inline constexpr auto IndexRead() -> BufferAccess {
  return BufferAccess{.stage = VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT,
                      .access = VK_ACCESS_2_INDEX_READ_BIT};
}

[[nodiscard]]
inline constexpr auto IndirectRead() -> BufferAccess {
  return BufferAccess{.stage = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                      .access = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT};
}

[[nodiscard]]
inline constexpr auto TransferSrc() -> BufferAccess {
  return BufferAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                      .access = VK_ACCESS_2_TRANSFER_READ_BIT};
}

[[nodiscard]]
inline constexpr auto TransferDst() -> BufferAccess {
  return BufferAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                      .access = VK_ACCESS_2_TRANSFER_WRITE_BIT};
}

}  // namespace buffer_access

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
  // 3D images use `depth` as extent.depth (and must have array_layers == 1);
  // 1D images must have height == 1.
  VkImageType image_type = VK_IMAGE_TYPE_2D;
  std::uint32_t depth = 1;
  // Extra create flags for graph-owned transient images. Mutable-format /
  // cube-compatible / 2D-array-compatible bits needed by declared views are
  // added automatically on top of these.
  VkImageCreateFlags flags = 0;
  // Additional formats the image may be viewed with (mutable format); custom
  // access views may use the base format or one of these entries.
  std::vector<VkFormat> view_formats;
};

struct RenderBufferDesc {
  std::string name;
  VkDeviceSize size = 0;
  // 0: inferred from the accesses of the resource (transient resources only).
  VkBufferUsageFlags usage = 0;
};

// ---------------------------------------------------------------------------
// Graph-managed rendering scope (dynamic rendering)
// ---------------------------------------------------------------------------

// Optional resolve target for a graph-managed color or depth/stencil
// attachment (MSAA resolve). For depth/stencil resolve set `stage`/`access`
// to the depth/stencil resolve write scope (e.g. late fragment tests +
// depth/stencil attachment write).
struct ResolveTarget {
  ImageHandle image{};
  VkResolveModeFlagBits mode = VK_RESOLVE_MODE_AVERAGE_BIT;
  VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
  VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkAccessFlags2 access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
};

// Declares a graph-managed color attachment. Declaring the target also adds
// the corresponding write access (dependency edge + barrier planning) to the
// pass; the image does not need to be written with Write() separately.
struct ColorTargetDesc {
  VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
  // VK_ATTACHMENT_STORE_OP_NONE is always available: devices are required to
  // enable VK_EXT_load_store_op_none.
  VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_STORE;
  VkClearValue clear_value{};
  VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
  VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkAccessFlags2 access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
  ResolveTarget resolve{};
};

// Declares a graph-managed depth/stencil attachment. Like ColorTargetDesc it
// also adds the corresponding write access to the pass.
struct DepthStencilTargetDesc {
  VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
  // VK_ATTACHMENT_STORE_OP_NONE is always available: devices are required to
  // enable VK_EXT_load_store_op_none.
  VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_STORE;
  VkClearValue clear_value{};
  VkImageLayout layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
  VkPipelineStageFlags2 stage =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
  VkAccessFlags2 access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  ResolveTarget resolve{};
};

struct CompileOptions {
  // Keep declaration order whenever the dependency DAG allows it.
  bool keep_program_order = true;
  // Remove passes that do not contribute to a persistent/frame/released
  // output and are not marked SideEffect().
  bool enable_dead_code_elimination = true;
  // Opt-in transient memory aliasing: transient resources with disjoint
  // lifetimes are suballocated into shared memory blocks (and alias each
  // other's bytes) during Record. Requires a non-null allocator; resources are
  // recreated per frame and kept alive until the frame has completed.
  bool enable_memory_aliasing = false;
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

// Resolved access declaration of one live pass.
struct AccessPlan {
  std::string resource;
  ResourceKind kind = ResourceKind::Image;
  bool read = false;
  bool write = false;
  VkPipelineStageFlags2 stage = 0;
  VkAccessFlags2 access = 0;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  SubresourceRange range{};
};

struct PassPlan {
  std::string name;
  std::uint32_t declaration_index = 0;
  std::uint32_t queue_index = 0;
  bool side_effect = false;
  // True when the graph wraps the pass callback in a dynamic rendering scope
  // inferred from its declared color/depth targets.
  bool auto_rendering = false;
  std::vector<AccessPlan> accesses;
  std::vector<BarrierPlan> barriers_before;
};

// A contiguous run of scheduled passes assigned to one queue. `wait_batches`
// lists earlier batch indices on other queues that must be waited on (e.g.
// via semaphores) before this batch is submitted; dependencies inside the same
// queue rely on in-order queue submission.
struct BatchPlan {
  std::uint32_t queue_index = 0;
  // Indices into GraphPlan::passes, [first_pass, first_pass + pass_count).
  std::uint32_t first_pass = 0;
  std::uint32_t pass_count = 0;
  std::vector<std::uint32_t> wait_batches;
};

// Dependency edge between two live passes in the compiled DAG.
struct PassDependencyPlan {
  std::string from;
  std::string to;
  bool data = false;
  bool order = false;
};

struct ResourcePlan {
  std::string name;
  ResourceKind kind = ResourceKind::Image;
  ResourceOrigin origin = ResourceOrigin::Transient;
  bool used = false;
  // Indices into GraphPlan::passes, inclusive.
  std::uint32_t first_pass = 0;
  std::uint32_t last_pass = 0;
  // Image fields (kind == ResourceKind::Image).
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageType image_type = VK_IMAGE_TYPE_2D;
  VkExtent3D extent{};
  VkImageAspectFlags aspect = 0;
  std::uint32_t mip_levels = 1;
  std::uint32_t array_layers = 1;
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  VkImageCreateFlags create_flags = 0;
  // Buffer fields (kind == ResourceKind::Buffer).
  VkDeviceSize size = 0;
  // Effective usage flags after inference / validation.
  VkImageUsageFlags image_usage = 0;
  VkBufferUsageFlags buffer_usage = 0;
  // Populated after Record() when memory aliasing is enabled: resource size,
  // placement offset inside its shared memory block and whether its memory is
  // shared (aliased) with at least one other resource.
  VkDeviceSize memory_size = 0;
  VkDeviceSize memory_offset = 0;
  bool memory_aliased = false;
};

struct GraphPlan {
  // Live passes in scheduled order.
  std::vector<PassPlan> passes;
  // Pass names removed by dead code elimination.
  std::vector<std::string> eliminated_passes;
  // All resources registered this frame (plus persistent resources).
  std::vector<ResourcePlan> resources;
  // Command batches grouped by PassBuilder::Queue() (one batch when all passes
  // use the default queue 0).
  std::vector<BatchPlan> batches;
  // Dependency edges between live passes (data hazards and explicit order).
  std::vector<PassDependencyPlan> dependencies;
  // Final external transitions requested with ReleaseImage() / SetFinalLayout().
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
  // View declared through BufferAccess::view for the current pass, or
  // VK_NULL_HANDLE when the pass declared no buffer view for `buffer`.
  [[nodiscard]]
  auto BufferView(BufferHandle buffer) const -> VkBufferView;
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

  template <typename F>
  auto Record(F &&callback) -> PassBuilder & {
    return SetRecordImpl(detail::SmallFunction<void(PassContext &)>(std::forward<F>(callback)));
  }

  // Explicit ordering edge (resolved by pass name after all passes are added).
  auto After(std::string_view pass_name) -> PassBuilder &;
  // Keep the pass alive even if it has no side-effect-visible outputs.
  auto SideEffect() -> PassBuilder &;
  // Preferred submission queue slot for batching (default 0). Consecutive
  // scheduled passes with the same queue index form one BatchPlan.
  auto Queue(std::uint32_t queue_index) -> PassBuilder &;

  // Graph-managed rendering scope: declaring at least one color or
  // depth/stencil target makes the graph emit vkCmdBeginRendering /
  // vkCmdEndRendering around the pass callback, automatically set the
  // viewport/scissor to the render area (unless CustomViewportScissor() is
  // called) and drive loadOp/storeOp/clear/resolve through VkRenderingInfo.
  // The target declarations also register the pass's write accesses.
  auto ColorTarget(ImageHandle image, ColorTargetDesc desc = {}) -> PassBuilder &;
  auto DepthStencilTarget(ImageHandle image, DepthStencilTargetDesc desc = {}) -> PassBuilder &;
  // Explicit render area; defaults to the extent of the first declared target.
  auto RenderArea(VkRect2D area) -> PassBuilder &;
  // Escape hatch: keep the target declarations for barrier planning but let
  // the callback manage vkCmdBeginRendering/EndRendering itself.
  auto CustomRendering() -> PassBuilder &;
  // Escape hatch: do not emit automatic viewport/scissor state for the pass.
  auto CustomViewportScissor() -> PassBuilder &;

 private:
  friend class RenderGraph;
  friend struct detail::RenderGraphImpl;

  PassBuilder(detail::RenderGraphImpl &impl, std::uint32_t pass_index);
  auto SetRecordImpl(detail::SmallFunction<void(PassContext &)> callback) -> PassBuilder &;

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
  // This overload assumes all previous frames have completed on the GPU, so
  // transient pool entries may be reused immediately (same as before).
  void BeginFrame();

  // Starts a new frame while telling the graph the highest frame index whose
  // GPU work has finished (`completed_frame_index`, 0 when none; values are
  // the FrameIndex() of previously started frames). Transient resources last
  // used by a frame that has not completed are never reused, which makes
  // transient pooling safe with multiple frames in flight.
  void BeginFrame(std::uint64_t completed_frame_index);

  // Monotonic frame counter starting at 1 after the first BeginFrame(); 0
  // before any frame starts.
  [[nodiscard]]
  auto FrameIndex() const -> std::uint64_t;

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

  // Zero-heap setup overload for lambdas/function objects invoked inline while
  // declaring the pass.
  template <typename Setup, typename = std::enable_if_t<!std::is_same_v<
                                std::decay_t<Setup>, std::function<void(PassBuilder &)>>>>
  void AddPass(std::string_view name, Setup &&setup) {
    using Fn = std::decay_t<Setup>;
    Fn callable = std::forward<Setup>(setup);
    AddPassImpl(name, std::addressof(callable), [](void *context, PassBuilder &builder) {
      (*static_cast<Fn *>(context))(builder);
    });
  }

  // Requests a final external layout transition after all passes (e.g.
  // swapchain -> PRESENT_SRC_KHR).
  void ReleaseImage(ImageHandle image,
                    VkImageLayout final_layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

  // Opt-in automatic postamble: after all passes the graph transitions the
  // image (if it was used or its layout differs) to `final_layout`, exactly
  // like an implicit ReleaseImage(). Explicit ReleaseImage() for the same
  // image takes precedence. For persistent resources the final layout also
  // becomes the starting state of the next frame. `final_layout` must not be
  // VK_IMAGE_LAYOUT_UNDEFINED.
  void SetFinalLayout(ImageHandle image, VkImageLayout final_layout);

  // -------------------------------------------------------------------------
  // Built-in graph passes (declare accesses + record the Vulkan command).
  // -------------------------------------------------------------------------

  // Clears a color image / range to a color via vkCmdClearColorImage.
  void AddClearColorPass(std::string_view name, ImageHandle image, VkClearColorValue color,
                         SubresourceRange range = {});
  // Clears depth and/or stencil aspects via vkCmdClearDepthStencilImage.
  void AddClearDepthStencilPass(std::string_view name, ImageHandle image,
                                VkClearDepthStencilValue value,
                                VkImageAspectFlags aspects = VK_IMAGE_ASPECT_DEPTH_BIT
                                                             | VK_IMAGE_ASPECT_STENCIL_BIT,
                                SubresourceRange range = {});
  // Copies with vkCmdCopyImage (regions copied by value).
  void AddCopyImagePass(std::string_view name, ImageHandle src, ImageHandle dst,
                        std::span<const VkImageCopy> regions);
  void AddCopyImagePass(std::string_view name, ImageHandle src, ImageHandle dst,
                        const VkImageCopy &region);
  // Copies with vkCmdCopyBuffer.
  void AddCopyBufferPass(std::string_view name, BufferHandle src, BufferHandle dst,
                         std::span<const VkBufferCopy> regions);
  // Copies with vkCmdCopyImageToBuffer / vkCmdCopyBufferToImage.
  void AddCopyImageToBufferPass(std::string_view name, ImageHandle src, BufferHandle dst,
                                std::span<const VkBufferImageCopy> regions);
  void AddCopyBufferToImagePass(std::string_view name, BufferHandle src, ImageHandle dst,
                                std::span<const VkBufferImageCopy> regions);
  // Resolves with vkCmdResolveImage.
  void AddResolveImagePass(std::string_view name, ImageHandle src, ImageHandle dst,
                           std::span<const VkImageResolve> regions);

  // Builds the dependency DAG from declared accesses, culls dead passes,
  // schedules live passes, computes resource lifetimes and the barrier plan
  // (including persistent cross-frame access state). Call once per frame.
  auto Compile(const CompileOptions &options = {}) -> bool;

  // Replays the compiled plan: emits synchronization2 barriers and invokes
  // pass callbacks. Transient resources require a non-null allocator. Records
  // all passes in scheduled order into one command buffer (queue batches are
  // ignored; equivalently a single-queue submission).
  auto Record(VkCommandBuffer cmd, const vkw::Device &device, vkw::Allocator *allocator = nullptr,
              const RecordOptions &options = {}) -> bool;

  // Records each GraphPlan::batches entry into its own command buffer (size
  // must match plan.batches.size(); buffers must already be in recording
  // state). Passes in a batch are written to the batch's command buffer and
  // release barriers go to the last batch. Wait dependencies are exposed via
  // BatchPlan::wait_batches; cross-queue resource ownership/family handling
  // and actual submission remain the caller's responsibility (batches are
  // expected to run on queues of the same queue family or with caller-managed
  // ownership transfers).
  auto RecordBatches(std::span<const VkCommandBuffer> command_buffers, const vkw::Device &device,
                     vkw::Allocator *allocator = nullptr, const RecordOptions &options = {})
      -> bool;

  [[nodiscard]]
  auto Plan() const -> const GraphPlan &;

  // Human-readable pass order, lifetimes and barrier plan.
  [[nodiscard]]
  auto Dump() const -> std::string;

  // Graphviz DOT visualization of the compiled plan: passes, live resource
  // accesses (R/W edges) and DAG dependency edges.
  [[nodiscard]]
  auto DumpDot() const -> std::string;

  [[nodiscard]]
  auto LastError() const -> std::string_view;

 private:
  void AddPassImpl(std::string_view name, void *context,
                   void (*setup)(void *context, PassBuilder &builder));

  std::unique_ptr<detail::RenderGraphImpl> impl_;
};

}  // namespace vkw

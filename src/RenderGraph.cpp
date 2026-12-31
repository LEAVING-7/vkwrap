#include "vkw/RenderGraph.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <limits>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "vkw/Allocator.hpp"
#include "vkw/Commands.hpp"
#include "vkw/DebugUtils.hpp"

namespace vkw {
namespace detail {

namespace {

constexpr std::uint32_t kInvalidNode = 0xFFFFFFFFu;
constexpr std::uint32_t kMaxResourcesPerKind = 1024;

auto EmptyImageDesc() -> const RenderImageDesc & {
  static const RenderImageDesc desc{};
  return desc;
}

auto EmptyBufferDesc() -> const RenderBufferDesc & {
  static const RenderBufferDesc desc{};
  return desc;
}

auto ImageSupportsView(VkImageUsageFlags usage) -> bool {
  constexpr VkImageUsageFlags kViewUsage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
      | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
      | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
  return (usage & kViewUsage) != 0;
}

auto LayoutName(VkImageLayout layout) -> std::string_view {
  switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
      return "UNDEFINED";
    case VK_IMAGE_LAYOUT_GENERAL:
      return "GENERAL";
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      return "COLOR_ATTACHMENT_OPTIMAL";
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      return "DEPTH_STENCIL_ATTACHMENT_OPTIMAL";
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
      return "DEPTH_STENCIL_READ_ONLY_OPTIMAL";
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
      return "SHADER_READ_ONLY_OPTIMAL";
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
      return "TRANSFER_SRC_OPTIMAL";
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      return "TRANSFER_DST_OPTIMAL";
    case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
      return "DEPTH_ATTACHMENT_OPTIMAL";
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
      return "DEPTH_READ_ONLY_OPTIMAL";
    case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
      return "STENCIL_ATTACHMENT_OPTIMAL";
    case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
      return "STENCIL_READ_ONLY_OPTIMAL";
    case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return "DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL";
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      return "DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL";
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
      return "PRESENT_SRC_KHR";
    default:
      return "OTHER";
  }
}

auto KindName(ResourceKind kind) -> std::string_view {
  return kind == ResourceKind::Image ? "image" : "buffer";
}

auto IsIdentityComponents(const VkComponentMapping &mapping) -> bool {
  return mapping.r == VK_COMPONENT_SWIZZLE_IDENTITY && mapping.g == VK_COMPONENT_SWIZZLE_IDENTITY
         && mapping.b == VK_COMPONENT_SWIZZLE_IDENTITY
         && mapping.a == VK_COMPONENT_SWIZZLE_IDENTITY;
}

auto HasCustomImageView(const ImageViewDesc &view) -> bool {
  return view.format != VK_FORMAT_UNDEFINED || view.view_type != VK_IMAGE_VIEW_TYPE_MAX_ENUM
         || !IsIdentityComponents(view.components);
}

auto HasCustomBufferView(const BufferViewDesc &view) -> bool {
  return view.format != VK_FORMAT_UNDEFINED;
}

auto ImageAllowsViewFormat(const RenderImageDesc &desc, VkFormat format) -> bool {
  if (format == desc.format) {
    return true;
  }
  return std::find(desc.view_formats.begin(), desc.view_formats.end(), format)
         != desc.view_formats.end();
}

auto OriginName(ResourceOrigin origin) -> std::string_view {
  switch (origin) {
    case ResourceOrigin::Persistent:
      return "persistent";
    case ResourceOrigin::Frame:
      return "frame";
    case ResourceOrigin::Transient:
      return "transient";
  }
  return "?";
}

auto RequiredImageUsage(VkAccessFlags2 access, VkImageLayout layout) -> VkImageUsageFlags {
  VkImageUsageFlags usage = 0;
  if ((access & (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT))
      != 0) {
    usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  }
  if ((access
       & (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
          | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT))
      != 0) {
    usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  }
  if ((access & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT) != 0) {
    usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
  }
  if ((access & VK_ACCESS_2_TRANSFER_READ_BIT) != 0) {
    usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  }
  if ((access & VK_ACCESS_2_TRANSFER_WRITE_BIT) != 0) {
    usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  }
  if ((access
       & (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
          | VK_ACCESS_2_SHADER_WRITE_BIT))
      != 0) {
    usage |= VK_IMAGE_USAGE_STORAGE_BIT;
  }
  if ((access & VK_ACCESS_2_SHADER_SAMPLED_READ_BIT) != 0) {
    usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
  }
  if ((access & VK_ACCESS_2_SHADER_READ_BIT) != 0) {
    // SHADER_READ covers both sampled and storage reads; use the layout as a
    // hint when the caller did not specify usage explicitly.
    if (layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    } else if (layout == VK_IMAGE_LAYOUT_GENERAL) {
      usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
  }
  return usage;
}

auto RequiredBufferUsage(VkAccessFlags2 access, bool has_view = false) -> VkBufferUsageFlags {
  VkBufferUsageFlags usage = 0;
  constexpr VkAccessFlags2 kStorageShaderBits =
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  if (has_view) {
    if ((access
         & (VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT
            | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT))
        != 0) {
      usage |= VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
    }
    if ((access & kStorageShaderBits) != 0) {
      usage |= VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    }
  } else {
    if ((access & VK_ACCESS_2_UNIFORM_READ_BIT) != 0) {
      usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    }
    if ((access
         & (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT
            | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT))
        != 0) {
      usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    }
  }
  if ((access & VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT) != 0) {
    usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  }
  if ((access & VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT) != 0) {
    usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
  }
  if ((access & VK_ACCESS_2_INDEX_READ_BIT) != 0) {
    usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  }
  if ((access & VK_ACCESS_2_TRANSFER_READ_BIT) != 0) {
    usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  }
  if ((access & VK_ACCESS_2_TRANSFER_WRITE_BIT) != 0) {
    usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  }
  return usage;
}

auto ValidateAccess(ResourceKind kind, VkPipelineStageFlags2 stage, VkAccessFlags2 access,
                    VkImageLayout layout, std::string &error) -> bool {
  if (stage == VK_PIPELINE_STAGE_2_NONE) {
    error = "pipeline stage must not be VK_PIPELINE_STAGE_2_NONE";
    return false;
  }
  if (access == VK_ACCESS_2_NONE) {
    error = "access flags must not be VK_ACCESS_2_NONE";
    return false;
  }
  const VkAccessFlags2 buffer_only = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
                                     | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT
                                     | VK_ACCESS_2_INDEX_READ_BIT;
  const VkAccessFlags2 image_only =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
      | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
      | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
  if (kind == ResourceKind::Image && (access & buffer_only) != 0) {
    error = "access flag is only valid for buffers";
    return false;
  }
  if (kind == ResourceKind::Buffer && (access & image_only) != 0) {
    error = "access flag is only valid for images";
    return false;
  }
  if (kind == ResourceKind::Image && layout == VK_IMAGE_LAYOUT_UNDEFINED) {
    error = "image access layout must not be VK_IMAGE_LAYOUT_UNDEFINED";
    return false;
  }
  return true;
}

struct ResolvedRange {
  std::uint32_t base_mip = 0;
  std::uint32_t mip_count = 1;
  std::uint32_t base_layer = 0;
  std::uint32_t layer_count = 1;
  VkImageAspectFlags aspect = 0;
};

auto ResolveImageViewType(const RenderImageDesc &desc, const ResolvedRange &range,
                          const ImageViewDesc &view, VkImageViewType &out_type, std::string &error)
    -> bool {
  if (view.view_type == VK_IMAGE_VIEW_TYPE_MAX_ENUM) {
    if (desc.image_type == VK_IMAGE_TYPE_3D) {
      out_type = VK_IMAGE_VIEW_TYPE_3D;
    } else if (desc.image_type == VK_IMAGE_TYPE_1D) {
      out_type = range.layer_count > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
    } else {
      out_type = range.layer_count > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
    return true;
  }
  out_type = view.view_type;
  auto fail = [&](std::string_view message) -> bool {
    error = std::string(message);
    return false;
  };
  if (desc.image_type == VK_IMAGE_TYPE_3D) {
    if (out_type != VK_IMAGE_VIEW_TYPE_3D) {
      return fail("3D image only supports 3D views");
    }
    if (range.layer_count != 1) {
      return fail("3D image views require layer_count == 1");
    }
    return true;
  }
  if (desc.image_type == VK_IMAGE_TYPE_1D) {
    if (out_type == VK_IMAGE_VIEW_TYPE_1D) {
      return range.layer_count == 1 ? true : fail("1D view requires layer_count == 1");
    }
    if (out_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY) {
      return true;
    }
    return fail("1D image only supports 1D or 1D_ARRAY views");
  }
  if (desc.image_type == VK_IMAGE_TYPE_2D) {
    if (out_type == VK_IMAGE_VIEW_TYPE_2D) {
      return range.layer_count == 1 ? true : fail("2D view requires layer_count == 1");
    }
    if (out_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
      return true;
    }
    if (out_type == VK_IMAGE_VIEW_TYPE_CUBE) {
      return range.layer_count == 6 ? true : fail("cube view requires layer_count == 6");
    }
    if (out_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
      if (range.layer_count < 6 || range.layer_count % 6 != 0) {
        return fail("cube array view requires a positive multiple of 6 layers");
      }
      return true;
    }
    return fail("2D image only supports 2D, 2D_ARRAY, CUBE or CUBE_ARRAY views");
  }
  return fail("unsupported image type for view");
}

auto ResolveRange(const RenderImageDesc &desc, SubresourceRange range, ResolvedRange &out,
                  std::string &error) -> bool {
  if (desc.mip_levels == 0 || desc.array_layers == 0) {
    error = "image has zero mip levels or array layers";
    return false;
  }
  out.base_mip = range.base_mip;
  out.base_layer = range.base_layer;
  out.aspect = range.aspect != 0 ? range.aspect : desc.aspect;
  if (out.aspect == 0) {
    error = "subresource aspect must not be zero";
    return false;
  }
  if ((out.aspect & ~desc.aspect) != 0) {
    error = "subresource aspect is not part of the image aspect";
    return false;
  }
  if (range.mip_count == kAllMipLevels) {
    if (range.base_mip >= desc.mip_levels) {
      error = "base_mip is out of range";
      return false;
    }
    out.mip_count = desc.mip_levels - range.base_mip;
  } else {
    out.mip_count = range.mip_count;
  }
  if (range.layer_count == kAllArrayLayers) {
    if (range.base_layer >= desc.array_layers) {
      error = "base_layer is out of range";
      return false;
    }
    out.layer_count = desc.array_layers - range.base_layer;
  } else {
    out.layer_count = range.layer_count;
  }
  if (out.mip_count == 0 || out.base_mip + out.mip_count > desc.mip_levels) {
    error = "mip range is out of bounds";
    return false;
  }
  if (out.layer_count == 0 || out.base_layer + out.layer_count > desc.array_layers) {
    error = "layer range is out of bounds";
    return false;
  }
  return true;
}

struct SubresourceState {
  bool valid = false;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkPipelineStageFlags2 write_stage = 0;
  VkAccessFlags2 write_access = 0;
  bool has_write = false;
  VkPipelineStageFlags2 read_stage = 0;
  VkAccessFlags2 read_access = 0;
  bool has_read = false;
  VkPipelineStageFlags2 synced_read_stage = 0;
  VkAccessFlags2 synced_read_access = 0;
};

struct ResourceSlot {
  ResourceKind kind = ResourceKind::Image;
  ResourceOrigin origin = ResourceOrigin::Transient;
  RenderImageDesc image_desc;
  RenderBufferDesc buffer_desc;
  VkImage image = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceAddress address = 0;
  VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  bool has_final_layout = false;
  VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  std::vector<SubresourceState> state;
  VkImageUsageFlags effective_image_usage = 0;
  VkImageCreateFlags effective_image_flags = 0;
  VkBufferUsageFlags effective_buffer_usage = 0;
  std::uint32_t lifetime_first = 0;
  std::uint32_t lifetime_last = 0;
  VkPipelineStageFlags2 first_use_stage = 0;
  VkAccessFlags2 first_use_access = 0;
  VkPipelineStageFlags2 last_use_stage = 0;
  VkAccessFlags2 last_use_access = 0;
  bool frame_used = false;
  std::uint32_t frame_first = 0;
  std::uint32_t frame_last = 0;
  VkDeviceSize memory_size = 0;
  VkDeviceSize memory_offset = 0;
  bool memory_aliased = false;
};

auto SlotName(const ResourceSlot &slot) -> const std::string & {
  return slot.kind == ResourceKind::Image ? slot.image_desc.name : slot.buffer_desc.name;
}

struct AspectList {
  VkImageAspectFlags bits[3] = {};
  std::uint32_t count = 0;
};

auto HasSeparateDepthStencilAspects(const RenderImageDesc &desc) -> bool {
  constexpr VkImageAspectFlags kDS = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
  return (desc.aspect & kDS) == kDS;
}

auto AspectSlotCount(const RenderImageDesc &desc) -> std::uint32_t {
  return HasSeparateDepthStencilAspects(desc) ? 2u : 1u;
}

auto SplitAspects(VkImageAspectFlags mask) -> AspectList {
  AspectList list;
  if ((mask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0) {
    list.bits[list.count++] = VK_IMAGE_ASPECT_DEPTH_BIT;
  }
  if ((mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0) {
    list.bits[list.count++] = VK_IMAGE_ASPECT_STENCIL_BIT;
  }
  const VkImageAspectFlags other =
      mask & ~(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
  if (other != 0) {
    list.bits[list.count++] = other;
  }
  return list;
}

auto AspectSlotOf(const RenderImageDesc &desc, VkImageAspectFlags aspect) -> std::uint32_t {
  if (HasSeparateDepthStencilAspects(desc) && (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) != 0
      && (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) == 0) {
    return 1;
  }
  return 0;
}

auto SubresourceIndex(const RenderImageDesc &desc, VkImageAspectFlags aspect, std::uint32_t layer,
                      std::uint32_t mip) -> std::size_t {
  const std::uint32_t mips = std::max<std::uint32_t>(1, desc.mip_levels);
  const std::uint32_t layers = std::max<std::uint32_t>(1, desc.array_layers);
  return (static_cast<std::size_t>(AspectSlotOf(desc, aspect)) * layers + layer) * mips + mip;
}

auto SubresourceCount(const ResourceSlot &slot) -> std::uint32_t {
  if (slot.kind == ResourceKind::Buffer) {
    return 1;
  }
  const std::uint32_t mips = std::max<std::uint32_t>(1, slot.image_desc.mip_levels);
  const std::uint32_t layers = std::max<std::uint32_t>(1, slot.image_desc.array_layers);
  return AspectSlotCount(slot.image_desc) * mips * layers;
}

auto ResolveImageSubresourceRange(const RenderImageDesc &desc, SubresourceRange range,
                                  VkImageAspectFlags aspects = 0) -> VkImageSubresourceRange {
  const std::uint32_t mip_count =
      range.mip_count == kAllMipLevels ? desc.mip_levels - range.base_mip : range.mip_count;
  const std::uint32_t layer_count = range.layer_count == kAllArrayLayers
                                        ? desc.array_layers - range.base_layer
                                        : range.layer_count;
  VkImageAspectFlags aspect_mask = aspects != 0 ? aspects : range.aspect;
  if (aspect_mask == 0) {
    aspect_mask = desc.aspect;
  }
  return VkImageSubresourceRange{
      .aspectMask = aspect_mask,
      .baseMipLevel = range.base_mip,
      .levelCount = mip_count,
      .baseArrayLayer = range.base_layer,
      .layerCount = layer_count,
  };
}

auto InitSlotState(ResourceSlot &slot) -> void {
  slot.state.assign(SubresourceCount(slot), SubresourceState{});
  const VkImageLayout layout =
      slot.kind == ResourceKind::Image ? slot.initial_layout : VK_IMAGE_LAYOUT_UNDEFINED;
  for (auto &state : slot.state) {
    state.layout = layout;
  }
}

// Moves all resource fields except the state vector and clears the state
// vector in place (preserving its capacity for slot reuse across frames).
auto AssignSlotFields(ResourceSlot &dst, ResourceSlot &&src) -> void {
  dst.kind = src.kind;
  dst.origin = src.origin;
  dst.image_desc = std::move(src.image_desc);
  dst.buffer_desc = std::move(src.buffer_desc);
  dst.image = src.image;
  dst.view = src.view;
  dst.buffer = src.buffer;
  dst.address = src.address;
  dst.initial_layout = src.initial_layout;
  dst.has_final_layout = src.has_final_layout;
  dst.final_layout = src.final_layout;
  dst.effective_image_usage = src.effective_image_usage;
  dst.effective_image_flags = src.effective_image_flags;
  dst.effective_buffer_usage = src.effective_buffer_usage;
  dst.lifetime_first = src.lifetime_first;
  dst.lifetime_last = src.lifetime_last;
  dst.first_use_stage = src.first_use_stage;
  dst.first_use_access = src.first_use_access;
  dst.last_use_stage = src.last_use_stage;
  dst.last_use_access = src.last_use_access;
  dst.frame_used = src.frame_used;
  dst.frame_first = src.frame_first;
  dst.frame_last = src.frame_last;
  dst.memory_size = src.memory_size;
  dst.memory_offset = src.memory_offset;
  dst.memory_aliased = src.memory_aliased;
  dst.state.clear();
}

auto ResetSlot(ResourceSlot &slot) -> void { AssignSlotFields(slot, ResourceSlot{}); }

enum class UseMode : std::uint8_t {
  Read,
  Write,
  ReadWrite,
};

struct ResourceUseDecl {
  ResourceKind kind = ResourceKind::Image;
  std::uint32_t handle_index = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t handle_generation = 0;
  UseMode mode = UseMode::Read;
  VkPipelineStageFlags2 stage = 0;
  VkAccessFlags2 access = 0;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  SubresourceRange range{};
  ImageViewDesc image_view{};
  BufferViewDesc buffer_view{};
};

struct ColorTargetDecl {
  ImageHandle image;
  ColorTargetDesc desc;
};

struct DepthTargetDecl {
  ImageHandle image;
  DepthStencilTargetDesc desc;
};

struct PassRenderDecl {
  std::vector<ColorTargetDecl> colors;
  bool has_depth = false;
  DepthTargetDecl depth{};
  bool has_render_area = false;
  VkRect2D render_area{};
  bool custom_rendering = false;
  bool auto_viewport_scissor = true;
};

struct PassRecord {
  std::string name;
  std::vector<ResourceUseDecl> uses;
  PassRenderDecl render;
  std::vector<std::string> after;
  SmallFunction<void(PassContext &)> record;
  std::uint32_t queue_index = 0;
  bool side_effect = false;
};

struct ReleaseDecl {
  ImageHandle handle;
  VkImageLayout layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
};

struct ResolvedUse {
  std::uint32_t slot_index = 0;
  ResourceKind kind = ResourceKind::Image;
  UseMode mode = UseMode::Read;
  VkPipelineStageFlags2 stage = 0;
  VkAccessFlags2 access = 0;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  ResolvedRange range{};
  ImageViewDesc image_view{};
  BufferViewDesc buffer_view{};
};

struct CompiledAttachment {
  std::uint32_t slot_index = 0;
  VkClearValue clear_value{};
  VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  VkAttachmentStoreOp store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  bool has_resolve = false;
  std::uint32_t resolve_slot_index = 0;
  VkResolveModeFlagBits resolve_mode = VK_RESOLVE_MODE_NONE;
  VkImageLayout resolve_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct CompiledRenderPass {
  bool auto_rendering = false;
  bool auto_viewport_scissor = true;
  VkRect2D render_area{};
  std::uint32_t layer_count = 1;
  std::vector<CompiledAttachment> colors;
  bool has_depth = false;
  CompiledAttachment depth{};
};

struct ValidatedPass {
  std::vector<ResolvedUse> uses;
  CompiledRenderPass render_pass;
  std::vector<std::uint32_t> after_nodes;
  std::uint32_t queue_index = 0;
  bool side_effect = false;
};

struct ValidatedRelease {
  std::uint32_t slot_index = 0;
  VkImageLayout layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
};

struct InternalBarrier {
  std::uint32_t slot_index = 0;
  ResourceKind kind = ResourceKind::Image;
  VkPipelineStageFlags2 src_stage = 0;
  VkAccessFlags2 src_access = 0;
  VkPipelineStageFlags2 dst_stage = 0;
  VkAccessFlags2 dst_access = 0;
  VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  SubresourceRange range{};
};

struct CompiledPass {
  std::uint32_t pass_decl_index = 0;
  CompiledRenderPass render_pass;
  std::vector<ResolvedUse> uses;
  std::vector<InternalBarrier> barriers_before;
};

struct RawBarrier {
  std::uint32_t slot_index = 0;
  ResourceKind kind = ResourceKind::Image;
  std::uint32_t mip = 0;
  std::uint32_t layer = 0;
  VkImageAspectFlags aspect = 0;
  VkPipelineStageFlags2 src_stage = 0;
  VkAccessFlags2 src_access = 0;
  VkPipelineStageFlags2 dst_stage = 0;
  VkAccessFlags2 dst_access = 0;
  VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct BarrierDecision {
  bool need_barrier = false;
  VkPipelineStageFlags2 src_stage = 0;
  VkAccessFlags2 src_access = 0;
  VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

auto PlanSubresourceTransition(SubresourceState &state, ResourceKind kind,
                               VkPipelineStageFlags2 stage, VkAccessFlags2 access,
                               VkImageLayout new_layout) -> BarrierDecision {
  const bool is_image = kind == ResourceKind::Image;
  const bool is_write = IsWriteAccess(access);
  BarrierDecision decision{};

  if (!state.valid) {
    decision.old_layout = is_image ? state.layout : VK_IMAGE_LAYOUT_UNDEFINED;
    decision.new_layout = is_image ? new_layout : VK_IMAGE_LAYOUT_UNDEFINED;
    if (is_image && (state.layout == VK_IMAGE_LAYOUT_UNDEFINED || state.layout != new_layout)) {
      decision.need_barrier = true;
      decision.src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    }
    state.valid = true;
    if (is_image) {
      state.layout = new_layout;
    }
    if (is_write) {
      state.write_stage = stage;
      state.write_access = access;
      state.has_write = true;
      state.read_stage = 0;
      state.read_access = 0;
      state.has_read = false;
      state.synced_read_stage = 0;
      state.synced_read_access = 0;
    } else {
      state.write_stage = 0;
      state.write_access = 0;
      state.has_write = false;
      state.read_stage = stage;
      state.read_access = access;
      state.has_read = true;
      state.synced_read_stage = 0;
      state.synced_read_access = 0;
    }
    return decision;
  }

  const bool layout_change = is_image && state.layout != new_layout;
  if (is_write) {
    decision.need_barrier = true;
    decision.src_stage =
        (state.has_write ? state.write_stage : 0) | (state.has_read ? state.read_stage : 0);
    decision.src_access =
        (state.has_write ? state.write_access : 0) | (state.has_read ? state.read_access : 0);
    if (decision.src_stage == 0) {
      decision.src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    }
    decision.old_layout = is_image ? state.layout : VK_IMAGE_LAYOUT_UNDEFINED;
    decision.new_layout = is_image ? new_layout : VK_IMAGE_LAYOUT_UNDEFINED;

    state.write_stage = stage;
    state.write_access = access;
    state.has_write = true;
    state.read_stage = 0;
    state.read_access = 0;
    state.has_read = false;
    state.synced_read_stage = 0;
    state.synced_read_access = 0;
    if (is_image) {
      state.layout = new_layout;
    }
  } else {
    if (state.has_write) {
      const bool covered = (access & ~state.synced_read_access) == 0
                           && (stage & ~state.synced_read_stage) == 0 && !layout_change;
      if (!covered) {
        decision.need_barrier = true;
        decision.src_stage = state.write_stage;
        decision.src_access = state.write_access;
        if (layout_change && state.has_read) {
          decision.src_stage |= state.read_stage;
          decision.src_access |= state.read_access;
        }
        if (decision.src_stage == 0) {
          decision.src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        }
        decision.old_layout = is_image ? state.layout : VK_IMAGE_LAYOUT_UNDEFINED;
        decision.new_layout = is_image ? new_layout : VK_IMAGE_LAYOUT_UNDEFINED;
      }
      state.synced_read_stage |= stage;
      state.synced_read_access |= access;
      state.read_stage |= stage;
      state.read_access |= access;
      state.has_read = true;
      if (is_image) {
        state.layout = new_layout;
      }
    } else {
      if (layout_change) {
        decision.need_barrier = true;
        decision.src_stage = state.has_read ? state.read_stage : 0;
        decision.src_access = state.has_read ? state.read_access : 0;
        if (decision.src_stage == 0) {
          decision.src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        }
        decision.old_layout = state.layout;
        decision.new_layout = new_layout;
      }
      state.read_stage |= stage;
      state.read_access |= access;
      state.has_read = true;
      if (is_image) {
        state.layout = new_layout;
      }
    }
  }
  return decision;
}

auto SameRenderImageDesc(const RenderImageDesc &a, const RenderImageDesc &b) -> bool {
  return a.name == b.name && a.format == b.format && a.extent.width == b.extent.width
         && a.extent.height == b.extent.height && a.aspect == b.aspect && a.usage == b.usage
         && a.mip_levels == b.mip_levels && a.array_layers == b.array_layers
         && a.samples == b.samples && a.image_type == b.image_type && a.depth == b.depth
         && a.flags == b.flags && a.view_formats == b.view_formats;
}

auto SameRenderBufferDesc(const RenderBufferDesc &a, const RenderBufferDesc &b) -> bool {
  return a.name == b.name && a.size == b.size && a.usage == b.usage;
}

auto SameSubresourceRange(const SubresourceRange &a, const SubresourceRange &b) -> bool {
  return a.base_mip == b.base_mip && a.mip_count == b.mip_count && a.base_layer == b.base_layer
         && a.layer_count == b.layer_count && a.aspect == b.aspect;
}

auto SameImageViewDesc(const ImageViewDesc &a, const ImageViewDesc &b) -> bool {
  return a.format == b.format && a.view_type == b.view_type && a.components.r == b.components.r
         && a.components.g == b.components.g && a.components.b == b.components.b
         && a.components.a == b.components.a;
}

auto SameBufferViewDesc(const BufferViewDesc &a, const BufferViewDesc &b) -> bool {
  return a.format == b.format && a.offset == b.offset && a.range == b.range;
}

auto SameResourceUseDecl(const ResourceUseDecl &a, const ResourceUseDecl &b) -> bool {
  return a.kind == b.kind && a.handle_index == b.handle_index && a.mode == b.mode
         && a.stage == b.stage && a.access == b.access && a.layout == b.layout
         && SameSubresourceRange(a.range, b.range) && SameImageViewDesc(a.image_view, b.image_view)
         && SameBufferViewDesc(a.buffer_view, b.buffer_view);
}

auto SameResolveTarget(const ResolveTarget &a, const ResolveTarget &b) -> bool {
  return a.image.index == b.image.index && a.mode == b.mode && a.layout == b.layout
         && a.stage == b.stage && a.access == b.access;
}

auto SameColorTargetDesc(const ColorTargetDesc &a, const ColorTargetDesc &b) -> bool {
  return a.load_op == b.load_op && a.store_op == b.store_op
         && std::memcmp(&a.clear_value, &b.clear_value, sizeof(VkClearValue)) == 0
         && a.layout == b.layout && a.stage == b.stage && a.access == b.access
         && SameResolveTarget(a.resolve, b.resolve);
}

auto SameDepthStencilTargetDesc(const DepthStencilTargetDesc &a, const DepthStencilTargetDesc &b)
    -> bool {
  return a.load_op == b.load_op && a.store_op == b.store_op
         && std::memcmp(&a.clear_value, &b.clear_value, sizeof(VkClearValue)) == 0
         && a.layout == b.layout && a.stage == b.stage && a.access == b.access
         && SameResolveTarget(a.resolve, b.resolve);
}

auto SamePassRenderDecl(const PassRenderDecl &a, const PassRenderDecl &b) -> bool {
  if (a.colors.size() != b.colors.size() || a.has_depth != b.has_depth
      || a.has_render_area != b.has_render_area || a.custom_rendering != b.custom_rendering
      || a.auto_viewport_scissor != b.auto_viewport_scissor) {
    return false;
  }
  if (a.has_render_area
      && (a.render_area.offset.x != b.render_area.offset.x
          || a.render_area.offset.y != b.render_area.offset.y
          || a.render_area.extent.width != b.render_area.extent.width
          || a.render_area.extent.height != b.render_area.extent.height)) {
    return false;
  }
  for (std::size_t i = 0; i < a.colors.size(); ++i) {
    if (a.colors[i].image.index != b.colors[i].image.index
        || !SameColorTargetDesc(a.colors[i].desc, b.colors[i].desc)) {
      return false;
    }
  }
  if (a.has_depth
      && (a.depth.image.index != b.depth.image.index
          || !SameDepthStencilTargetDesc(a.depth.desc, b.depth.desc))) {
    return false;
  }
  return true;
}

}  // namespace

struct RenderGraphImpl {
  struct PoolEntry {
    ResourceKind kind = ResourceKind::Image;
    RenderImageDesc image_desc;
    RenderBufferDesc buffer_desc;
    vkw::Image image;
    vkw::ImageView view;
    vkw::Buffer buffer;
    std::uint64_t last_used_frame = 0;
    bool used_this_frame = false;
  };

  struct TransientSlotRef {
    ResourceKind kind = ResourceKind::Image;
    std::uint32_t slot_index = 0;
  };

  std::vector<ResourceSlot> image_slots_;
  std::vector<ResourceSlot> buffer_slots_;
  std::vector<ImageHandle> image_handles_;
  std::vector<BufferHandle> buffer_handles_;
  std::vector<ImageHandle> frame_image_handles_;
  std::vector<BufferHandle> frame_buffer_handles_;
  SlotPool<ImageTag> image_pool_;
  SlotPool<BufferTag> buffer_pool_;
  std::vector<PassRecord> passes_;
  std::uint32_t pass_count_ = 0;
  std::vector<ReleaseDecl> releases_;
  std::uint64_t current_frame_ = 0;
  std::uint64_t completed_frame_ = 0;
  std::vector<BatchPlan> batches_;
  std::vector<PassDependencyPlan> dependencies_;
  std::vector<std::uint32_t> eliminated_pass_indices_;
  mutable GraphPlan plan_;
  mutable bool plan_built_ = false;
  std::vector<VkImageMemoryBarrier2> image_barrier_scratch_;
  std::vector<VkBufferMemoryBarrier2> buffer_barrier_scratch_;
  std::vector<VkRenderingAttachmentInfo> rendering_color_attachments_;

  struct UsageTrack {
    bool used = false;
    std::uint32_t first = 0;
    std::uint32_t last = 0;
  };

  std::vector<std::vector<SubresourceState>> work_images_;
  std::vector<std::vector<SubresourceState>> work_buffers_;
  std::vector<UsageTrack> track_images_;
  std::vector<UsageTrack> track_buffers_;
  std::vector<std::uint8_t> seen_transient_images_;
  std::vector<std::uint8_t> seen_transient_buffers_;
  std::vector<RawBarrier> raw_barriers_;
  std::vector<CompiledPass> compiled_passes_;
  std::vector<InternalBarrier> release_barriers_;
  std::vector<TransientSlotRef> used_transient_slots_;
  std::vector<PoolEntry> pool_;

  struct CachedImageView {
    std::uint32_t slot_index = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkComponentMapping components{};
    VkImageAspectFlags aspect = 0;
    std::uint32_t base_mip = 0;
    std::uint32_t mip_count = 1;
    std::uint32_t base_layer = 0;
    std::uint32_t layer_count = 1;
    VkImageView handle = VK_NULL_HANDLE;
  };

  struct CachedBufferView {
    std::uint32_t slot_index = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkDeviceSize offset = 0;
    VkDeviceSize range = VK_WHOLE_SIZE;
    VkBufferView handle = VK_NULL_HANDLE;
  };

  struct PendingImageView {
    std::uint64_t frame = 0;
    vkw::ImageView view;
  };

  struct PendingBufferView {
    std::uint64_t frame = 0;
    vkw::BufferView view;
  };

  std::vector<CachedImageView> frame_image_views_;
  std::vector<CachedBufferView> frame_buffer_views_;
  std::vector<PendingImageView> pending_image_views_;
  std::vector<PendingBufferView> pending_buffer_views_;
  std::unordered_map<std::uint32_t, VkImageView> active_image_views_;
  std::unordered_map<std::uint32_t, VkBufferView> active_buffer_views_;

  struct FrameAliasResources {
    std::uint64_t frame = 0;
    std::vector<vkw::MemoryBlock> blocks;
    std::vector<vkw::Image> images;
    std::vector<vkw::ImageView> image_views;
    std::vector<vkw::Buffer> buffers;
  };

  std::vector<std::unique_ptr<FrameAliasResources>> pending_alias_frames_;

  struct ImageResourceSnapshot {
    std::uint32_t slot_index = 0;
    ResourceOrigin origin = ResourceOrigin::Persistent;
    RenderImageDesc desc;
    VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool has_final_layout = false;
    VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  };

  struct BufferResourceSnapshot {
    std::uint32_t slot_index = 0;
    ResourceOrigin origin = ResourceOrigin::Persistent;
    RenderBufferDesc desc;
  };

  struct PassDeclSnapshot {
    std::string name;
    std::uint32_t queue_index = 0;
    bool side_effect = false;
    std::vector<ResourceUseDecl> uses;
    PassRenderDecl render;
    std::vector<std::string> after;
  };

  struct TopologyCache {
    bool valid = false;
    CompileOptions options;
    std::vector<ImageResourceSnapshot> images;
    std::vector<BufferResourceSnapshot> buffers;
    std::vector<PassDeclSnapshot> passes;
    std::vector<ValidatedRelease> explicit_releases;
    std::vector<ValidatedRelease> validated_releases;
    std::vector<VkImageUsageFlags> image_usage;
    std::vector<VkImageCreateFlags> image_flags;
    std::vector<VkBufferUsageFlags> buffer_usage;
  };

  TopologyCache topology_cache_;
  bool memory_aliasing_enabled_ = false;
  bool compiled_ = false;
  bool recorded_ = false;
  std::string error_;

  RenderGraphImpl() {
    image_pool_.Init(kMaxResourcesPerKind);
    buffer_pool_.Init(kMaxResourcesPerKind);
    image_slots_.resize(1);
    buffer_slots_.resize(1);
  }

  auto Fail(std::string message) -> bool {
    error_ = std::move(message);
    plan_ = {};
    plan_built_ = false;
    batches_.clear();
    dependencies_.clear();
    eliminated_pass_indices_.clear();
    compiled_passes_.clear();
    release_barriers_.clear();
    used_transient_slots_.clear();
    topology_cache_.valid = false;
    compiled_ = false;
    recorded_ = false;
    return false;
  }

  auto CanEdit() -> bool {
    if (compiled_) {
      error_ = "render graph is already compiled; call BeginFrame before editing";
      return false;
    }
    return true;
  }

  auto SlotAt(ResourceKind kind, std::uint32_t slot_index) -> ResourceSlot & {
    return kind == ResourceKind::Image ? image_slots_[slot_index] : buffer_slots_[slot_index];
  }

  auto SlotAt(ResourceKind kind, std::uint32_t slot_index) const -> const ResourceSlot & {
    return kind == ResourceKind::Image ? image_slots_[slot_index] : buffer_slots_[slot_index];
  }

  auto ResolveHandle(ResourceKind kind, std::uint32_t handle_index, std::uint32_t handle_generation,
                     std::uint32_t &slot_index) -> ResourceSlot * {
    if (kind == ResourceKind::Image) {
      const ImageHandle handle{handle_index, handle_generation};
      if (!image_pool_.Validate(handle)) {
        return nullptr;
      }
      slot_index = handle.index;
      return &image_slots_[handle.index];
    }
    const BufferHandle handle{handle_index, handle_generation};
    if (!buffer_pool_.Validate(handle)) {
      return nullptr;
    }
    slot_index = handle.index;
    return &buffer_slots_[handle.index];
  }

  auto FindImageSlot(ImageHandle handle) -> ResourceSlot * {
    return image_pool_.Validate(handle) ? &image_slots_[handle.index] : nullptr;
  }

  auto FindImageSlot(ImageHandle handle) const -> const ResourceSlot * {
    return image_pool_.Validate(handle) ? &image_slots_[handle.index] : nullptr;
  }

  auto FindBufferSlot(BufferHandle handle) -> ResourceSlot * {
    return buffer_pool_.Validate(handle) ? &buffer_slots_[handle.index] : nullptr;
  }

  auto FindBufferSlot(BufferHandle handle) const -> const ResourceSlot * {
    return buffer_pool_.Validate(handle) ? &buffer_slots_[handle.index] : nullptr;
  }

  auto AddImageSlot(ResourceSlot slot) -> ImageHandle {
    const ImageHandle handle = image_pool_.Acquire();
    if (!handle) {
      error_ = "image resource pool capacity exceeded";
      return {};
    }
    if (image_slots_.size() <= handle.index) {
      image_slots_.resize(static_cast<std::size_t>(handle.index) + 1);
    }
    slot.effective_image_usage = slot.image_desc.usage;
    slot.effective_image_flags = slot.image_desc.flags;
    ResourceSlot &dst = image_slots_[handle.index];
    AssignSlotFields(dst, std::move(slot));
    InitSlotState(dst);
    const ResourceOrigin origin = dst.origin;
    image_handles_.push_back(handle);
    if (origin != ResourceOrigin::Persistent) {
      frame_image_handles_.push_back(handle);
    }
    return handle;
  }

  auto AddBufferSlot(ResourceSlot slot) -> BufferHandle {
    const BufferHandle handle = buffer_pool_.Acquire();
    if (!handle) {
      error_ = "buffer resource pool capacity exceeded";
      return {};
    }
    if (buffer_slots_.size() <= handle.index) {
      buffer_slots_.resize(static_cast<std::size_t>(handle.index) + 1);
    }
    slot.effective_buffer_usage = slot.buffer_desc.usage;
    ResourceSlot &dst = buffer_slots_[handle.index];
    AssignSlotFields(dst, std::move(slot));
    InitSlotState(dst);
    const ResourceOrigin origin = dst.origin;
    buffer_handles_.push_back(handle);
    if (origin != ResourceOrigin::Persistent) {
      frame_buffer_handles_.push_back(handle);
    }
    return handle;
  }

  void BeginFrameInternal(std::uint64_t next_frame, std::uint64_t completed_frame) {
    current_frame_ = next_frame;
    completed_frame_ = completed_frame;
    frame_image_views_.clear();
    frame_buffer_views_.clear();
    active_image_views_.clear();
    active_buffer_views_.clear();
    // Views of frames that have completed on the GPU can be destroyed; any
    // still-in-flight frame keeps its cached views alive.
    pending_image_views_.erase(
        std::remove_if(pending_image_views_.begin(), pending_image_views_.end(),
                       [completed_frame](const PendingImageView &entry) {
                         return entry.frame <= completed_frame;
                       }),
        pending_image_views_.end());
    pending_buffer_views_.erase(
        std::remove_if(pending_buffer_views_.begin(), pending_buffer_views_.end(),
                       [completed_frame](const PendingBufferView &entry) {
                         return entry.frame <= completed_frame;
                       }),
        pending_buffer_views_.end());
    for (auto it = pending_alias_frames_.begin(); it != pending_alias_frames_.end();) {
      if ((*it)->frame <= completed_frame) {
        it = pending_alias_frames_.erase(it);
      } else {
        ++it;
      }
    }
    // Release frame handles in reverse creation order so LIFO re-acquisition
    // next frame yields the same slot indices for an identical declaration
    // order (lets structural topology caching reuse slot-indexed plans).
    for (auto it = frame_image_handles_.rbegin(); it != frame_image_handles_.rend(); ++it) {
      const ImageHandle handle = *it;
      image_pool_.Release(handle);
      if (handle.index < image_slots_.size()) {
        ResetSlot(image_slots_[handle.index]);
      }
    }
    frame_image_handles_.clear();
    image_handles_.erase(
        std::remove_if(image_handles_.begin(), image_handles_.end(),
                       [this](ImageHandle handle) { return !image_pool_.Validate(handle); }),
        image_handles_.end());

    for (auto it = frame_buffer_handles_.rbegin(); it != frame_buffer_handles_.rend(); ++it) {
      const BufferHandle handle = *it;
      buffer_pool_.Release(handle);
      if (handle.index < buffer_slots_.size()) {
        ResetSlot(buffer_slots_[handle.index]);
      }
    }
    frame_buffer_handles_.clear();
    buffer_handles_.erase(
        std::remove_if(buffer_handles_.begin(), buffer_handles_.end(),
                       [this](BufferHandle handle) { return !buffer_pool_.Validate(handle); }),
        buffer_handles_.end());

    pass_count_ = 0;
    releases_.clear();
    plan_built_ = false;
    compiled_ = false;
    recorded_ = false;
    error_.clear();
  }

  auto AddUse(std::uint32_t pass_index, UseMode mode, ResourceKind kind, std::uint32_t handle_index,
              std::uint32_t handle_generation, VkPipelineStageFlags2 stage, VkAccessFlags2 access,
              VkImageLayout layout, SubresourceRange range, ImageViewDesc image_view,
              BufferViewDesc buffer_view) -> void {
    if (pass_index >= passes_.size()) {
      return;
    }
    passes_[pass_index].uses.push_back(ResourceUseDecl{
        .kind = kind,
        .handle_index = handle_index,
        .handle_generation = handle_generation,
        .mode = mode,
        .stage = stage,
        .access = access,
        .layout = layout,
        .range = range,
        .image_view = image_view,
        .buffer_view = buffer_view,
    });
  }

  struct BarrierKey {
    std::uint32_t slot_index = 0;
    ResourceKind kind = ResourceKind::Image;
    VkImageAspectFlags aspect = 0;
    VkPipelineStageFlags2 src_stage = 0;
    VkAccessFlags2 src_access = 0;
    VkPipelineStageFlags2 dst_stage = 0;
    VkAccessFlags2 dst_access = 0;
    VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;

    auto operator==(const BarrierKey &other) const -> bool {
      return slot_index == other.slot_index && kind == other.kind && aspect == other.aspect
             && src_stage == other.src_stage && src_access == other.src_access
             && dst_stage == other.dst_stage && dst_access == other.dst_access
             && old_layout == other.old_layout && new_layout == other.new_layout;
    }
  };

  struct BarrierGroup {
    BarrierKey key;
    std::uint32_t mips = 1;
    std::uint32_t layers = 1;
    std::vector<std::uint8_t> cells;
  };

  std::vector<BarrierGroup> barrier_merge_groups_;

  auto MergeRawBarriers(const std::vector<RawBarrier> &raw,
                        std::vector<InternalBarrier> &internal_out) -> void {
    std::size_t group_count = 0;
    for (const RawBarrier &barrier : raw) {
      const BarrierKey key{
          .slot_index = barrier.slot_index,
          .kind = barrier.kind,
          .aspect = barrier.aspect,
          .src_stage = barrier.src_stage,
          .src_access = barrier.src_access,
          .dst_stage = barrier.dst_stage,
          .dst_access = barrier.dst_access,
          .old_layout = barrier.old_layout,
          .new_layout = barrier.new_layout,
      };
      std::size_t group_index = group_count;
      for (std::size_t i = 0; i < group_count; ++i) {
        if (barrier_merge_groups_[i].key == key) {
          group_index = i;
          break;
        }
      }
      if (group_index == group_count) {
        if (group_count == barrier_merge_groups_.size()) {
          barrier_merge_groups_.emplace_back();
        }
        BarrierGroup &group = barrier_merge_groups_[group_count++];
        const ResourceSlot &slot = SlotAt(barrier.kind, barrier.slot_index);
        group.key = key;
        group.mips = 1;
        group.layers = 1;
        if (barrier.kind == ResourceKind::Image) {
          group.mips = std::max<std::uint32_t>(1, slot.image_desc.mip_levels);
          group.layers = std::max<std::uint32_t>(1, slot.image_desc.array_layers);
        }
        group.cells.assign(static_cast<std::size_t>(group.mips) * group.layers, 0);
      }
      BarrierGroup &group = barrier_merge_groups_[group_index];
      if (barrier.kind == ResourceKind::Image) {
        group.cells[static_cast<std::size_t>(barrier.layer) * group.mips + barrier.mip] = 1;
      } else {
        group.cells[0] = 1;
      }
    }

    for (std::size_t group_index = 0; group_index < group_count; ++group_index) {
      BarrierGroup &group = barrier_merge_groups_[group_index];
      auto emit = [&](std::uint32_t base_mip, std::uint32_t mip_count, std::uint32_t base_layer,
                      std::uint32_t layer_count) {
        InternalBarrier internal;
        internal.slot_index = group.key.slot_index;
        internal.kind = group.key.kind;
        internal.src_stage = group.key.src_stage;
        internal.src_access = group.key.src_access;
        internal.dst_stage = group.key.dst_stage;
        internal.dst_access = group.key.dst_access;
        internal.old_layout = group.key.old_layout;
        internal.new_layout = group.key.new_layout;
        internal.range.base_mip = base_mip;
        internal.range.mip_count = mip_count;
        internal.range.base_layer = base_layer;
        internal.range.layer_count = layer_count;
        internal.range.aspect = group.key.aspect;
        internal_out.push_back(internal);
      };

      if (group.key.kind == ResourceKind::Buffer) {
        emit(0, 1, 0, 1);
        continue;
      }

      for (std::uint32_t layer = 0; layer < group.layers; ++layer) {
        for (std::uint32_t mip = 0; mip < group.mips; ++mip) {
          const auto cell_index = static_cast<std::size_t>(layer) * group.mips + mip;
          if (group.cells[cell_index] == 0) {
            continue;
          }
          std::uint32_t mip_end = mip + 1;
          while (mip_end < group.mips
                 && group.cells[static_cast<std::size_t>(layer) * group.mips + mip_end] != 0) {
            ++mip_end;
          }
          std::uint32_t layer_end = layer + 1;
          while (layer_end < group.layers) {
            bool all_set = true;
            for (std::uint32_t m = mip; m < mip_end; ++m) {
              if (group.cells[static_cast<std::size_t>(layer_end) * group.mips + m] == 0) {
                all_set = false;
                break;
              }
            }
            if (!all_set) {
              break;
            }
            ++layer_end;
          }
          emit(mip, mip_end - mip, layer, layer_end - layer);
          for (std::uint32_t l = layer; l < layer_end; ++l) {
            for (std::uint32_t m = mip; m < mip_end; ++m) {
              group.cells[static_cast<std::size_t>(l) * group.mips + m] = 0;
            }
          }
        }
      }
    }
  }

  auto TryReuseTopology(const CompileOptions &options) -> bool {
    const TopologyCache &cache = topology_cache_;
    if (!cache.valid) {
      return false;
    }
    if (cache.options.keep_program_order != options.keep_program_order
        || cache.options.enable_dead_code_elimination != options.enable_dead_code_elimination
        || cache.options.enable_memory_aliasing != options.enable_memory_aliasing) {
      return false;
    }
    if (image_handles_.size() != cache.images.size()
        || buffer_handles_.size() != cache.buffers.size()) {
      return false;
    }
    for (std::size_t i = 0; i < image_handles_.size(); ++i) {
      const ImageHandle handle = image_handles_[i];
      const ImageResourceSnapshot &snap = cache.images[i];
      if (handle.index != snap.slot_index || !image_pool_.Validate(handle)
          || handle.index >= image_slots_.size()) {
        return false;
      }
      const ResourceSlot &slot = image_slots_[handle.index];
      if (slot.kind != ResourceKind::Image || slot.origin != snap.origin
          || !SameRenderImageDesc(slot.image_desc, snap.desc)
          || slot.initial_layout != snap.initial_layout
          || slot.has_final_layout != snap.has_final_layout
          || slot.final_layout != snap.final_layout) {
        return false;
      }
      if (slot.origin != ResourceOrigin::Transient && slot.image == VK_NULL_HANDLE) {
        return false;
      }
    }
    for (std::size_t i = 0; i < buffer_handles_.size(); ++i) {
      const BufferHandle handle = buffer_handles_[i];
      const BufferResourceSnapshot &snap = cache.buffers[i];
      if (handle.index != snap.slot_index || !buffer_pool_.Validate(handle)
          || handle.index >= buffer_slots_.size()) {
        return false;
      }
      const ResourceSlot &slot = buffer_slots_[handle.index];
      if (slot.kind != ResourceKind::Buffer || slot.origin != snap.origin
          || !SameRenderBufferDesc(slot.buffer_desc, snap.desc)) {
        return false;
      }
      if (slot.origin != ResourceOrigin::Transient && slot.buffer == VK_NULL_HANDLE) {
        return false;
      }
    }
    if (passes_.size() != cache.passes.size()) {
      return false;
    }
    for (std::size_t i = 0; i < passes_.size(); ++i) {
      const PassRecord &pass = passes_[i];
      const PassDeclSnapshot &snap = cache.passes[i];
      if (pass.name != snap.name || pass.queue_index != snap.queue_index
          || pass.side_effect != snap.side_effect || pass.after != snap.after
          || !SamePassRenderDecl(pass.render, snap.render)
          || pass.uses.size() != snap.uses.size()) {
        return false;
      }
      for (std::size_t u = 0; u < pass.uses.size(); ++u) {
        const ResourceUseDecl &use = pass.uses[u];
        if (!SameResourceUseDecl(use, snap.uses[u])) {
          return false;
        }
        if (use.kind == ResourceKind::Image) {
          if (!image_pool_.Validate(ImageHandle{use.handle_index, use.handle_generation})) {
            return false;
          }
        } else if (!buffer_pool_.Validate(BufferHandle{use.handle_index, use.handle_generation})) {
          return false;
        }
      }
      for (const ColorTargetDecl &color : pass.render.colors) {
        if (!image_pool_.Validate(color.image)) {
          return false;
        }
        if (color.desc.resolve.image && !image_pool_.Validate(color.desc.resolve.image)) {
          return false;
        }
      }
      if (pass.render.has_depth) {
        if (!image_pool_.Validate(pass.render.depth.image)) {
          return false;
        }
        if (pass.render.depth.desc.resolve.image
            && !image_pool_.Validate(pass.render.depth.desc.resolve.image)) {
          return false;
        }
      }
    }
    if (releases_.size() != cache.explicit_releases.size()) {
      return false;
    }
    for (std::size_t i = 0; i < releases_.size(); ++i) {
      const ReleaseDecl &release = releases_[i];
      if (!image_pool_.Validate(release.handle)
          || release.handle.index != cache.explicit_releases[i].slot_index
          || release.layout != cache.explicit_releases[i].layout) {
        return false;
      }
    }
    for (const ImageHandle handle : image_handles_) {
      if (handle.index >= cache.image_usage.size() || handle.index >= cache.image_flags.size()) {
        return false;
      }
    }
    for (const BufferHandle handle : buffer_handles_) {
      if (handle.index >= cache.buffer_usage.size()) {
        return false;
      }
    }
    for (const ImageHandle handle : image_handles_) {
      ResourceSlot &slot = image_slots_[handle.index];
      slot.effective_image_usage = cache.image_usage[handle.index];
      slot.effective_image_flags = cache.image_flags[handle.index];
    }
    for (const BufferHandle handle : buffer_handles_) {
      buffer_slots_[handle.index].effective_buffer_usage = cache.buffer_usage[handle.index];
    }
    return true;
  }

  void FillTopologyCache(const CompileOptions &options,
                         const std::vector<ValidatedRelease> &validated_releases,
                         const std::vector<ValidatedRelease> &explicit_releases) {
    TopologyCache &cache = topology_cache_;
    cache = TopologyCache{};
    cache.options = options;
    cache.images.reserve(image_handles_.size());
    for (const ImageHandle handle : image_handles_) {
      const ResourceSlot &slot = image_slots_[handle.index];
      cache.images.push_back(ImageResourceSnapshot{
          .slot_index = handle.index,
          .origin = slot.origin,
          .desc = slot.image_desc,
          .initial_layout = slot.initial_layout,
          .has_final_layout = slot.has_final_layout,
          .final_layout = slot.final_layout,
      });
    }
    cache.buffers.reserve(buffer_handles_.size());
    for (const BufferHandle handle : buffer_handles_) {
      const ResourceSlot &slot = buffer_slots_[handle.index];
      cache.buffers.push_back(BufferResourceSnapshot{
          .slot_index = handle.index,
          .origin = slot.origin,
          .desc = slot.buffer_desc,
      });
    }
    cache.passes.reserve(passes_.size());
    for (const PassRecord &pass : passes_) {
      cache.passes.push_back(PassDeclSnapshot{
          .name = pass.name,
          .queue_index = pass.queue_index,
          .side_effect = pass.side_effect,
          .uses = pass.uses,
          .render = pass.render,
          .after = pass.after,
      });
    }
    cache.explicit_releases = explicit_releases;
    cache.validated_releases = validated_releases;
    cache.image_usage.assign(image_slots_.size(), 0);
    cache.image_flags.assign(image_slots_.size(), 0);
    for (const ImageHandle handle : image_handles_) {
      const ResourceSlot &slot = image_slots_[handle.index];
      cache.image_usage[handle.index] = slot.effective_image_usage;
      cache.image_flags[handle.index] = slot.effective_image_flags;
    }
    cache.buffer_usage.assign(buffer_slots_.size(), 0);
    for (const BufferHandle handle : buffer_handles_) {
      cache.buffer_usage[handle.index] = buffer_slots_[handle.index].effective_buffer_usage;
    }
    cache.valid = true;
  }

  auto Compile(const CompileOptions &options) -> bool {
    if (compiled_) {
      return Fail("Compile already called this frame");
    }
    error_.clear();
    if (passes_.size() > pass_count_) {
      passes_.resize(pass_count_);
    }
    memory_aliasing_enabled_ = options.enable_memory_aliasing;
    recorded_ = false;
    if (TryReuseTopology(options)) {
      if (!ComputeBarriers(topology_cache_.validated_releases)) {
        return false;
      }
      plan_built_ = false;
      compiled_ = true;
      recorded_ = false;
      return true;
    }
    // Topology changed (or first frame): full validation / DAG / schedule.
    plan_built_ = false;
    batches_.clear();
    dependencies_.clear();
    eliminated_pass_indices_.clear();
    compiled_passes_.clear();
    release_barriers_.clear();
    used_transient_slots_.clear();

    // ---- Validate resources -------------------------------------------------
    auto validate_resource = [&](const ResourceSlot &slot, std::string_view origin) -> bool {
      const std::string &name = SlotName(slot);
      if (name.empty()) {
        return Fail(std::format("{} resource must have a non-empty name", origin));
      }
      if (slot.kind == ResourceKind::Image) {
        const RenderImageDesc &desc = slot.image_desc;
        if (desc.format == VK_FORMAT_UNDEFINED) {
          return Fail(std::format("image '{}': format must not be VK_FORMAT_UNDEFINED", name));
        }
        if (desc.image_type != VK_IMAGE_TYPE_1D && desc.image_type != VK_IMAGE_TYPE_2D
            && desc.image_type != VK_IMAGE_TYPE_3D) {
          return Fail(std::format("image '{}': image_type must be 1D, 2D or 3D", name));
        }
        if (desc.extent.width == 0 || desc.extent.height == 0) {
          return Fail(std::format("image '{}': extent must be non-zero", name));
        }
        if (desc.image_type == VK_IMAGE_TYPE_1D && desc.extent.height != 1) {
          return Fail(std::format("image '{}': 1D image height must be 1", name));
        }
        if (desc.image_type == VK_IMAGE_TYPE_3D && desc.depth == 0) {
          return Fail(std::format("image '{}': 3D image depth must be >= 1", name));
        }
        if (desc.image_type != VK_IMAGE_TYPE_3D && desc.depth != 1) {
          return Fail(std::format("image '{}': depth must be 1 for non-3D images", name));
        }
        if (desc.image_type == VK_IMAGE_TYPE_3D && desc.array_layers != 1) {
          return Fail(std::format("image '{}': 3D images require array_layers == 1", name));
        }
        if (desc.aspect == 0) {
          return Fail(std::format("image '{}': aspect must be non-zero", name));
        }
        if (desc.mip_levels == 0 || desc.array_layers == 0) {
          return Fail(std::format("image '{}': mip_levels and array_layers must be >= 1", name));
        }
        for (VkFormat view_format : desc.view_formats) {
          if (view_format == VK_FORMAT_UNDEFINED) {
            return Fail(std::format("image '{}': view_formats must not contain UNDEFINED", name));
          }
        }
        if (slot.origin != ResourceOrigin::Transient && slot.image == VK_NULL_HANDLE) {
          return Fail(std::format("image '{}': VkImage must not be null", name));
        }
      } else {
        if (slot.buffer_desc.size == 0) {
          return Fail(std::format("buffer '{}': size must be > 0", name));
        }
        if (slot.origin != ResourceOrigin::Transient && slot.buffer == VK_NULL_HANDLE) {
          return Fail(std::format("buffer '{}': VkBuffer must not be null", name));
        }
      }
      return true;
    };
    for (ImageHandle handle : image_handles_) {
      const ResourceSlot &slot = image_slots_[handle.index];
      if (!validate_resource(slot, OriginName(slot.origin))) {
        return false;
      }
    }
    for (BufferHandle handle : buffer_handles_) {
      const ResourceSlot &slot = buffer_slots_[handle.index];
      if (!validate_resource(slot, OriginName(slot.origin))) {
        return false;
      }
    }

    auto make_resource_key = [](ResourceKind kind, std::uint32_t slot_index) -> std::uint64_t {
      return (static_cast<std::uint64_t>(kind == ResourceKind::Image ? 1 : 0) << 32) | slot_index;
    };

    // ---- Validate releases --------------------------------------------------
    std::vector<ValidatedRelease> validated_releases;
    std::vector<ValidatedRelease> explicit_releases;
    std::unordered_set<std::uint64_t> released_keys;
    for (const ReleaseDecl &release : releases_) {
      ResourceSlot *slot = FindImageSlot(release.handle);
      if (slot == nullptr) {
        return Fail("ReleaseImage: unknown or stale image handle");
      }
      if (release.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        return Fail(
            std::format("ReleaseImage '{}': final layout must not be UNDEFINED", SlotName(*slot)));
      }
      const std::uint32_t slot_index = release.handle.index;
      const std::uint64_t key = make_resource_key(ResourceKind::Image, slot_index);
      if (!released_keys.insert(key).second) {
        return Fail(std::format("ReleaseImage: duplicate release for image '{}'", SlotName(*slot)));
      }
      explicit_releases.push_back(ValidatedRelease{slot_index, release.layout});
      validated_releases.push_back(ValidatedRelease{slot_index, release.layout});
    }
    // Implicit postamble releases from SetFinalLayout(); explicit ReleaseImage()
    // for the same image takes precedence.
    for (ImageHandle handle : image_handles_) {
      const ResourceSlot &slot = image_slots_[handle.index];
      if (!slot.has_final_layout) {
        continue;
      }
      const std::uint64_t key = make_resource_key(ResourceKind::Image, handle.index);
      if (released_keys.contains(key)) {
        continue;
      }
      if (slot.final_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        return Fail(std::format("image '{}': final layout must not be UNDEFINED", SlotName(slot)));
      }
      released_keys.insert(key);
      validated_releases.push_back(ValidatedRelease{handle.index, slot.final_layout});
    }

    // ---- Validate passes and resolve uses -----------------------------------
    const std::uint32_t pass_count = static_cast<std::uint32_t>(passes_.size());
    std::vector<ValidatedPass> validated_passes(pass_count);
    std::unordered_map<std::string, std::uint32_t> pass_names;
    for (std::uint32_t i = 0; i < pass_count; ++i) {
      const PassRecord &pass = passes_[i];
      if (pass.name.empty()) {
        return Fail("pass name must not be empty");
      }
      if (!pass_names.emplace(pass.name, i).second) {
        return Fail(std::format("duplicate pass name '{}'", pass.name));
      }
    }

    for (std::uint32_t i = 0; i < pass_count; ++i) {
      const PassRecord &pass = passes_[i];
      ValidatedPass &validated = validated_passes[i];
      validated.side_effect = pass.side_effect;
      validated.queue_index = pass.queue_index;

      std::unordered_set<std::uint64_t> seen_resources;
      for (const ResourceUseDecl &use : pass.uses) {
        const bool handle_valid =
            use.kind == ResourceKind::Image
                ? static_cast<bool>(ImageHandle{use.handle_index, use.handle_generation})
                : static_cast<bool>(BufferHandle{use.handle_index, use.handle_generation});
        if (!handle_valid) {
          return Fail(std::format("pass '{}': invalid resource handle", pass.name));
        }
        std::uint32_t slot_index = 0;
        ResourceSlot *slot =
            ResolveHandle(use.kind, use.handle_index, use.handle_generation, slot_index);
        if (slot == nullptr) {
          return Fail(std::format("pass '{}': unknown or stale resource handle", pass.name));
        }
        const std::string &resource_name = SlotName(*slot);
        const std::uint64_t key = make_resource_key(use.kind, slot_index);
        if (!seen_resources.insert(key).second) {
          return Fail(std::format("pass '{}': resource '{}' is declared more than once", pass.name,
                                  resource_name));
        }

        std::string error;
        if (!ValidateAccess(use.kind, use.stage, use.access, use.layout, error)) {
          return Fail(std::format("pass '{}' resource '{}': {}", pass.name, resource_name, error));
        }
        const bool is_write = IsWriteAccess(use.access);
        const bool has_read = HasReadAccess(use.access);
        if (use.mode == UseMode::Read && (is_write || !has_read)) {
          return Fail(std::format("pass '{}' resource '{}': Read() requires read-only access flags",
                                  pass.name, resource_name));
        }
        if (use.mode == UseMode::Write && !is_write) {
          return Fail(std::format("pass '{}' resource '{}': Write() requires a write access flag",
                                  pass.name, resource_name));
        }
        if (use.mode == UseMode::ReadWrite && !(is_write && has_read)) {
          return Fail(std::format(
              "pass '{}' resource '{}': ReadWrite() requires both read and write access flags",
              pass.name, resource_name));
        }

        ResolvedRange resolved_range{};
        ImageViewDesc resolved_image_view = use.image_view;
        if (use.kind == ResourceKind::Image) {
          if (!ResolveRange(slot->image_desc, use.range, resolved_range, error)) {
            return Fail(
                std::format("pass '{}' resource '{}': {}", pass.name, resource_name, error));
          }
          if (HasCustomImageView(use.image_view)) {
            if (use.image_view.format != VK_FORMAT_UNDEFINED
                && !ImageAllowsViewFormat(slot->image_desc, use.image_view.format)) {
              return Fail(std::format(
                  "pass '{}' resource '{}': view format {} is neither the image format nor listed "
                  "in RenderImageDesc::view_formats",
                  pass.name, resource_name, static_cast<int>(use.image_view.format)));
            }
            VkImageViewType resolved_view_type = VK_IMAGE_VIEW_TYPE_2D;
            if (!ResolveImageViewType(slot->image_desc, resolved_range, use.image_view,
                                      resolved_view_type, error)) {
              return Fail(
                  std::format("pass '{}' resource '{}': {}", pass.name, resource_name, error));
            }
            resolved_image_view.view_type = resolved_view_type;
          }
        } else {
          resolved_range = ResolvedRange{0, 1, 0, 1};
          if (HasCustomBufferView(use.buffer_view)) {
            if (use.buffer_view.offset >= slot->buffer_desc.size) {
              return Fail(std::format("pass '{}' buffer '{}': view offset is out of range",
                                      pass.name, resource_name));
            }
            if (use.buffer_view.range != VK_WHOLE_SIZE
                && (use.buffer_view.range == 0
                    || use.buffer_view.range > slot->buffer_desc.size - use.buffer_view.offset)) {
              return Fail(std::format("pass '{}' buffer '{}': view range is out of bounds",
                                      pass.name, resource_name));
            }
          }
        }

        validated.uses.push_back(ResolvedUse{
            .slot_index = slot_index,
            .kind = use.kind,
            .mode = use.mode,
            .stage = use.stage,
            .access = use.access,
            .layout = use.layout,
            .range = resolved_range,
            .image_view = resolved_image_view,
            .buffer_view = use.buffer_view,
        });
      }

      // ---- Validate graph-managed rendering targets -------------------------
      const PassRenderDecl &render_decl = pass.render;
      CompiledRenderPass &compiled_render = validated.render_pass;
      compiled_render.auto_viewport_scissor = render_decl.auto_viewport_scissor;
      compiled_render.layer_count = 1;
      const bool has_targets = !render_decl.colors.empty() || render_decl.has_depth;
      if (has_targets) {
        VkExtent2D base_extent{};
        bool have_base_extent = false;

        auto add_attachment = [&](ImageHandle handle, const char *role, VkPipelineStageFlags2 stage,
                                  VkAccessFlags2 access, VkImageLayout layout,
                                  std::uint32_t &out_slot) -> bool {
          if (!handle) {
            return Fail(std::format("pass '{}': invalid {} image handle", pass.name, role));
          }
          std::uint32_t slot_index = 0;
          ResourceSlot *slot =
              ResolveHandle(ResourceKind::Image, handle.index, handle.generation, slot_index);
          if (slot == nullptr) {
            return Fail(
                std::format("pass '{}': unknown or stale {} image handle", pass.name, role));
          }
          const std::uint64_t key = make_resource_key(ResourceKind::Image, slot_index);
          if (!seen_resources.insert(key).second) {
            return Fail(std::format("pass '{}': resource '{}' is declared more than once",
                                    pass.name, SlotName(*slot)));
          }
          std::string error;
          if (!ValidateAccess(ResourceKind::Image, stage, access, layout, error)) {
            return Fail(
                std::format("pass '{}' {} '{}': {}", pass.name, role, SlotName(*slot), error));
          }
          if (!IsWriteAccess(access)) {
            return Fail(
                std::format("pass '{}' {} '{}': attachment access must include a write flag",
                            pass.name, role, SlotName(*slot)));
          }
          ResolvedRange resolved{};
          if (!ResolveRange(slot->image_desc, SubresourceRange::Full(), resolved, error)) {
            return Fail(
                std::format("pass '{}' {} '{}': {}", pass.name, role, SlotName(*slot), error));
          }
          validated.uses.push_back(ResolvedUse{
              .slot_index = slot_index,
              .kind = ResourceKind::Image,
              .mode = UseMode::Write,
              .stage = stage,
              .access = access,
              .layout = layout,
              .range = resolved,
          });
          out_slot = slot_index;
          return true;
        };

        auto track_extent = [&](const RenderImageDesc &desc, const std::string &name) -> bool {
          if (!have_base_extent) {
            base_extent = desc.extent;
            have_base_extent = true;
            return true;
          }
          if (desc.extent.width != base_extent.width || desc.extent.height != base_extent.height) {
            return Fail(std::format("pass '{}': attachment '{}' extent {}x{} differs from {}x{}",
                                    pass.name, name, desc.extent.width, desc.extent.height,
                                    base_extent.width, base_extent.height));
          }
          return true;
        };

        for (const ColorTargetDecl &decl : render_decl.colors) {
          const ColorTargetDesc &desc = decl.desc;
          CompiledAttachment attachment{};
          if (!add_attachment(decl.image, "color target", desc.stage, desc.access, desc.layout,
                              attachment.slot_index)) {
            return false;
          }
          const ResourceSlot &slot = SlotAt(ResourceKind::Image, attachment.slot_index);
          if ((slot.image_desc.aspect & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
            return Fail(std::format("pass '{}': color target '{}' is not a color image", pass.name,
                                    SlotName(slot)));
          }
          if (!track_extent(slot.image_desc, SlotName(slot))) {
            return false;
          }
          attachment.load_op = desc.load_op;
          attachment.store_op = desc.store_op;
          attachment.clear_value = desc.clear_value;
          attachment.layout = desc.layout;
          if (desc.resolve.image) {
            if (desc.resolve.mode == VK_RESOLVE_MODE_NONE) {
              return Fail(std::format("pass '{}': resolve target '{}' uses resolve mode NONE",
                                      pass.name, SlotName(slot)));
            }
            CompiledAttachment &att = attachment;
            if (!add_attachment(desc.resolve.image, "resolve target", desc.resolve.stage,
                                desc.resolve.access, desc.resolve.layout, att.resolve_slot_index)) {
              return false;
            }
            const ResourceSlot &resolve_slot = SlotAt(ResourceKind::Image, att.resolve_slot_index);
            if ((resolve_slot.image_desc.aspect & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
              return Fail(std::format("pass '{}': resolve target '{}' is not a color image",
                                      pass.name, SlotName(resolve_slot)));
            }
            if (resolve_slot.image_desc.format != slot.image_desc.format
                || resolve_slot.image_desc.extent.width != slot.image_desc.extent.width
                || resolve_slot.image_desc.extent.height != slot.image_desc.extent.height) {
              return Fail(std::format(
                  "pass '{}': resolve target '{}' must match color target '{}' format and extent",
                  pass.name, SlotName(resolve_slot), SlotName(slot)));
            }
            if (slot.image_desc.samples == VK_SAMPLE_COUNT_1_BIT) {
              return Fail(std::format(
                  "pass '{}': color target '{}' must be multisampled when resolve is used",
                  pass.name, SlotName(slot)));
            }
            if (resolve_slot.image_desc.samples != VK_SAMPLE_COUNT_1_BIT) {
              return Fail(std::format("pass '{}': resolve target '{}' must be single-sampled",
                                      pass.name, SlotName(resolve_slot)));
            }
            att.has_resolve = true;
            att.resolve_mode = desc.resolve.mode;
            att.resolve_layout = desc.resolve.layout;
          }
          compiled_render.colors.push_back(std::move(attachment));
        }

        if (render_decl.has_depth) {
          const DepthStencilTargetDesc &desc = render_decl.depth.desc;
          CompiledAttachment attachment{};
          if (!add_attachment(render_decl.depth.image, "depth/stencil target", desc.stage,
                              desc.access, desc.layout, attachment.slot_index)) {
            return false;
          }
          const ResourceSlot &slot = SlotAt(ResourceKind::Image, attachment.slot_index);
          if ((slot.image_desc.aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
              == 0) {
            return Fail(
                std::format("pass '{}': depth/stencil target '{}' has no depth/stencil aspect",
                            pass.name, SlotName(slot)));
          }
          if (!track_extent(slot.image_desc, SlotName(slot))) {
            return false;
          }
          attachment.load_op = desc.load_op;
          attachment.store_op = desc.store_op;
          attachment.clear_value = desc.clear_value;
          attachment.layout = desc.layout;
          if (desc.resolve.image) {
            if (desc.resolve.mode == VK_RESOLVE_MODE_NONE) {
              return Fail(
                  std::format("pass '{}': depth/stencil resolve target '{}' uses resolve "
                              "mode NONE",
                              pass.name, SlotName(slot)));
            }
            if (!add_attachment(desc.resolve.image, "depth/stencil resolve target",
                                desc.resolve.stage, desc.resolve.access, desc.resolve.layout,
                                attachment.resolve_slot_index)) {
              return false;
            }
            const ResourceSlot &resolve_slot =
                SlotAt(ResourceKind::Image, attachment.resolve_slot_index);
            if ((resolve_slot.image_desc.aspect
                 & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
                == 0) {
              return Fail(std::format(
                  "pass '{}': depth/stencil resolve target '{}' has no depth/stencil aspect",
                  pass.name, SlotName(resolve_slot)));
            }
            if (resolve_slot.image_desc.aspect != slot.image_desc.aspect) {
              return Fail(std::format(
                  "pass '{}': depth/stencil resolve target '{}' aspect must match target '{}'",
                  pass.name, SlotName(resolve_slot), SlotName(slot)));
            }
            if (resolve_slot.image_desc.format != slot.image_desc.format
                || resolve_slot.image_desc.extent.width != slot.image_desc.extent.width
                || resolve_slot.image_desc.extent.height != slot.image_desc.extent.height) {
              return Fail(std::format(
                  "pass '{}': depth/stencil resolve target '{}' must match target '{}' format "
                  "and extent",
                  pass.name, SlotName(resolve_slot), SlotName(slot)));
            }
            if (slot.image_desc.samples == VK_SAMPLE_COUNT_1_BIT) {
              return Fail(std::format(
                  "pass '{}': depth/stencil target '{}' must be multisampled when resolve is used",
                  pass.name, SlotName(slot)));
            }
            if (resolve_slot.image_desc.samples != VK_SAMPLE_COUNT_1_BIT) {
              return Fail(
                  std::format("pass '{}': depth/stencil resolve target '{}' must be single-sampled",
                              pass.name, SlotName(resolve_slot)));
            }
            attachment.has_resolve = true;
            attachment.resolve_mode = desc.resolve.mode;
            attachment.resolve_layout = desc.resolve.layout;
          }
          compiled_render.has_depth = true;
          compiled_render.depth = attachment;
        }

        VkRect2D render_area{};
        if (render_decl.has_render_area) {
          render_area = render_decl.render_area;
          if (render_area.extent.width == 0 || render_area.extent.height == 0) {
            return Fail(std::format("pass '{}': render area extent must be non-zero", pass.name));
          }
        } else {
          render_area = VkRect2D{.offset = {0, 0}, .extent = base_extent};
        }
        if (render_area.offset.x < 0 || render_area.offset.y < 0
            || static_cast<std::uint32_t>(render_area.offset.x) + render_area.extent.width
                   > base_extent.width
            || static_cast<std::uint32_t>(render_area.offset.y) + render_area.extent.height
                   > base_extent.height) {
          return Fail(
              std::format("pass '{}': render area is outside the attachment extent", pass.name));
        }
        compiled_render.render_area = render_area;
        compiled_render.auto_rendering = !render_decl.custom_rendering;
      } else {
        if (render_decl.has_render_area || !render_decl.auto_viewport_scissor) {
          return Fail(
              std::format("pass '{}': rendering options require at least one color or depth target",
                          pass.name));
        }
      }

      for (const std::string &after_name : pass.after) {
        auto it = pass_names.find(after_name);
        if (it == pass_names.end()) {
          return Fail(std::format("pass '{}': After() references unknown pass '{}'", pass.name,
                                  after_name));
        }
        validated.after_nodes.push_back(it->second);
      }
    }

    // ---- Build dependency DAG from declared accesses ------------------------
    std::vector<std::vector<std::uint32_t>> data_out(pass_count);
    std::vector<std::vector<std::uint32_t>> order_out(pass_count);

    struct ConflictState {
      std::uint32_t last_writer = kInvalidNode;
      std::vector<std::uint32_t> readers;
    };

    std::vector<std::vector<ConflictState>> conflict_images(image_slots_.size());
    std::vector<std::vector<ConflictState>> conflict_buffers(buffer_slots_.size());

    auto get_conflict = [&](ResourceKind kind, std::uint32_t slot_index,
                            const ResourceSlot &slot) -> std::vector<ConflictState> & {
      auto &vec =
          kind == ResourceKind::Image ? conflict_images[slot_index] : conflict_buffers[slot_index];
      if (vec.empty()) {
        vec.resize(SubresourceCount(slot));
      }
      return vec;
    };

    auto process_conflict = [&](ConflictState &state, std::uint32_t node, bool is_write,
                                bool has_read) {
      if (is_write) {
        if (state.last_writer != kInvalidNode && state.last_writer != node) {
          if (has_read) {
            data_out[state.last_writer].push_back(node);
          } else {
            order_out[state.last_writer].push_back(node);
          }
        }
        for (std::uint32_t reader : state.readers) {
          if (reader != node) {
            order_out[reader].push_back(node);
          }
        }
        state.last_writer = node;
        state.readers.clear();
      } else {
        if (state.last_writer != kInvalidNode && state.last_writer != node) {
          data_out[state.last_writer].push_back(node);
        }
        if (std::find(state.readers.begin(), state.readers.end(), node) == state.readers.end()) {
          state.readers.push_back(node);
        }
      }
    };

    for (std::uint32_t i = 0; i < pass_count; ++i) {
      const ValidatedPass &pass = validated_passes[i];
      for (const ResolvedUse &use : pass.uses) {
        ResourceSlot &slot = SlotAt(use.kind, use.slot_index);
        const bool is_write = IsWriteAccess(use.access);
        const bool has_read = HasReadAccess(use.access);
        auto &conflicts = get_conflict(use.kind, use.slot_index, slot);
        if (use.kind == ResourceKind::Buffer) {
          process_conflict(conflicts[0], i, is_write, has_read);
          continue;
        }
        const AspectList aspects = SplitAspects(use.range.aspect);
        for (std::uint32_t ai = 0; ai < aspects.count; ++ai) {
          const VkImageAspectFlags aspect = aspects.bits[ai];
          for (std::uint32_t layer = use.range.base_layer;
               layer < use.range.base_layer + use.range.layer_count; ++layer) {
            for (std::uint32_t mip = use.range.base_mip;
                 mip < use.range.base_mip + use.range.mip_count; ++mip) {
              process_conflict(conflicts[SubresourceIndex(slot.image_desc, aspect, layer, mip)], i,
                               is_write, has_read);
            }
          }
        }
      }
      for (std::uint32_t after : pass.after_nodes) {
        if (after != i) {
          order_out[after].push_back(i);
        }
      }
    }

    auto dedupe = [](std::vector<std::uint32_t> &edges) {
      std::sort(edges.begin(), edges.end());
      edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    };
    for (std::uint32_t i = 0; i < pass_count; ++i) {
      dedupe(data_out[i]);
      dedupe(order_out[i]);
    }

    std::vector<std::vector<std::uint32_t>> union_out(pass_count);
    for (std::uint32_t i = 0; i < pass_count; ++i) {
      union_out[i] = data_out[i];
      union_out[i].insert(union_out[i].end(), order_out[i].begin(), order_out[i].end());
      dedupe(union_out[i]);
    }

    // ---- Dead code elimination ---------------------------------------------
    std::vector<std::uint8_t> live(pass_count, 0);
    if (options.enable_dead_code_elimination) {
      for (std::uint32_t i = 0; i < pass_count; ++i) {
        if (validated_passes[i].side_effect) {
          live[i] = 1;
        }
        for (const ResolvedUse &use : validated_passes[i].uses) {
          if (!IsWriteAccess(use.access)) {
            continue;
          }
          const ResourceSlot &slot = SlotAt(use.kind, use.slot_index);
          const std::uint64_t key = make_resource_key(use.kind, use.slot_index);
          if (slot.origin != ResourceOrigin::Transient || released_keys.contains(key)) {
            live[i] = 1;
          }
        }
      }
      std::vector<std::vector<std::uint32_t>> reverse_data(pass_count);
      for (std::uint32_t u = 0; u < pass_count; ++u) {
        for (std::uint32_t v : data_out[u]) {
          reverse_data[v].push_back(u);
        }
      }
      std::vector<std::uint32_t> queue;
      for (std::uint32_t i = 0; i < pass_count; ++i) {
        if (live[i] != 0) {
          queue.push_back(i);
        }
      }
      for (std::size_t head = 0; head < queue.size(); ++head) {
        for (std::uint32_t producer : reverse_data[queue[head]]) {
          if (live[producer] == 0) {
            live[producer] = 1;
            queue.push_back(producer);
          }
        }
      }
    } else {
      std::fill(live.begin(), live.end(), 1);
    }

    // ---- Schedule live passes ----------------------------------------------
    std::vector<std::uint32_t> indegree(pass_count, 0);
    std::uint32_t live_count = 0;
    for (std::uint32_t i = 0; i < pass_count; ++i) {
      if (live[i] == 0) {
        continue;
      }
      ++live_count;
      for (std::uint32_t v : union_out[i]) {
        if (live[v] != 0) {
          ++indegree[v];
        }
      }
    }

    std::vector<std::uint32_t> topo_order;
    topo_order.reserve(live_count);
    {
      std::vector<std::uint32_t> check_indegree = indegree;
      std::vector<std::uint32_t> queue;
      for (std::uint32_t i = 0; i < pass_count; ++i) {
        if (live[i] != 0 && check_indegree[i] == 0) {
          queue.push_back(i);
        }
      }
      for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::uint32_t u = queue[head];
        topo_order.push_back(u);
        for (std::uint32_t v : union_out[u]) {
          if (live[v] != 0 && --check_indegree[v] == 0) {
            queue.push_back(v);
          }
        }
      }
      if (topo_order.size() != live_count) {
        return Fail("dependency cycle detected in render graph");
      }
    }

    std::vector<std::uint32_t> critical_depth(pass_count, 0);
    for (auto it = topo_order.rbegin(); it != topo_order.rend(); ++it) {
      const std::uint32_t u = *it;
      for (std::uint32_t v : union_out[u]) {
        if (live[v] != 0) {
          critical_depth[u] = std::max(critical_depth[u], critical_depth[v] + 1);
        }
      }
    }

    std::vector<std::uint32_t> ready;
    for (std::uint32_t i = 0; i < pass_count; ++i) {
      if (live[i] != 0 && indegree[i] == 0) {
        ready.push_back(i);
      }
    }
    std::vector<std::uint32_t> scheduled;
    scheduled.reserve(live_count);
    while (!ready.empty()) {
      std::size_t best_pos = 0;
      for (std::size_t i = 1; i < ready.size(); ++i) {
        const std::uint32_t candidate = ready[i];
        const std::uint32_t best = ready[best_pos];
        if (options.keep_program_order) {
          if (candidate < best) {
            best_pos = i;
          }
        } else if (critical_depth[candidate] > critical_depth[best]
                   || (critical_depth[candidate] == critical_depth[best] && candidate < best)) {
          best_pos = i;
        }
      }
      const std::uint32_t chosen = ready[best_pos];
      ready.erase(ready.begin() + static_cast<std::ptrdiff_t>(best_pos));
      scheduled.push_back(chosen);
      for (std::uint32_t v : union_out[chosen]) {
        if (live[v] != 0 && --indegree[v] == 0) {
          ready.push_back(v);
        }
      }
    }
    if (scheduled.size() != live_count) {
      return Fail("dependency cycle detected in render graph");
    }

    for (std::uint32_t i = 0; i < pass_count; ++i) {
      if (live[i] == 0) {
        eliminated_pass_indices_.push_back(i);
      }
    }

    auto add_dependency = [&](std::uint32_t from, std::uint32_t to, bool is_data,
                              bool is_order) -> void {
      if (from == to || live[from] == 0 || live[to] == 0) {
        return;
      }
      const std::string &from_name = passes_[from].name;
      const std::string &to_name = passes_[to].name;
      for (PassDependencyPlan &existing : dependencies_) {
        if (existing.from == from_name && existing.to == to_name) {
          existing.data = existing.data || is_data;
          existing.order = existing.order || is_order;
          return;
        }
      }
      dependencies_.push_back(PassDependencyPlan{
          .from = from_name,
          .to = to_name,
          .data = is_data,
          .order = is_order,
      });
    };
    for (std::uint32_t u = 0; u < pass_count; ++u) {
      if (live[u] == 0) {
        continue;
      }
      for (std::uint32_t v : data_out[u]) {
        add_dependency(u, v, true, false);
      }
      for (std::uint32_t v : order_out[u]) {
        add_dependency(u, v, false, true);
      }
    }

    // ---- Infer / validate usages -------------------------------------------
    std::vector<VkImageUsageFlags> required_img_usage(image_slots_.size(), 0);
    std::vector<VkBufferUsageFlags> required_buf_usage(buffer_slots_.size(), 0);
    std::vector<std::uint8_t> used_img(image_slots_.size(), 0);
    std::vector<std::uint8_t> used_buf(buffer_slots_.size(), 0);
    std::vector<std::uint8_t> view_requested_img(image_slots_.size(), 0);

    for (ImageHandle handle : image_handles_) {
      image_slots_[handle.index].effective_image_flags =
          image_slots_[handle.index].image_desc.flags;
    }
    for (std::uint32_t node : scheduled) {
      for (const ResolvedUse &use : validated_passes[node].uses) {
        if (use.kind == ResourceKind::Image) {
          used_img[use.slot_index] = 1;
          required_img_usage[use.slot_index] |= RequiredImageUsage(use.access, use.layout);
          ResourceSlot &slot = image_slots_[use.slot_index];
          if (!slot.image_desc.view_formats.empty()) {
            slot.effective_image_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
          }
          if (HasCustomImageView(use.image_view)) {
            view_requested_img[use.slot_index] = 1;
            if (use.image_view.format != VK_FORMAT_UNDEFINED
                && use.image_view.format != slot.image_desc.format) {
              slot.effective_image_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            }
            if (use.image_view.view_type == VK_IMAGE_VIEW_TYPE_CUBE
                || use.image_view.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
              slot.effective_image_flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
            }
          }
        } else {
          used_buf[use.slot_index] = 1;
          required_buf_usage[use.slot_index] |=
              RequiredBufferUsage(use.access, HasCustomBufferView(use.buffer_view));
        }
      }
    }

    auto resolve_usage = [&](ResourceSlot &slot, std::uint32_t required_usage, bool used) -> bool {
      const std::uint32_t declared_usage =
          slot.kind == ResourceKind::Image ? slot.image_desc.usage : slot.buffer_desc.usage;
      std::uint32_t effective = declared_usage;
      if (declared_usage == 0) {
        if (slot.origin == ResourceOrigin::Transient) {
          effective = required_usage;
        }
      } else if ((declared_usage & required_usage) != required_usage) {
        return Fail(std::format("{} '{}': usage flags do not cover its declared accesses",
                                KindName(slot.kind), SlotName(slot)));
      }
      if (slot.origin == ResourceOrigin::Transient && used && effective == 0) {
        return Fail(
            std::format("transient {} '{}': cannot infer Vulkan usage flags from its accesses",
                        KindName(slot.kind), SlotName(slot)));
      }
      if (slot.kind == ResourceKind::Image) {
        slot.effective_image_usage = effective;
      } else {
        slot.effective_buffer_usage = effective;
      }
      return true;
    };

    for (ImageHandle handle : image_handles_) {
      const std::uint32_t i = handle.index;
      if (!resolve_usage(image_slots_[i], required_img_usage[i], used_img[i] != 0)) {
        return false;
      }
      if (view_requested_img[i] != 0 && !ImageSupportsView(image_slots_[i].effective_image_usage)) {
        return Fail(std::format(
            "image '{}': custom image views require a view-compatible usage bit (sampled, storage, "
            "attachment, input attachment or transient attachment)",
            SlotName(image_slots_[i])));
      }
    }
    for (BufferHandle handle : buffer_handles_) {
      const std::uint32_t i = handle.index;
      if (!resolve_usage(buffer_slots_[i], required_buf_usage[i], used_buf[i] != 0)) {
        return false;
      }
    }

    // ---- Build compiled pass skeletons in scheduled order -------------------
    compiled_passes_.clear();
    compiled_passes_.reserve(scheduled.size());
    for (const std::uint32_t node : scheduled) {
      const ValidatedPass &pass = validated_passes[node];
      CompiledPass compiled_pass;
      compiled_pass.pass_decl_index = node;
      compiled_pass.render_pass = pass.render_pass;
      compiled_pass.uses = pass.uses;
      compiled_passes_.push_back(std::move(compiled_pass));
    }

    if (!ComputeBarriers(validated_releases)) {
      return false;
    }

    // ---- Build command batches ---------------------------------------------
    batches_.clear();
    for (std::uint32_t sched_pos = 0; sched_pos < scheduled.size(); ++sched_pos) {
      const std::uint32_t node = scheduled[sched_pos];
      const std::uint32_t queue_index = validated_passes[node].queue_index;
      if (batches_.empty() || batches_.back().queue_index != queue_index) {
        batches_.push_back(BatchPlan{
            .queue_index = queue_index,
            .first_pass = sched_pos,
            .pass_count = 1,
        });
      } else {
        batches_.back().pass_count++;
      }
    }
    if (memory_aliasing_enabled_ && batches_.size() > 1) {
      // Aliasing lifetime barriers assume scheduled order; chain batches.
      for (std::size_t b = 1; b < batches_.size(); ++b) {
        batches_[b].wait_batches.push_back(static_cast<std::uint32_t>(b - 1));
      }
    } else if (batches_.size() > 1) {
      std::unordered_map<std::string, std::uint32_t> pass_batch;
      for (std::uint32_t b = 0; b < batches_.size(); ++b) {
        const BatchPlan &batch = batches_[b];
        for (std::uint32_t p = 0; p < batch.pass_count; ++p) {
          const std::uint32_t decl_index = compiled_passes_[batch.first_pass + p].pass_decl_index;
          pass_batch.emplace(passes_[decl_index].name, b);
        }
      }
      for (const PassDependencyPlan &dependency : dependencies_) {
        const auto from_it = pass_batch.find(dependency.from);
        const auto to_it = pass_batch.find(dependency.to);
        if (from_it == pass_batch.end() || to_it == pass_batch.end()) {
          continue;
        }
        const std::uint32_t from_batch = from_it->second;
        const std::uint32_t to_batch = to_it->second;
        if (from_batch >= to_batch) {
          continue;
        }
        if (batches_[from_batch].queue_index == batches_[to_batch].queue_index) {
          continue;
        }
        std::vector<std::uint32_t> &waits = batches_[to_batch].wait_batches;
        if (std::find(waits.begin(), waits.end(), from_batch) == waits.end()) {
          waits.push_back(from_batch);
        }
      }
      for (BatchPlan &batch : batches_) {
        std::sort(batch.wait_batches.begin(), batch.wait_batches.end());
      }
    }

    FillTopologyCache(options, validated_releases, explicit_releases);
    plan_built_ = false;
    compiled_ = true;
    recorded_ = false;
    return true;
  }

  auto ComputeBarriers(const std::vector<ValidatedRelease> &validated_releases) -> bool {
    for (CompiledPass &pass : compiled_passes_) {
      pass.barriers_before.clear();
    }
    release_barriers_.clear();
    used_transient_slots_.clear();
    work_images_.resize(image_slots_.size());
    work_buffers_.resize(buffer_slots_.size());
    for (ImageHandle handle : image_handles_) {
      work_images_[handle.index] = image_slots_[handle.index].state;
    }
    for (BufferHandle handle : buffer_handles_) {
      work_buffers_[handle.index] = buffer_slots_[handle.index].state;
    }
    track_images_.assign(image_slots_.size(), UsageTrack{});
    track_buffers_.assign(buffer_slots_.size(), UsageTrack{});
    seen_transient_images_.assign(image_slots_.size(), 0);
    seen_transient_buffers_.assign(buffer_slots_.size(), 0);
    raw_barriers_.clear();

    for (std::size_t sched_pos = 0; sched_pos < compiled_passes_.size(); ++sched_pos) {
      CompiledPass &compiled_pass = compiled_passes_[sched_pos];
      const std::uint32_t node = compiled_pass.pass_decl_index;
      raw_barriers_.clear();

      for (const ResolvedUse &use : compiled_pass.uses) {
        ResourceSlot &slot = SlotAt(use.kind, use.slot_index);
        std::vector<SubresourceState> &states = use.kind == ResourceKind::Image
                                                    ? work_images_[use.slot_index]
                                                    : work_buffers_[use.slot_index];
        UsageTrack &track = use.kind == ResourceKind::Image ? track_images_[use.slot_index]
                                                            : track_buffers_[use.slot_index];
        if (!track.used) {
          track.used = true;
          track.first = sched_pos;
          if (slot.origin == ResourceOrigin::Transient) {
            slot.lifetime_first = sched_pos;
            slot.first_use_stage = use.stage;
            slot.first_use_access = use.access;
          }
        }
        track.last = sched_pos;
        if (slot.origin == ResourceOrigin::Transient) {
          slot.lifetime_last = sched_pos;
          slot.last_use_stage = use.stage;
          slot.last_use_access = use.access;
          if (use.kind == ResourceKind::Image) {
            seen_transient_images_[use.slot_index] = 1;
          } else {
            seen_transient_buffers_[use.slot_index] = 1;
          }
        }

        const bool is_image = use.kind == ResourceKind::Image;
        const VkImageLayout new_layout = is_image ? use.layout : VK_IMAGE_LAYOUT_UNDEFINED;
        const bool use_is_write = IsWriteAccess(use.access);
        std::string transient_error;
        auto process_subresource = [&](std::uint32_t mip, std::uint32_t layer,
                                       VkImageAspectFlags aspect) -> bool {
          const auto index = is_image ? SubresourceIndex(slot.image_desc, aspect, layer, mip) : 0;
          SubresourceState &state = states[index];
          if (slot.origin == ResourceOrigin::Transient && !use_is_write && !state.valid) {
            transient_error =
                std::format("transient {} '{}' is read by pass '{}' before being written",
                            KindName(slot.kind), SlotName(slot), passes_[node].name);
            return false;
          }
          const BarrierDecision decision =
              PlanSubresourceTransition(state, use.kind, use.stage, use.access, new_layout);
          if (decision.need_barrier) {
            raw_barriers_.push_back(RawBarrier{
                .slot_index = use.slot_index,
                .kind = use.kind,
                .mip = mip,
                .layer = layer,
                .aspect = is_image ? aspect : 0,
                .src_stage = decision.src_stage,
                .src_access = decision.src_access,
                .dst_stage = use.stage,
                .dst_access = use.access,
                .old_layout = decision.old_layout,
                .new_layout = decision.new_layout,
            });
          }
          return true;
        };

        if (!is_image) {
          if (!process_subresource(0, 0, 0)) {
            return Fail(transient_error);
          }
          continue;
        }
        const AspectList aspects = SplitAspects(use.range.aspect);
        for (std::uint32_t ai = 0; ai < aspects.count; ++ai) {
          const VkImageAspectFlags aspect = aspects.bits[ai];
          for (std::uint32_t layer = use.range.base_layer;
               layer < use.range.base_layer + use.range.layer_count; ++layer) {
            for (std::uint32_t mip = use.range.base_mip;
                 mip < use.range.base_mip + use.range.mip_count; ++mip) {
              if (!process_subresource(mip, layer, aspect)) {
                return Fail(transient_error);
              }
            }
          }
        }
      }

      MergeRawBarriers(raw_barriers_, compiled_pass.barriers_before);
    }

    for (ImageHandle handle : image_handles_) {
      const std::uint32_t i = handle.index;
      ResourceSlot &slot = image_slots_[i];
      slot.frame_used = track_images_[i].used;
      slot.frame_first = track_images_[i].first;
      slot.frame_last = track_images_[i].last;
      if (seen_transient_images_[i] != 0) {
        used_transient_slots_.push_back(TransientSlotRef{ResourceKind::Image, i});
      }
    }
    for (BufferHandle handle : buffer_handles_) {
      const std::uint32_t i = handle.index;
      ResourceSlot &slot = buffer_slots_[i];
      slot.frame_used = track_buffers_[i].used;
      slot.frame_first = track_buffers_[i].first;
      slot.frame_last = track_buffers_[i].last;
      if (seen_transient_buffers_[i] != 0) {
        used_transient_slots_.push_back(TransientSlotRef{ResourceKind::Buffer, i});
      }
    }

    // ---- Release barriers (final external layout) ---------------------------
    for (const ValidatedRelease &release : validated_releases) {
      ResourceSlot &slot = image_slots_[release.slot_index];
      std::vector<SubresourceState> &states = work_images_[release.slot_index];
      raw_barriers_.clear();
      const std::uint32_t mips = slot.image_desc.mip_levels;
      const std::uint32_t layers = slot.image_desc.array_layers;
      const AspectList aspects = SplitAspects(slot.image_desc.aspect);
      for (std::uint32_t ai = 0; ai < aspects.count; ++ai) {
        const VkImageAspectFlags aspect = aspects.bits[ai];
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
          for (std::uint32_t mip = 0; mip < mips; ++mip) {
            SubresourceState &state = states[SubresourceIndex(slot.image_desc, aspect, layer, mip)];
            const VkImageLayout old_layout = state.valid ? state.layout : slot.initial_layout;
            const bool has_prior = state.valid && (state.has_write || state.has_read);
            if (old_layout == release.layout && !has_prior) {
              state.valid = true;
              state.layout = release.layout;
              state.write_stage = 0;
              state.write_access = 0;
              state.has_write = false;
              state.read_stage = 0;
              state.read_access = 0;
              state.has_read = false;
              state.synced_read_stage = 0;
              state.synced_read_access = 0;
              continue;
            }
            VkPipelineStageFlags2 src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            VkAccessFlags2 src_access = 0;
            if (state.valid) {
              const VkPipelineStageFlags2 combined_stage =
                  (state.has_write ? state.write_stage : 0)
                  | (state.has_read ? state.read_stage : 0);
              if (combined_stage != 0) {
                src_stage = combined_stage;
              }
              src_access = (state.has_write ? state.write_access : 0)
                           | (state.has_read ? state.read_access : 0);
            }
            raw_barriers_.push_back(RawBarrier{
                .slot_index = release.slot_index,
                .kind = ResourceKind::Image,
                .mip = mip,
                .layer = layer,
                .aspect = aspect,
                .src_stage = src_stage,
                .src_access = src_access,
                .dst_stage = VK_PIPELINE_STAGE_2_NONE,
                .dst_access = 0,
                .old_layout = old_layout,
                .new_layout = release.layout,
            });
            state.valid = true;
            state.layout = release.layout;
            state.write_stage = 0;
            state.write_access = 0;
            state.has_write = false;
            state.read_stage = 0;
            state.read_access = 0;
            state.has_read = false;
            state.synced_read_stage = 0;
            state.synced_read_access = 0;
          }
        }
      }
      MergeRawBarriers(raw_barriers_, release_barriers_);
    }

    // ---- Commit persistent state and fill plan ------------------------------
    for (ImageHandle handle : image_handles_) {
      ResourceSlot &slot = image_slots_[handle.index];
      if (slot.origin == ResourceOrigin::Persistent) {
        slot.state = work_images_[handle.index];
      }
    }
    for (BufferHandle handle : buffer_handles_) {
      ResourceSlot &slot = buffer_slots_[handle.index];
      if (slot.origin == ResourceOrigin::Persistent) {
        slot.state = work_buffers_[handle.index];
      }
    }

    plan_built_ = false;
    return true;
  }

  auto InternalToBarrierPlans(const std::vector<InternalBarrier> &internal,
                              std::vector<BarrierPlan> &out) const -> void {
    out.clear();
    out.reserve(internal.size());
    for (const InternalBarrier &barrier : internal) {
      const ResourceSlot &slot = SlotAt(barrier.kind, barrier.slot_index);
      BarrierPlan plan;
      plan.resource = SlotName(slot);
      plan.kind = barrier.kind;
      plan.src_stage = barrier.src_stage;
      plan.src_access = barrier.src_access;
      plan.dst_stage = barrier.dst_stage;
      plan.dst_access = barrier.dst_access;
      plan.old_layout = barrier.old_layout;
      plan.new_layout = barrier.new_layout;
      plan.range = barrier.range;
      out.push_back(std::move(plan));
    }
  }

  auto EnsurePlanBuilt() const -> const GraphPlan & {
    if (!compiled_) {
      plan_ = {};
      plan_built_ = true;
      return plan_;
    }
    if (plan_built_) {
      return plan_;
    }
    plan_ = {};
    plan_.passes.reserve(compiled_passes_.size());
    for (const CompiledPass &compiled : compiled_passes_) {
      const PassRecord *pass_record =
          compiled.pass_decl_index < passes_.size() ? &passes_[compiled.pass_decl_index] : nullptr;
      PassPlan pass;
      if (pass_record != nullptr) {
        pass.name = pass_record->name;
        pass.queue_index = pass_record->queue_index;
        pass.side_effect = pass_record->side_effect;
      }
      pass.declaration_index = compiled.pass_decl_index;
      pass.auto_rendering = compiled.render_pass.auto_rendering;
      pass.accesses.reserve(compiled.uses.size());
      for (const ResolvedUse &use : compiled.uses) {
        const ResourceSlot &slot = SlotAt(use.kind, use.slot_index);
        pass.accesses.push_back(AccessPlan{
            .resource = SlotName(slot),
            .kind = use.kind,
            .read = HasReadAccess(use.access),
            .write = IsWriteAccess(use.access),
            .stage = use.stage,
            .access = use.access,
            .layout = use.layout,
            .range = SubresourceRange{use.range.base_mip, use.range.mip_count, use.range.base_layer,
                                      use.range.layer_count, use.range.aspect},
        });
      }
      InternalToBarrierPlans(compiled.barriers_before, pass.barriers_before);
      plan_.total_barriers += static_cast<std::uint32_t>(pass.barriers_before.size());
      plan_.passes.push_back(std::move(pass));
    }
    plan_.eliminated_passes.reserve(eliminated_pass_indices_.size());
    for (const std::uint32_t index : eliminated_pass_indices_) {
      if (index < passes_.size()) {
        plan_.eliminated_passes.push_back(passes_[index].name);
      }
    }
    for (ImageHandle handle : image_handles_) {
      const ResourceSlot &slot = image_slots_[handle.index];
      ResourcePlan resource;
      resource.name = SlotName(slot);
      resource.kind = slot.kind;
      resource.origin = slot.origin;
      resource.used = slot.frame_used;
      resource.first_pass = slot.frame_first;
      resource.last_pass = slot.frame_last;
      const RenderImageDesc &desc = slot.image_desc;
      resource.format = desc.format;
      resource.image_type = desc.image_type;
      resource.extent = {desc.extent.width, desc.extent.height,
                         desc.image_type == VK_IMAGE_TYPE_3D ? desc.depth : 1};
      resource.aspect = desc.aspect;
      resource.mip_levels = desc.mip_levels;
      resource.array_layers = desc.array_layers;
      resource.samples = desc.samples;
      resource.create_flags = slot.effective_image_flags;
      resource.image_usage = slot.effective_image_usage;
      resource.memory_size = slot.memory_size;
      resource.memory_offset = slot.memory_offset;
      resource.memory_aliased = slot.memory_aliased;
      plan_.resources.push_back(std::move(resource));
    }
    for (BufferHandle handle : buffer_handles_) {
      const ResourceSlot &slot = buffer_slots_[handle.index];
      ResourcePlan resource;
      resource.name = SlotName(slot);
      resource.kind = slot.kind;
      resource.origin = slot.origin;
      resource.used = slot.frame_used;
      resource.first_pass = slot.frame_first;
      resource.last_pass = slot.frame_last;
      resource.size = slot.buffer_desc.size;
      resource.buffer_usage = slot.effective_buffer_usage;
      resource.memory_size = slot.memory_size;
      resource.memory_offset = slot.memory_offset;
      resource.memory_aliased = slot.memory_aliased;
      plan_.resources.push_back(std::move(resource));
    }
    plan_.batches = batches_;
    plan_.dependencies = dependencies_;
    InternalToBarrierPlans(release_barriers_, plan_.release_barriers);
    plan_.total_barriers += static_cast<std::uint32_t>(plan_.release_barriers.size());
    plan_built_ = true;
    return plan_;
  }

  auto EmitBarriers(VkCommandBuffer cmd, const vkw::Device &device,
                    const std::vector<InternalBarrier> &barriers) -> bool {
    if (barriers.empty()) {
      return true;
    }
    std::vector<VkImageMemoryBarrier2> &image_barriers = image_barrier_scratch_;
    std::vector<VkBufferMemoryBarrier2> &buffer_barriers = buffer_barrier_scratch_;
    image_barriers.clear();
    buffer_barriers.clear();
    image_barriers.reserve(barriers.size());
    buffer_barriers.reserve(barriers.size());
    for (const InternalBarrier &barrier : barriers) {
      const ResourceSlot &slot = SlotAt(barrier.kind, barrier.slot_index);
      if (barrier.kind == ResourceKind::Image) {
        if (slot.image == VK_NULL_HANDLE) {
          return false;
        }
        image_barriers.push_back(VkImageMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = barrier.src_stage,
            .srcAccessMask = barrier.src_access,
            .dstStageMask = barrier.dst_stage,
            .dstAccessMask = barrier.dst_access,
            .oldLayout = barrier.old_layout,
            .newLayout = barrier.new_layout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = slot.image,
            .subresourceRange = MakeImageSubresourceRange(
                barrier.range.aspect != 0 ? barrier.range.aspect : slot.image_desc.aspect,
                barrier.range.base_mip, barrier.range.mip_count, barrier.range.base_layer,
                barrier.range.layer_count),
        });
      } else {
        if (slot.buffer == VK_NULL_HANDLE) {
          return false;
        }
        buffer_barriers.push_back(VkBufferMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = barrier.src_stage,
            .srcAccessMask = barrier.src_access,
            .dstStageMask = barrier.dst_stage,
            .dstAccessMask = barrier.dst_access,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = slot.buffer,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        });
      }
    }
    vkw::CmdPipelineBarrier2(device, cmd, {},
                             std::span<const VkBufferMemoryBarrier2>(buffer_barriers),
                             std::span<const VkImageMemoryBarrier2>(image_barriers));
    return true;
  }

  auto RecordInternal(std::span<const VkCommandBuffer> batch_cmds, bool per_batch,
                      const vkw::Device &device, vkw::Allocator *allocator,
                      const RecordOptions &options) -> bool {
    error_.clear();
    if (!compiled_) {
      error_ = "Record: render graph is not compiled";
      return false;
    }
    if (recorded_) {
      error_ = "Record: already recorded this frame; call BeginFrame and Compile again";
      return false;
    }
    if (!used_transient_slots_.empty() && allocator == nullptr) {
      error_ = "Record: transient resources require a non-null vkw::Allocator";
      return false;
    }
    if (per_batch) {
      if (batch_cmds.size() != batches_.size()) {
        error_ = "RecordBatches: command buffer count does not match plan batches";
        return false;
      }
    } else if (batch_cmds.size() != 1 || batch_cmds[0] == VK_NULL_HANDLE) {
      error_ = "Record: a valid command buffer is required";
      return false;
    }
    for (const VkCommandBuffer command_buffer : batch_cmds) {
      if (command_buffer == VK_NULL_HANDLE) {
        error_ = "Record: command buffers must not be VK_NULL_HANDLE";
        return false;
      }
    }
    std::vector<VkCommandBuffer> pass_cmds(compiled_passes_.size(),
                                           batch_cmds.empty() ? VK_NULL_HANDLE : batch_cmds[0]);
    VkCommandBuffer release_cmd =
        batch_cmds.empty() ? VK_NULL_HANDLE : batch_cmds[per_batch ? batch_cmds.size() - 1 : 0];
    if (per_batch) {
      for (std::size_t b = 0; b < batches_.size(); ++b) {
        const BatchPlan &batch = batches_[b];
        for (std::uint32_t p = 0; p < batch.pass_count; ++p) {
          const std::size_t pass_index = batch.first_pass + p;
          if (pass_index < pass_cmds.size()) {
            pass_cmds[pass_index] = batch_cmds[b];
          }
        }
      }
    }
    if (!release_barriers_.empty() && release_cmd == VK_NULL_HANDLE) {
      error_ = "Record: release barriers require a command buffer";
      return false;
    }

    const bool use_aliasing =
        memory_aliasing_enabled_ && allocator != nullptr && !used_transient_slots_.empty();
    std::vector<std::vector<VkMemoryBarrier2>> alias_memory_barriers;
    if (!use_aliasing) {
      for (PoolEntry &entry : pool_) {
        entry.used_this_frame = false;
      }

      for (const TransientSlotRef &transient : used_transient_slots_) {
        ResourceSlot &slot = SlotAt(transient.kind, transient.slot_index);
        if (slot.origin != ResourceOrigin::Transient) {
          continue;
        }
        const bool is_image = slot.kind == ResourceKind::Image;
        std::size_t best_entry = pool_.size();
        std::uint64_t best_last_used = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < pool_.size(); ++i) {
          PoolEntry &entry = pool_[i];
          if (entry.used_this_frame || entry.kind != slot.kind) {
            continue;
          }
          // Never reuse a transient resource that may still be referenced by
          // GPU work of an incomplete frame.
          if (entry.last_used_frame > completed_frame_) {
            continue;
          }
          bool matches = false;
          if (is_image) {
            const RenderImageDesc &a = entry.image_desc;
            const RenderImageDesc &b = slot.image_desc;
            matches = a.format == b.format && a.extent.width == b.extent.width
                      && a.extent.height == b.extent.height && a.aspect == b.aspect
                      && a.usage == slot.effective_image_usage && a.mip_levels == b.mip_levels
                      && a.array_layers == b.array_layers && a.samples == b.samples
                      && a.image_type == b.image_type && a.depth == b.depth
                      && a.flags == slot.effective_image_flags && a.view_formats == b.view_formats;
          } else {
            matches = entry.buffer_desc.size == slot.buffer_desc.size
                      && entry.buffer_desc.usage == slot.effective_buffer_usage;
          }
          if (matches && entry.last_used_frame < best_last_used) {
            best_entry = i;
            best_last_used = entry.last_used_frame;
          }
        }

        if (best_entry == pool_.size()) {
          if (allocator == nullptr) {
            error_ = "Record: transient resources require a non-null vkw::Allocator";
            return false;
          }
          PoolEntry entry;
          entry.kind = slot.kind;
          if (is_image) {
            const RenderImageDesc &desc = slot.image_desc;
            entry.image_desc = desc;
            entry.image_desc.usage = slot.effective_image_usage;
            entry.image_desc.flags = slot.effective_image_flags;
            const std::uint32_t depth = desc.image_type == VK_IMAGE_TYPE_3D ? desc.depth : 1;
            VkImageCreateInfo image_info{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .flags = slot.effective_image_flags,
                .imageType = desc.image_type,
                .format = desc.format,
                .extent = {.width = desc.extent.width,
                           .height = desc.extent.height,
                           .depth = depth},
                .mipLevels = desc.mip_levels,
                .arrayLayers = desc.array_layers,
                .samples = desc.samples,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = slot.effective_image_usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            std::vector<VkFormat> create_view_formats;
            VkImageFormatListCreateInfo format_list{
                .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            };
            if (!desc.view_formats.empty()) {
              // Every image view format, including the default view of the base
              // format, must be included in the mutable format list.
              create_view_formats.push_back(desc.format);
              for (const VkFormat format : desc.view_formats) {
                if (format != desc.format) {
                  create_view_formats.push_back(format);
                }
              }
              format_list.viewFormatCount = static_cast<std::uint32_t>(create_view_formats.size());
              format_list.pViewFormats = create_view_formats.data();
              image_info.pNext = &format_list;
            }
            entry.image = allocator->CreateImage(image_info);
            if (!entry.image) {
              error_ = std::format("Record: failed to create transient image '{}'", SlotName(slot));
              return false;
            }
            slot.image = entry.image.Handle();
            slot.view = VK_NULL_HANDLE;
            if (ImageSupportsView(slot.effective_image_usage)) {
              VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
              if (desc.image_type == VK_IMAGE_TYPE_3D) {
                view_type = VK_IMAGE_VIEW_TYPE_3D;
              } else if (desc.image_type == VK_IMAGE_TYPE_1D) {
                view_type =
                    desc.array_layers > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
              } else {
                view_type =
                    desc.array_layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
              }
              const VkImageViewCreateInfo view_info{
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                  .image = entry.image.Handle(),
                  .viewType = view_type,
                  .format = desc.format,
                  .subresourceRange = {.aspectMask = desc.aspect,
                                       .baseMipLevel = 0,
                                       .levelCount = desc.mip_levels,
                                       .baseArrayLayer = 0,
                                       .layerCount = desc.array_layers},
              };
              entry.view = allocator->CreateImageView(view_info);
              if (!entry.view) {
                error_ = std::format("Record: failed to create transient image view '{}'",
                                     SlotName(slot));
                return false;
              }
              slot.view = entry.view.Handle();
            }
          } else {
            entry.buffer_desc = slot.buffer_desc;
            entry.buffer_desc.usage = slot.effective_buffer_usage;
            entry.buffer = allocator->CreateBuffer(vkw::BufferDesc{
                .size = slot.buffer_desc.size,
                .usage = static_cast<VkBufferUsageFlags2>(slot.effective_buffer_usage),
            });
            if (!entry.buffer) {
              error_ =
                  std::format("Record: failed to create transient buffer '{}'", SlotName(slot));
              return false;
            }
            slot.buffer = entry.buffer.Handle();
            slot.address = entry.buffer.Address();
          }
          pool_.push_back(std::move(entry));
          best_entry = pool_.size() - 1;
        } else {
          PoolEntry &entry = pool_[best_entry];
          if (is_image) {
            slot.image = entry.image.Handle();
            slot.view = entry.view.Handle();
          } else {
            slot.buffer = entry.buffer.Handle();
            slot.address = entry.buffer.Address();
          }
        }
        pool_[best_entry].used_this_frame = true;
        pool_[best_entry].last_used_frame = current_frame_;
      }
    } else {
      struct TransientCreate {
        std::uint32_t slot_index = 0;
        ResourceKind kind = ResourceKind::Image;
        std::uint32_t first_pass = 0;
        std::uint32_t last_pass = 0;
        VkMemoryRequirements requirements{};
        VkImageCreateInfo image_info{};
        std::vector<VkFormat> view_formats;
        VkImageFormatListCreateInfo format_list{};
        vkw::BufferDesc buffer_desc;
      };

      std::vector<std::unique_ptr<TransientCreate>> creates;
      creates.reserve(used_transient_slots_.size());
      for (const TransientSlotRef &transient : used_transient_slots_) {
        ResourceSlot &slot = SlotAt(transient.kind, transient.slot_index);
        if (slot.origin != ResourceOrigin::Transient) {
          continue;
        }
        auto create = std::make_unique<TransientCreate>();
        create->slot_index = transient.slot_index;
        create->kind = slot.kind;
        create->first_pass = slot.lifetime_first;
        create->last_pass = slot.lifetime_last;
        if (slot.kind == ResourceKind::Image) {
          const RenderImageDesc &desc = slot.image_desc;
          const std::uint32_t depth = desc.image_type == VK_IMAGE_TYPE_3D ? desc.depth : 1;
          create->image_info = VkImageCreateInfo{
              .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
              .flags = slot.effective_image_flags | VK_IMAGE_CREATE_ALIAS_BIT,
              .imageType = desc.image_type,
              .format = desc.format,
              .extent = {.width = desc.extent.width, .height = desc.extent.height, .depth = depth},
              .mipLevels = desc.mip_levels,
              .arrayLayers = desc.array_layers,
              .samples = desc.samples,
              .tiling = VK_IMAGE_TILING_OPTIMAL,
              .usage = slot.effective_image_usage,
              .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
              .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
          };
          if (!desc.view_formats.empty()) {
            create->view_formats.push_back(desc.format);
            for (const VkFormat format : desc.view_formats) {
              if (format != desc.format) {
                create->view_formats.push_back(format);
              }
            }
            create->format_list = VkImageFormatListCreateInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
                .viewFormatCount = static_cast<std::uint32_t>(create->view_formats.size()),
                .pViewFormats = create->view_formats.data(),
            };
            create->image_info.pNext = &create->format_list;
          }
          create->requirements = allocator->QueryImageMemoryRequirements(create->image_info);
        } else {
          create->buffer_desc = vkw::BufferDesc{
              .size = slot.buffer_desc.size,
              .usage = static_cast<VkBufferUsageFlags2>(slot.effective_buffer_usage),
          };
          create->requirements = allocator->QueryBufferMemoryRequirements(create->buffer_desc);
        }
        if (create->requirements.size == 0 || create->requirements.memoryTypeBits == 0) {
          error_ =
              std::format("Record: failed to query memory requirements for '{}'", SlotName(slot));
          return false;
        }
        creates.push_back(std::move(create));
      }
      std::sort(creates.begin(), creates.end(), [](const auto &lhs, const auto &rhs) {
        if (lhs->first_pass != rhs->first_pass) {
          return lhs->first_pass < rhs->first_pass;
        }
        return lhs->slot_index < rhs->slot_index;
      });

      struct Placement {
        TransientCreate *create = nullptr;
        VkDeviceSize offset = 0;
      };

      struct AliasHeap {
        VkDeviceSize size = 0;
        VkDeviceSize alignment = 1;
        std::uint32_t memory_type_bits = ~0u;
        std::vector<Placement> placements;
      };

      auto align_up = [](VkDeviceSize value, VkDeviceSize alignment) -> VkDeviceSize {
        return (value + alignment - 1) / alignment * alignment;
      };
      std::vector<AliasHeap> heaps;
      for (const auto &create_ptr : creates) {
        TransientCreate &c = *create_ptr;
        const VkDeviceSize size = c.requirements.size;
        const VkDeviceSize alignment = std::max<VkDeviceSize>(1, c.requirements.alignment);
        bool placed = false;
        for (AliasHeap &heap : heaps) {
          if ((heap.memory_type_bits & c.requirements.memoryTypeBits) == 0) {
            continue;
          }
          std::vector<VkDeviceSize> candidates = {0};
          for (const Placement &placement : heap.placements) {
            const bool lifetime_overlap = !(placement.create->last_pass < c.first_pass
                                            || c.last_pass < placement.create->first_pass);
            if (lifetime_overlap) {
              candidates.push_back(
                  align_up(placement.offset + placement.create->requirements.size, alignment));
            }
          }
          std::sort(candidates.begin(), candidates.end());
          candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
          bool found = false;
          VkDeviceSize chosen = 0;
          for (const VkDeviceSize candidate : candidates) {
            const VkDeviceSize candidate_end = candidate + size;
            bool conflict = false;
            for (const Placement &placement : heap.placements) {
              const bool lifetime_overlap = !(placement.create->last_pass < c.first_pass
                                              || c.last_pass < placement.create->first_pass);
              if (!lifetime_overlap) {
                continue;
              }
              const VkDeviceSize other_end = placement.offset + placement.create->requirements.size;
              if (!(candidate >= other_end || placement.offset >= candidate_end)) {
                conflict = true;
                break;
              }
            }
            if (!conflict) {
              chosen = candidate;
              found = true;
              break;
            }
          }
          if (!found) {
            continue;
          }
          heap.placements.push_back(Placement{&c, chosen});
          heap.size = std::max(heap.size, chosen + size);
          heap.alignment = std::max(heap.alignment, alignment);
          heap.memory_type_bits &= c.requirements.memoryTypeBits;
          placed = true;
          break;
        }
        if (!placed) {
          AliasHeap heap;
          heap.size = size;
          heap.alignment = alignment;
          heap.memory_type_bits = c.requirements.memoryTypeBits;
          heap.placements.push_back(Placement{&c, 0});
          heaps.push_back(std::move(heap));
        }
      }

      alias_memory_barriers.resize(compiled_passes_.size());
      for (const AliasHeap &heap : heaps) {
        for (std::size_t i = 0; i < heap.placements.size(); ++i) {
          const Placement &p = heap.placements[i];
          ResourceSlot &slot = SlotAt(p.create->kind, p.create->slot_index);
          slot.memory_offset = p.offset;
          slot.memory_size = p.create->requirements.size;
          slot.memory_aliased = false;
          for (std::size_t j = 0; j < heap.placements.size(); ++j) {
            if (i == j) {
              continue;
            }
            const Placement &q = heap.placements[j];
            const bool memory_overlap = p.offset < q.offset + q.create->requirements.size
                                        && q.offset < p.offset + p.create->requirements.size;
            if (!memory_overlap) {
              continue;
            }
            slot.memory_aliased = true;
            if (p.create->last_pass < q.create->first_pass
                && q.create->first_pass < alias_memory_barriers.size()) {
              const ResourceSlot &previous = SlotAt(p.create->kind, p.create->slot_index);
              const ResourceSlot &next = SlotAt(q.create->kind, q.create->slot_index);
              alias_memory_barriers[q.create->first_pass].push_back(VkMemoryBarrier2{
                  .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                  .srcStageMask = previous.last_use_stage,
                  .srcAccessMask = previous.last_use_access,
                  .dstStageMask = next.first_use_stage,
                  .dstAccessMask = next.first_use_access,
              });
            }
          }
        }
      }

      auto frame_resources = std::make_unique<FrameAliasResources>();
      frame_resources->frame = current_frame_;
      for (const AliasHeap &heap : heaps) {
        const VkMemoryRequirements heap_requirements{
            .size = heap.size,
            .alignment = heap.alignment,
            .memoryTypeBits = heap.memory_type_bits,
        };
        vkw::MemoryBlock block = allocator->AllocateMemoryBlock(heap_requirements);
        if (!block) {
          error_ = "Record: failed to allocate aliased transient memory block";
          return false;
        }
        frame_resources->blocks.push_back(std::move(block));
        vkw::MemoryBlock &bound_block = frame_resources->blocks.back();
        for (const Placement &placement : heap.placements) {
          TransientCreate &c = *placement.create;
          ResourceSlot &slot = SlotAt(c.kind, c.slot_index);
          if (c.kind == ResourceKind::Image) {
            vkw::Image image =
                allocator->CreateImageOnMemory(bound_block, placement.offset, c.image_info);
            if (!image) {
              error_ = std::format("Record: failed to create aliased transient image '{}'",
                                   SlotName(slot));
              return false;
            }
            const VkImage image_handle = image.Handle();
            frame_resources->images.push_back(std::move(image));
            slot.image = image_handle;
            slot.view = VK_NULL_HANDLE;
            if (ImageSupportsView(slot.effective_image_usage)) {
              const RenderImageDesc &desc = slot.image_desc;
              VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
              if (desc.image_type == VK_IMAGE_TYPE_3D) {
                view_type = VK_IMAGE_VIEW_TYPE_3D;
              } else if (desc.image_type == VK_IMAGE_TYPE_1D) {
                view_type =
                    desc.array_layers > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
              } else {
                view_type =
                    desc.array_layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
              }
              const VkImageViewCreateInfo view_info{
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                  .image = image_handle,
                  .viewType = view_type,
                  .format = desc.format,
                  .subresourceRange = {.aspectMask = desc.aspect,
                                       .baseMipLevel = 0,
                                       .levelCount = desc.mip_levels,
                                       .baseArrayLayer = 0,
                                       .layerCount = desc.array_layers},
              };
              vkw::ImageView view = allocator->CreateImageView(view_info);
              if (!view) {
                error_ = std::format("Record: failed to create aliased transient image view '{}'",
                                     SlotName(slot));
                return false;
              }
              slot.view = view.Handle();
              frame_resources->image_views.push_back(std::move(view));
            }
          } else {
            vkw::Buffer buffer =
                allocator->CreateBufferOnMemory(bound_block, placement.offset, c.buffer_desc);
            if (!buffer) {
              error_ = std::format("Record: failed to create aliased transient buffer '{}'",
                                   SlotName(slot));
              return false;
            }
            slot.buffer = buffer.Handle();
            slot.address = buffer.Address();
            frame_resources->buffers.push_back(std::move(buffer));
          }
        }
      }
      pending_alias_frames_.push_back(std::move(frame_resources));
    }

    auto make_rendering_attachment = [&](const CompiledAttachment &attachment, const char *role,
                                         VkRenderingAttachmentInfo &out) -> bool {
      const ResourceSlot &slot = SlotAt(ResourceKind::Image, attachment.slot_index);
      if (slot.image == VK_NULL_HANDLE || slot.view == VK_NULL_HANDLE) {
        error_ = std::format("Record: missing image/view for {} '{}'", role, SlotName(slot));
        return false;
      }
      out = VkRenderingAttachmentInfo{
          .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
          .imageView = slot.view,
          .imageLayout = attachment.layout,
          .resolveMode = VK_RESOLVE_MODE_NONE,
          .resolveImageView = VK_NULL_HANDLE,
          .resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
          .loadOp = attachment.load_op,
          .storeOp = attachment.store_op,
          .clearValue = attachment.clear_value,
      };
      if (attachment.has_resolve) {
        const ResourceSlot &resolve_slot =
            SlotAt(ResourceKind::Image, attachment.resolve_slot_index);
        if (resolve_slot.image == VK_NULL_HANDLE || resolve_slot.view == VK_NULL_HANDLE) {
          error_ = std::format("Record: missing image/view for resolve target '{}'",
                               SlotName(resolve_slot));
          return false;
        }
        out.resolveMode = attachment.resolve_mode;
        out.resolveImageView = resolve_slot.view;
        out.resolveImageLayout = attachment.resolve_layout;
      }
      return true;
    };

    auto find_or_create_image_view = [&](const ResolvedUse &use, VkImageView &out) -> bool {
      const ResourceSlot &slot = SlotAt(ResourceKind::Image, use.slot_index);
      if (slot.image == VK_NULL_HANDLE) {
        error_ = std::format("Record: missing image for view of '{}'", SlotName(slot));
        return false;
      }
      const VkFormat format = use.image_view.format != VK_FORMAT_UNDEFINED ? use.image_view.format
                                                                           : slot.image_desc.format;
      const VkImageViewType view_type = use.image_view.view_type;
      const VkComponentMapping &components = use.image_view.components;
      for (const CachedImageView &cached : frame_image_views_) {
        if (cached.slot_index == use.slot_index && cached.format == format
            && cached.view_type == view_type && cached.components.r == components.r
            && cached.components.g == components.g && cached.components.b == components.b
            && cached.components.a == components.a && cached.aspect == use.range.aspect
            && cached.base_mip == use.range.base_mip && cached.mip_count == use.range.mip_count
            && cached.base_layer == use.range.base_layer
            && cached.layer_count == use.range.layer_count) {
          out = cached.handle;
          return true;
        }
      }
      if (allocator == nullptr) {
        error_ = "Record: custom image views require a non-null vkw::Allocator";
        return false;
      }
      const VkImageViewCreateInfo info{
          .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
          .image = slot.image,
          .viewType = view_type,
          .format = format,
          .components = components,
          .subresourceRange = {.aspectMask = use.range.aspect,
                               .baseMipLevel = use.range.base_mip,
                               .levelCount = use.range.mip_count,
                               .baseArrayLayer = use.range.base_layer,
                               .layerCount = use.range.layer_count},
      };
      vkw::ImageView view = allocator->CreateImageView(info);
      if (!view) {
        error_ = std::format("Record: failed to create image view for '{}'", SlotName(slot));
        return false;
      }
      out = view.Handle();
      frame_image_views_.push_back(CachedImageView{
          .slot_index = use.slot_index,
          .format = format,
          .view_type = view_type,
          .components = components,
          .aspect = use.range.aspect,
          .base_mip = use.range.base_mip,
          .mip_count = use.range.mip_count,
          .base_layer = use.range.base_layer,
          .layer_count = use.range.layer_count,
          .handle = out,
      });
      PendingImageView pending;
      pending.frame = current_frame_;
      pending.view = std::move(view);
      pending_image_views_.push_back(std::move(pending));
      return true;
    };

    auto find_or_create_buffer_view = [&](const ResolvedUse &use, VkBufferView &out) -> bool {
      const ResourceSlot &slot = SlotAt(ResourceKind::Buffer, use.slot_index);
      if (slot.buffer == VK_NULL_HANDLE) {
        error_ = std::format("Record: missing buffer for view of '{}'", SlotName(slot));
        return false;
      }
      for (const CachedBufferView &cached : frame_buffer_views_) {
        if (cached.slot_index == use.slot_index && cached.format == use.buffer_view.format
            && cached.offset == use.buffer_view.offset && cached.range == use.buffer_view.range) {
          out = cached.handle;
          return true;
        }
      }
      if (allocator == nullptr) {
        error_ = "Record: custom buffer views require a non-null vkw::Allocator";
        return false;
      }
      const VkBufferViewCreateInfo info{
          .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
          .buffer = slot.buffer,
          .format = use.buffer_view.format,
          .offset = use.buffer_view.offset,
          .range = use.buffer_view.range,
      };
      vkw::BufferView view = allocator->CreateBufferView(info);
      if (!view) {
        error_ = std::format("Record: failed to create buffer view for '{}'", SlotName(slot));
        return false;
      }
      out = view.Handle();
      frame_buffer_views_.push_back(CachedBufferView{
          .slot_index = use.slot_index,
          .format = use.buffer_view.format,
          .offset = use.buffer_view.offset,
          .range = use.buffer_view.range,
          .handle = out,
      });
      PendingBufferView pending;
      pending.frame = current_frame_;
      pending.view = std::move(view);
      pending_buffer_views_.push_back(std::move(pending));
      return true;
    };

    for (std::size_t pass_index = 0; pass_index < compiled_passes_.size(); ++pass_index) {
      const CompiledPass &pass = compiled_passes_[pass_index];
      const VkCommandBuffer pass_cmd = pass_cmds[pass_index];
      const PassRecord &record = passes_[pass.pass_decl_index];
      const CompiledRenderPass &render_pass = pass.render_pass;
      if (options.debug_labels) {
        vkw::CmdBeginLabel(device, pass_cmd, record.name.c_str());
      }
      auto finish_pass_with_error = [&]() {
        if (options.debug_labels) {
          vkw::CmdEndLabel(device, pass_cmd);
        }
        return false;
      };
      if (pass_index < alias_memory_barriers.size() && !alias_memory_barriers[pass_index].empty()) {
        vkw::CmdPipelineBarrier2(device, pass_cmd, alias_memory_barriers[pass_index]);
      }
      if (!EmitBarriers(pass_cmd, device, pass.barriers_before)) {
        error_ = std::format("Record: missing Vulkan handle while emitting barriers for pass '{}'",
                             record.name);
        return finish_pass_with_error();
      }

      active_image_views_.clear();
      active_buffer_views_.clear();
      for (const ResolvedUse &use : pass.uses) {
        if (use.kind == ResourceKind::Image) {
          if (!HasCustomImageView(use.image_view)) {
            continue;
          }
          VkImageView view = VK_NULL_HANDLE;
          if (!find_or_create_image_view(use, view)) {
            return finish_pass_with_error();
          }
          active_image_views_[use.slot_index] = view;
        } else {
          if (!HasCustomBufferView(use.buffer_view)) {
            continue;
          }
          VkBufferView view = VK_NULL_HANDLE;
          if (!find_or_create_buffer_view(use, view)) {
            return finish_pass_with_error();
          }
          active_buffer_views_[use.slot_index] = view;
        }
      }

      bool rendering_started = false;
      if (render_pass.auto_rendering) {
        std::vector<VkRenderingAttachmentInfo> &color_attachments = rendering_color_attachments_;
        color_attachments.clear();
        color_attachments.reserve(render_pass.colors.size());
        for (const CompiledAttachment &attachment : render_pass.colors) {
          VkRenderingAttachmentInfo info{};
          if (!make_rendering_attachment(attachment, "color target", info)) {
            return finish_pass_with_error();
          }
          color_attachments.push_back(info);
        }
        VkRenderingAttachmentInfo depth_attachment{};
        if (render_pass.has_depth
            && !make_rendering_attachment(render_pass.depth, "depth/stencil target",
                                          depth_attachment)) {
          return finish_pass_with_error();
        }
        vkw::CmdBeginRendering(device, pass_cmd, render_pass.render_area, render_pass.layer_count,
                               color_attachments,
                               render_pass.has_depth ? &depth_attachment : nullptr);
        rendering_started = true;
        if (render_pass.auto_viewport_scissor) {
          const VkViewport viewport{
              .x = static_cast<float>(render_pass.render_area.offset.x),
              .y = static_cast<float>(render_pass.render_area.offset.y),
              .width = static_cast<float>(render_pass.render_area.extent.width),
              .height = static_cast<float>(render_pass.render_area.extent.height),
              .minDepth = 0.0F,
              .maxDepth = 1.0F,
          };
          const VkRect2D scissor = render_pass.render_area;
          vkw::CmdSetViewport(device, pass_cmd, 0, std::span(&viewport, 1));
          vkw::CmdSetScissor(device, pass_cmd, 0, std::span(&scissor, 1));
        }
      }

      if (record.record) {
        PassContext context(*this, pass_cmd, device);
        record.record(context);
      }

      if (rendering_started) {
        vkw::CmdEndRendering(device, pass_cmd);
      }
      if (options.debug_labels) {
        vkw::CmdEndLabel(device, pass_cmd);
      }
    }

    if (!release_barriers_.empty()) {
      if (options.debug_labels) {
        vkw::CmdBeginLabel(device, release_cmd, "RenderGraph::Release");
      }
      if (!EmitBarriers(release_cmd, device, release_barriers_)) {
        error_ = "Record: missing Vulkan handle while emitting release barriers";
        if (options.debug_labels) {
          vkw::CmdEndLabel(device, release_cmd);
        }
        return false;
      }
      if (options.debug_labels) {
        vkw::CmdEndLabel(device, release_cmd);
      }
    }

    recorded_ = true;
    plan_built_ = false;
    return true;
  }

  auto Dump() const -> std::string {
    const GraphPlan &plan = EnsurePlanBuilt();
    std::string out;
    out += std::format("RenderGraph plan: {} pass(es), {} barrier(s)\n", plan.passes.size(),
                       plan.total_barriers);
    out += "Passes:\n";
    for (std::size_t i = 0; i < plan.passes.size(); ++i) {
      const PassPlan &pass = plan.passes[i];
      out += std::format("  [{}] {}{}{}\n", i, pass.name, pass.side_effect ? " (side-effect)" : "",
                         pass.auto_rendering ? " (auto-render)" : "");
      for (const BarrierPlan &barrier : pass.barriers_before) {
        if (barrier.kind == ResourceKind::Image) {
          out += std::format(
              "      barrier image {}: {} -> {} mip[{}..{}) layer[{}..{}) "
              "src(stage={:#x}, access={:#x}) dst(stage={:#x}, access={:#x})\n",
              barrier.resource, LayoutName(barrier.old_layout), LayoutName(barrier.new_layout),
              barrier.range.base_mip, barrier.range.base_mip + barrier.range.mip_count,
              barrier.range.base_layer, barrier.range.base_layer + barrier.range.layer_count,
              static_cast<std::uint64_t>(barrier.src_stage),
              static_cast<std::uint64_t>(barrier.src_access),
              static_cast<std::uint64_t>(barrier.dst_stage),
              static_cast<std::uint64_t>(barrier.dst_access));
        } else {
          out += std::format(
              "      barrier buffer {}: src(stage={:#x}, access={:#x}) "
              "dst(stage={:#x}, access={:#x})\n",
              barrier.resource, static_cast<std::uint64_t>(barrier.src_stage),
              static_cast<std::uint64_t>(barrier.src_access),
              static_cast<std::uint64_t>(barrier.dst_stage),
              static_cast<std::uint64_t>(barrier.dst_access));
        }
      }
    }
    if (!plan.eliminated_passes.empty()) {
      out += "  culled:";
      for (const std::string &name : plan.eliminated_passes) {
        out += " " + name;
      }
      out += "\n";
    }
    out += "Resources:\n";
    for (const ResourcePlan &resource : plan.resources) {
      if (resource.used) {
        out += std::format("  {} {} {} lifetime [{}..{}]\n", KindName(resource.kind), resource.name,
                           OriginName(resource.origin), resource.first_pass, resource.last_pass);
      } else {
        out += std::format("  {} {} {} unused\n", KindName(resource.kind), resource.name,
                           OriginName(resource.origin));
      }
    }
    if (!plan.release_barriers.empty()) {
      out += "Release:\n";
      for (const BarrierPlan &barrier : plan.release_barriers) {
        out += std::format(
            "  image {}: {} -> {} mip[{}..{}) layer[{}..{}) src(stage={:#x}, access={:#x})\n",
            barrier.resource, LayoutName(barrier.old_layout), LayoutName(barrier.new_layout),
            barrier.range.base_mip, barrier.range.base_mip + barrier.range.mip_count,
            barrier.range.base_layer, barrier.range.base_layer + barrier.range.layer_count,
            static_cast<std::uint64_t>(barrier.src_stage),
            static_cast<std::uint64_t>(barrier.src_access));
      }
    }
    return out;
  }

  auto DumpDot() const -> std::string {
    const GraphPlan &plan = EnsurePlanBuilt();
    auto escape = [](std::string_view value) -> std::string {
      std::string result;
      result.reserve(value.size());
      for (const char c : value) {
        if (c == '"' || c == '\\') {
          result.push_back('\\');
          result.push_back(c);
        } else if (c == '\n' || c == '\r') {
          result.push_back(' ');
        } else {
          result.push_back(c);
        }
      }
      return result;
    };
    std::string out;
    out += "digraph RenderGraph {\n";
    out += "  rankdir=LR;\n";
    out += "  node [fontname=\"Helvetica\"];\n";

    std::unordered_map<std::string, std::string> resource_ids;
    for (std::size_t i = 0; i < plan.resources.size(); ++i) {
      const ResourcePlan &resource = plan.resources[i];
      if (!resource.used) {
        continue;
      }
      const std::string id = std::format("res{}", i);
      resource_ids.emplace(resource.name, id);
      out += std::format("  {} [shape=ellipse,label=\"{}\"];\n", id,
                         escape(std::format("{} ({})", resource.name, KindName(resource.kind))));
    }

    std::unordered_map<std::string, std::string> pass_ids;
    for (std::size_t i = 0; i < plan.passes.size(); ++i) {
      const PassPlan &pass = plan.passes[i];
      const std::string id = std::format("p{}", i);
      pass_ids.emplace(pass.name, id);
      std::string label = pass.name;
      if (pass.auto_rendering) {
        label += " [auto-render]";
      }
      if (pass.side_effect) {
        label += " [side-effect]";
      }
      out += std::format("  {} [shape=box,label=\"{}\"];\n", id, escape(label));
    }
    for (std::size_t i = 0; i < plan.eliminated_passes.size(); ++i) {
      out += std::format("  culled{} [shape=box,style=dashed,label=\"{}\"];\n", i,
                         escape(plan.eliminated_passes[i]));
    }

    for (const PassPlan &pass : plan.passes) {
      const auto pass_it = pass_ids.find(pass.name);
      if (pass_it == pass_ids.end()) {
        continue;
      }
      for (const AccessPlan &access : pass.accesses) {
        const auto res_it = resource_ids.find(access.resource);
        if (res_it == resource_ids.end()) {
          continue;
        }
        if (access.read && access.write) {
          out += std::format("  {} -> {} [label=\"RW\"];\n", pass_it->second, res_it->second);
        } else if (access.write) {
          out += std::format("  {} -> {} [label=\"W\"];\n", pass_it->second, res_it->second);
        } else if (access.read) {
          out += std::format("  {} -> {} [label=\"R\"];\n", res_it->second, pass_it->second);
        }
      }
    }

    for (const PassDependencyPlan &dependency : plan.dependencies) {
      const auto from_it = pass_ids.find(dependency.from);
      const auto to_it = pass_ids.find(dependency.to);
      if (from_it == pass_ids.end() || to_it == pass_ids.end()) {
        continue;
      }
      std::string label;
      if (dependency.data && dependency.order) {
        label = "data+order";
      } else if (dependency.data) {
        label = "data";
      } else {
        label = "order";
      }
      out += std::format("  {} -> {} [style=dashed,color=\"gray40\",label=\"{}\"];\n",
                         from_it->second, to_it->second, label);
    }

    if (!plan.release_barriers.empty()) {
      out += "  release [shape=box,style=dashed,label=\"Release\"];\n";
      for (const BarrierPlan &barrier : plan.release_barriers) {
        const auto res_it = resource_ids.find(barrier.resource);
        if (res_it != resource_ids.end()) {
          out += std::format("  {} -> release [label=\"layout\"];\n", res_it->second);
        }
      }
    }
    out += "}\n";
    return out;
  }
};

}  // namespace detail

PassContext::PassContext(detail::RenderGraphImpl &impl, VkCommandBuffer cmd,
                         const vkw::Device &device)
    : impl_(&impl), cmd_(cmd), device_(&device) {}

auto PassContext::Cmd() const -> VkCommandBuffer { return cmd_; }

auto PassContext::Device() const -> const vkw::Device & { return *device_; }

auto PassContext::Image(ImageHandle image) const -> VkImage {
  const detail::ResourceSlot *slot = impl_ != nullptr ? impl_->FindImageSlot(image) : nullptr;
  return slot != nullptr ? slot->image : VK_NULL_HANDLE;
}

auto PassContext::ImageView(ImageHandle image) const -> VkImageView {
  const detail::ResourceSlot *slot = impl_ != nullptr ? impl_->FindImageSlot(image) : nullptr;
  if (slot == nullptr) {
    return VK_NULL_HANDLE;
  }
  if (impl_ != nullptr) {
    const auto it = impl_->active_image_views_.find(image.index);
    if (it != impl_->active_image_views_.end()) {
      return it->second;
    }
  }
  return slot->view;
}

auto PassContext::ImageDesc(ImageHandle image) const -> const vkw::RenderImageDesc & {
  const detail::ResourceSlot *slot = impl_ != nullptr ? impl_->FindImageSlot(image) : nullptr;
  return slot != nullptr ? slot->image_desc : detail::EmptyImageDesc();
}

auto PassContext::Extent(ImageHandle image) const -> VkExtent2D {
  const detail::ResourceSlot *slot = impl_ != nullptr ? impl_->FindImageSlot(image) : nullptr;
  return slot != nullptr ? slot->image_desc.extent : VkExtent2D{};
}

auto PassContext::Buffer(BufferHandle buffer) const -> VkBuffer {
  const detail::ResourceSlot *slot = impl_ != nullptr ? impl_->FindBufferSlot(buffer) : nullptr;
  return slot != nullptr ? slot->buffer : VK_NULL_HANDLE;
}

auto PassContext::BufferView(BufferHandle buffer) const -> VkBufferView {
  if (impl_ == nullptr) {
    return VK_NULL_HANDLE;
  }
  const auto it = impl_->active_buffer_views_.find(buffer.index);
  return it != impl_->active_buffer_views_.end() ? it->second : VK_NULL_HANDLE;
}

auto PassContext::BufferAddress(BufferHandle buffer) const -> VkDeviceAddress {
  const detail::ResourceSlot *slot = impl_ != nullptr ? impl_->FindBufferSlot(buffer) : nullptr;
  return slot != nullptr ? slot->address : 0;
}

auto PassContext::BufferDesc(BufferHandle buffer) const -> const vkw::RenderBufferDesc & {
  const detail::ResourceSlot *slot = impl_ != nullptr ? impl_->FindBufferSlot(buffer) : nullptr;
  return slot != nullptr ? slot->buffer_desc : detail::EmptyBufferDesc();
}

PassBuilder::PassBuilder(detail::RenderGraphImpl &impl, std::uint32_t pass_index)
    : impl_(&impl), pass_index_(pass_index) {}

auto PassBuilder::Read(ImageHandle image, ImageAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::Read, ResourceKind::Image, image.index,
                image.generation, access.stage, access.access, access.layout, access.range,
                access.view, {});
  return *this;
}

auto PassBuilder::Write(ImageHandle image, ImageAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::Write, ResourceKind::Image, image.index,
                image.generation, access.stage, access.access, access.layout, access.range,
                access.view, {});
  return *this;
}

auto PassBuilder::ReadWrite(ImageHandle image, ImageAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::ReadWrite, ResourceKind::Image, image.index,
                image.generation, access.stage, access.access, access.layout, access.range,
                access.view, {});
  return *this;
}

auto PassBuilder::Read(BufferHandle buffer, BufferAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::Read, ResourceKind::Buffer, buffer.index,
                buffer.generation, access.stage, access.access, VK_IMAGE_LAYOUT_UNDEFINED,
                SubresourceRange{}, {}, access.view);
  return *this;
}

auto PassBuilder::Write(BufferHandle buffer, BufferAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::Write, ResourceKind::Buffer, buffer.index,
                buffer.generation, access.stage, access.access, VK_IMAGE_LAYOUT_UNDEFINED,
                SubresourceRange{}, {}, access.view);
  return *this;
}

auto PassBuilder::ReadWrite(BufferHandle buffer, BufferAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::ReadWrite, ResourceKind::Buffer, buffer.index,
                buffer.generation, access.stage, access.access, VK_IMAGE_LAYOUT_UNDEFINED,
                SubresourceRange{}, {}, access.view);
  return *this;
}

auto PassBuilder::SetRecordImpl(detail::SmallFunction<void(PassContext &)> callback)
    -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    impl_->passes_[pass_index_].record = std::move(callback);
  }
  return *this;
}

auto PassBuilder::After(std::string_view pass_name) -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    impl_->passes_[pass_index_].after.emplace_back(pass_name);
  }
  return *this;
}

auto PassBuilder::SideEffect() -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    impl_->passes_[pass_index_].side_effect = true;
  }
  return *this;
}

auto PassBuilder::Queue(std::uint32_t queue_index) -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    impl_->passes_[pass_index_].queue_index = queue_index;
  }
  return *this;
}

auto PassBuilder::ColorTarget(ImageHandle image, ColorTargetDesc desc) -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    impl_->passes_[pass_index_].render.colors.push_back(
        detail::ColorTargetDecl{image, std::move(desc)});
  }
  return *this;
}

auto PassBuilder::DepthStencilTarget(ImageHandle image, DepthStencilTargetDesc desc)
    -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    auto &render = impl_->passes_[pass_index_].render;
    render.has_depth = true;
    render.depth = detail::DepthTargetDecl{image, std::move(desc)};
  }
  return *this;
}

auto PassBuilder::RenderArea(VkRect2D area) -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    auto &render = impl_->passes_[pass_index_].render;
    render.has_render_area = true;
    render.render_area = area;
  }
  return *this;
}

auto PassBuilder::CustomRendering() -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    impl_->passes_[pass_index_].render.custom_rendering = true;
  }
  return *this;
}

auto PassBuilder::CustomViewportScissor() -> PassBuilder & {
  if (impl_ != nullptr && pass_index_ < impl_->passes_.size()) {
    impl_->passes_[pass_index_].render.auto_viewport_scissor = false;
  }
  return *this;
}

RenderGraph::RenderGraph() : impl_(std::make_unique<detail::RenderGraphImpl>()) {}

RenderGraph::~RenderGraph() = default;

void RenderGraph::BeginFrame() {
  const std::uint64_t next = impl_->current_frame_ + 1;
  impl_->BeginFrameInternal(next, next - 1);
}

void RenderGraph::BeginFrame(std::uint64_t completed_frame_index) {
  const std::uint64_t next = impl_->current_frame_ + 1;
  impl_->BeginFrameInternal(next, std::min(completed_frame_index, next - 1));
}

auto RenderGraph::FrameIndex() const -> std::uint64_t { return impl_->current_frame_; }

auto RenderGraph::ImportImage(RenderImageDesc desc, VkImage image, VkImageView view,
                              VkImageLayout initial_layout) -> ImageHandle {
  if (!impl_->CanEdit()) {
    return {};
  }
  detail::ResourceSlot slot;
  slot.kind = ResourceKind::Image;
  slot.origin = ResourceOrigin::Persistent;
  slot.image_desc = std::move(desc);
  slot.image = image;
  slot.view = view;
  slot.initial_layout = initial_layout;
  return impl_->AddImageSlot(std::move(slot));
}

auto RenderGraph::ImportBuffer(RenderBufferDesc desc, VkBuffer buffer, VkDeviceAddress address)
    -> BufferHandle {
  if (!impl_->CanEdit()) {
    return {};
  }
  detail::ResourceSlot slot;
  slot.kind = ResourceKind::Buffer;
  slot.origin = ResourceOrigin::Persistent;
  slot.buffer_desc = std::move(desc);
  slot.buffer = buffer;
  slot.address = address;
  return impl_->AddBufferSlot(std::move(slot));
}

void RenderGraph::UpdateImage(ImageHandle image, RenderImageDesc desc, VkImage handle,
                              VkImageView view, VkImageLayout initial_layout) {
  if (!impl_->CanEdit()) {
    return;
  }
  detail::ResourceSlot *slot = impl_->FindImageSlot(image);
  if (slot == nullptr) {
    impl_->error_ = "UpdateImage: unknown or stale image handle";
    return;
  }
  if (slot->origin != ResourceOrigin::Persistent) {
    impl_->error_ = "UpdateImage: only persistent resources can be updated";
    return;
  }
  slot->image_desc = std::move(desc);
  slot->image = handle;
  slot->view = view;
  slot->initial_layout = initial_layout;
  slot->effective_image_usage = slot->image_desc.usage;
  slot->effective_image_flags = slot->image_desc.flags;
  detail::InitSlotState(*slot);
}

void RenderGraph::UpdateBuffer(BufferHandle buffer, RenderBufferDesc desc, VkBuffer handle,
                               VkDeviceAddress address) {
  if (!impl_->CanEdit()) {
    return;
  }
  detail::ResourceSlot *slot = impl_->FindBufferSlot(buffer);
  if (slot == nullptr) {
    impl_->error_ = "UpdateBuffer: unknown or stale buffer handle";
    return;
  }
  if (slot->origin != ResourceOrigin::Persistent) {
    impl_->error_ = "UpdateBuffer: only persistent resources can be updated";
    return;
  }
  slot->buffer_desc = std::move(desc);
  slot->buffer = handle;
  slot->address = address;
  slot->effective_buffer_usage = slot->buffer_desc.usage;
  detail::InitSlotState(*slot);
}

auto RenderGraph::ImportFrameImage(RenderImageDesc desc, VkImage image, VkImageView view,
                                   VkImageLayout initial_layout) -> ImageHandle {
  if (!impl_->CanEdit()) {
    return {};
  }
  detail::ResourceSlot slot;
  slot.kind = ResourceKind::Image;
  slot.origin = ResourceOrigin::Frame;
  slot.image_desc = std::move(desc);
  slot.image = image;
  slot.view = view;
  slot.initial_layout = initial_layout;
  return impl_->AddImageSlot(std::move(slot));
}

auto RenderGraph::ImportFrameBuffer(RenderBufferDesc desc, VkBuffer buffer, VkDeviceAddress address)
    -> BufferHandle {
  if (!impl_->CanEdit()) {
    return {};
  }
  detail::ResourceSlot slot;
  slot.kind = ResourceKind::Buffer;
  slot.origin = ResourceOrigin::Frame;
  slot.buffer_desc = std::move(desc);
  slot.buffer = buffer;
  slot.address = address;
  return impl_->AddBufferSlot(std::move(slot));
}

auto RenderGraph::CreateImage(RenderImageDesc desc) -> ImageHandle {
  if (!impl_->CanEdit()) {
    return {};
  }
  detail::ResourceSlot slot;
  slot.kind = ResourceKind::Image;
  slot.origin = ResourceOrigin::Transient;
  slot.image_desc = std::move(desc);
  slot.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  return impl_->AddImageSlot(std::move(slot));
}

auto RenderGraph::CreateBuffer(RenderBufferDesc desc) -> BufferHandle {
  if (!impl_->CanEdit()) {
    return {};
  }
  detail::ResourceSlot slot;
  slot.kind = ResourceKind::Buffer;
  slot.origin = ResourceOrigin::Transient;
  slot.buffer_desc = std::move(desc);
  return impl_->AddBufferSlot(std::move(slot));
}

void RenderGraph::AddPassImpl(std::string_view name, void *context,
                              void (*setup)(void *context, PassBuilder &builder)) {
  if (!impl_->CanEdit()) {
    return;
  }
  const auto pass_index = impl_->pass_count_++;
  if (pass_index >= impl_->passes_.size()) {
    impl_->passes_.emplace_back();
  }
  detail::PassRecord &record = impl_->passes_[pass_index];
  record.name.assign(name);
  record.uses.clear();
  record.render.colors.clear();
  record.render.has_depth = false;
  record.render.depth = detail::DepthTargetDecl{};
  record.render.has_render_area = false;
  record.render.render_area = {};
  record.render.custom_rendering = false;
  record.render.auto_viewport_scissor = true;
  record.after.clear();
  record.record = detail::SmallFunction<void(PassContext &)>{};
  record.queue_index = 0;
  record.side_effect = false;
  PassBuilder builder(*impl_, pass_index);
  if (setup != nullptr) {
    setup(context, builder);
  }
}

void RenderGraph::AddPass(std::string_view name, std::function<void(PassBuilder &)> setup) {
  if (!setup) {
    AddPassImpl(name, nullptr, nullptr);
    return;
  }
  AddPassImpl(name, &setup, [](void *context, PassBuilder &builder) {
    (*static_cast<std::function<void(PassBuilder &)> *>(context))(builder);
  });
}

void RenderGraph::ReleaseImage(ImageHandle image, VkImageLayout final_layout) {
  if (!impl_->CanEdit()) {
    return;
  }
  impl_->releases_.push_back(detail::ReleaseDecl{image, final_layout});
}

void RenderGraph::SetFinalLayout(ImageHandle image, VkImageLayout final_layout) {
  if (!impl_->CanEdit()) {
    return;
  }
  detail::ResourceSlot *slot = impl_->FindImageSlot(image);
  if (slot == nullptr) {
    impl_->error_ = "SetFinalLayout: unknown or stale image handle";
    return;
  }
  if (final_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
    impl_->error_ = "SetFinalLayout: final layout must not be UNDEFINED";
    return;
  }
  slot->has_final_layout = true;
  slot->final_layout = final_layout;
}

void RenderGraph::AddClearColorPass(std::string_view name, ImageHandle image,
                                    VkClearColorValue color, SubresourceRange range) {
  AddPass(name, [image, color, range](PassBuilder &pass) {
    pass.Write(image, ImageAccess{.stage = stage::kClear,
                                  .access = access::kTransferWrite,
                                  .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  .range = range});
    pass.Record([image, color, range](PassContext &ctx) {
      const VkImage vk_image = ctx.Image(image);
      if (vk_image == VK_NULL_HANDLE) {
        return;
      }
      const VkImageSubresourceRange vk_range =
          detail::ResolveImageSubresourceRange(ctx.ImageDesc(image), range);
      ctx.Device()->vkCmdClearColorImage(ctx.Cmd(), vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         &color, 1, &vk_range);
    });
  });
}

void RenderGraph::AddClearDepthStencilPass(std::string_view name, ImageHandle image,
                                           VkClearDepthStencilValue value,
                                           VkImageAspectFlags aspects, SubresourceRange range) {
  AddPass(name, [image, value, aspects, range](PassBuilder &pass) {
    pass.Write(image, ImageAccess{.stage = stage::kClear,
                                  .access = access::kTransferWrite,
                                  .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  .range = range});
    pass.Record([image, value, aspects, range](PassContext &ctx) {
      const VkImage vk_image = ctx.Image(image);
      if (vk_image == VK_NULL_HANDLE) {
        return;
      }
      const VkImageSubresourceRange vk_range =
          detail::ResolveImageSubresourceRange(ctx.ImageDesc(image), range, aspects);
      ctx.Device()->vkCmdClearDepthStencilImage(
          ctx.Cmd(), vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &vk_range);
    });
  });
}

void RenderGraph::AddCopyImagePass(std::string_view name, ImageHandle src, ImageHandle dst,
                                   std::span<const VkImageCopy> regions) {
  std::vector<VkImageCopy> copies(regions.begin(), regions.end());
  AddPass(name, [src, dst, copies = std::move(copies)](PassBuilder &pass) {
    pass.Read(src, ImageAccess{.stage = stage::kCopy,
                               .access = access::kTransferRead,
                               .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
    pass.Write(dst, ImageAccess{.stage = stage::kCopy,
                                .access = access::kTransferWrite,
                                .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});
    pass.Record([src, dst, copies](PassContext &ctx) {
      const VkImage src_image = ctx.Image(src);
      const VkImage dst_image = ctx.Image(dst);
      if (src_image == VK_NULL_HANDLE || dst_image == VK_NULL_HANDLE || copies.empty()) {
        return;
      }
      ctx.Device()->vkCmdCopyImage(ctx.Cmd(), src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   static_cast<std::uint32_t>(copies.size()), copies.data());
    });
  });
}

void RenderGraph::AddCopyImagePass(std::string_view name, ImageHandle src, ImageHandle dst,
                                   const VkImageCopy &region) {
  AddCopyImagePass(name, src, dst, std::span(&region, 1));
}

void RenderGraph::AddCopyBufferPass(std::string_view name, BufferHandle src, BufferHandle dst,
                                    std::span<const VkBufferCopy> regions) {
  std::vector<VkBufferCopy> copies(regions.begin(), regions.end());
  AddPass(name, [src, dst, copies = std::move(copies)](PassBuilder &pass) {
    pass.Read(src, BufferAccess{.stage = stage::kCopy, .access = access::kTransferRead});
    pass.Write(dst, BufferAccess{.stage = stage::kCopy, .access = access::kTransferWrite});
    pass.Record([src, dst, copies](PassContext &ctx) {
      const VkBuffer src_buffer = ctx.Buffer(src);
      const VkBuffer dst_buffer = ctx.Buffer(dst);
      if (src_buffer == VK_NULL_HANDLE || dst_buffer == VK_NULL_HANDLE || copies.empty()) {
        return;
      }
      ctx.Device()->vkCmdCopyBuffer(ctx.Cmd(), src_buffer, dst_buffer,
                                    static_cast<std::uint32_t>(copies.size()), copies.data());
    });
  });
}

void RenderGraph::AddCopyImageToBufferPass(std::string_view name, ImageHandle src, BufferHandle dst,
                                           std::span<const VkBufferImageCopy> regions) {
  std::vector<VkBufferImageCopy> copies(regions.begin(), regions.end());
  AddPass(name, [src, dst, copies = std::move(copies)](PassBuilder &pass) {
    pass.Read(src, ImageAccess{.stage = stage::kCopy,
                               .access = access::kTransferRead,
                               .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
    pass.Write(dst, BufferAccess{.stage = stage::kCopy, .access = access::kTransferWrite});
    pass.Record([src, dst, copies](PassContext &ctx) {
      const VkImage src_image = ctx.Image(src);
      const VkBuffer dst_buffer = ctx.Buffer(dst);
      if (src_image == VK_NULL_HANDLE || dst_buffer == VK_NULL_HANDLE || copies.empty()) {
        return;
      }
      ctx.Device()->vkCmdCopyImageToBuffer(
          ctx.Cmd(), src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buffer,
          static_cast<std::uint32_t>(copies.size()), copies.data());
    });
  });
}

void RenderGraph::AddCopyBufferToImagePass(std::string_view name, BufferHandle src, ImageHandle dst,
                                           std::span<const VkBufferImageCopy> regions) {
  std::vector<VkBufferImageCopy> copies(regions.begin(), regions.end());
  AddPass(name, [src, dst, copies = std::move(copies)](PassBuilder &pass) {
    pass.Read(src, BufferAccess{.stage = stage::kCopy, .access = access::kTransferRead});
    pass.Write(dst, ImageAccess{.stage = stage::kCopy,
                                .access = access::kTransferWrite,
                                .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});
    pass.Record([src, dst, copies](PassContext &ctx) {
      const VkBuffer src_buffer = ctx.Buffer(src);
      const VkImage dst_image = ctx.Image(dst);
      if (src_buffer == VK_NULL_HANDLE || dst_image == VK_NULL_HANDLE || copies.empty()) {
        return;
      }
      ctx.Device()->vkCmdCopyBufferToImage(
          ctx.Cmd(), src_buffer, dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          static_cast<std::uint32_t>(copies.size()), copies.data());
    });
  });
}

void RenderGraph::AddResolveImagePass(std::string_view name, ImageHandle src, ImageHandle dst,
                                      std::span<const VkImageResolve> regions) {
  std::vector<VkImageResolve> resolves(regions.begin(), regions.end());
  AddPass(name, [src, dst, resolves = std::move(resolves)](PassBuilder &pass) {
    pass.Read(src, ImageAccess{.stage = stage::kCopy,
                               .access = access::kTransferRead,
                               .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
    pass.Write(dst, ImageAccess{.stage = stage::kCopy,
                                .access = access::kTransferWrite,
                                .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});
    pass.Record([src, dst, resolves](PassContext &ctx) {
      const VkImage src_image = ctx.Image(src);
      const VkImage dst_image = ctx.Image(dst);
      if (src_image == VK_NULL_HANDLE || dst_image == VK_NULL_HANDLE || resolves.empty()) {
        return;
      }
      ctx.Device()->vkCmdResolveImage(ctx.Cmd(), src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      static_cast<std::uint32_t>(resolves.size()), resolves.data());
    });
  });
}

auto RenderGraph::Compile(const CompileOptions &options) -> bool { return impl_->Compile(options); }

auto RenderGraph::Record(VkCommandBuffer cmd, const vkw::Device &device, vkw::Allocator *allocator,
                         const RecordOptions &options) -> bool {
  return impl_->RecordInternal(std::span(&cmd, 1), false, device, allocator, options);
}

auto RenderGraph::RecordBatches(std::span<const VkCommandBuffer> command_buffers,
                                const vkw::Device &device, vkw::Allocator *allocator,
                                const RecordOptions &options) -> bool {
  return impl_->RecordInternal(command_buffers, true, device, allocator, options);
}

auto RenderGraph::Plan() const -> const GraphPlan & { return impl_->EnsurePlanBuilt(); }

auto RenderGraph::Dump() const -> std::string { return impl_->Dump(); }

auto RenderGraph::DumpDot() const -> std::string { return impl_->DumpDot(); }

auto RenderGraph::LastError() const -> std::string_view { return impl_->error_; }

}  // namespace vkw

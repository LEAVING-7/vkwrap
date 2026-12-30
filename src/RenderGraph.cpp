#include "vkw/RenderGraph.hpp"

#include <algorithm>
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

auto RequiredBufferUsage(VkAccessFlags2 access) -> VkBufferUsageFlags {
  VkBufferUsageFlags usage = 0;
  if ((access & VK_ACCESS_2_UNIFORM_READ_BIT) != 0) {
    usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
  }
  if ((access
       & (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT
          | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT))
      != 0) {
    usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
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
};

auto ResolveRange(const RenderImageDesc &desc, SubresourceRange range, ResolvedRange &out,
                  std::string &error) -> bool {
  if (desc.mip_levels == 0 || desc.array_layers == 0) {
    error = "image has zero mip levels or array layers";
    return false;
  }
  out.base_mip = range.base_mip;
  out.base_layer = range.base_layer;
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
  std::vector<SubresourceState> state;
  VkImageUsageFlags effective_image_usage = 0;
  VkBufferUsageFlags effective_buffer_usage = 0;
};

auto SlotName(const ResourceSlot &slot) -> const std::string & {
  return slot.kind == ResourceKind::Image ? slot.image_desc.name : slot.buffer_desc.name;
}

auto SubresourceCount(const ResourceSlot &slot) -> std::uint32_t {
  if (slot.kind == ResourceKind::Buffer) {
    return 1;
  }
  const std::uint32_t mips = std::max<std::uint32_t>(1, slot.image_desc.mip_levels);
  const std::uint32_t layers = std::max<std::uint32_t>(1, slot.image_desc.array_layers);
  return mips * layers;
}

auto InitSlotState(ResourceSlot &slot) -> void {
  slot.state.assign(SubresourceCount(slot), SubresourceState{});
  const VkImageLayout layout =
      slot.kind == ResourceKind::Image ? slot.initial_layout : VK_IMAGE_LAYOUT_UNDEFINED;
  for (auto &state : slot.state) {
    state.layout = layout;
  }
}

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
};

struct PassRecord {
  std::string name;
  std::vector<ResourceUseDecl> uses;
  std::vector<std::string> after;
  std::function<void(PassContext &)> record;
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
};

struct ValidatedPass {
  std::vector<ResolvedUse> uses;
  std::vector<std::uint32_t> after_nodes;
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
  std::vector<InternalBarrier> barriers_before;
};

struct RawBarrier {
  std::uint32_t slot_index = 0;
  ResourceKind kind = ResourceKind::Image;
  std::uint32_t mip = 0;
  std::uint32_t layer = 0;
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

}  // namespace

struct RenderGraphImpl {
  struct PoolEntry {
    ResourceKind kind = ResourceKind::Image;
    RenderImageDesc image_desc;
    RenderBufferDesc buffer_desc;
    vkw::Image image;
    vkw::ImageView view;
    vkw::Buffer buffer;
    std::uint32_t last_used_frame = 0;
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
  std::vector<ReleaseDecl> releases_;
  std::uint32_t frame_serial_ = 0;
  GraphPlan plan_;
  std::vector<CompiledPass> compiled_passes_;
  std::vector<InternalBarrier> release_barriers_;
  std::vector<TransientSlotRef> used_transient_slots_;
  std::vector<PoolEntry> pool_;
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
    compiled_passes_.clear();
    release_barriers_.clear();
    used_transient_slots_.clear();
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
    InitSlotState(slot);
    slot.effective_image_usage = slot.image_desc.usage;
    const ImageHandle handle = image_pool_.Acquire();
    if (!handle) {
      error_ = "image resource pool capacity exceeded";
      return {};
    }
    if (image_slots_.size() <= handle.index) {
      image_slots_.resize(static_cast<std::size_t>(handle.index) + 1);
    }
    const ResourceOrigin origin = slot.origin;
    image_slots_[handle.index] = std::move(slot);
    image_handles_.push_back(handle);
    if (origin != ResourceOrigin::Persistent) {
      frame_image_handles_.push_back(handle);
    }
    return handle;
  }

  auto AddBufferSlot(ResourceSlot slot) -> BufferHandle {
    InitSlotState(slot);
    slot.effective_buffer_usage = slot.buffer_desc.usage;
    const BufferHandle handle = buffer_pool_.Acquire();
    if (!handle) {
      error_ = "buffer resource pool capacity exceeded";
      return {};
    }
    if (buffer_slots_.size() <= handle.index) {
      buffer_slots_.resize(static_cast<std::size_t>(handle.index) + 1);
    }
    const ResourceOrigin origin = slot.origin;
    buffer_slots_[handle.index] = std::move(slot);
    buffer_handles_.push_back(handle);
    if (origin != ResourceOrigin::Persistent) {
      frame_buffer_handles_.push_back(handle);
    }
    return handle;
  }

  void BeginFrame() {
    for (ImageHandle handle : frame_image_handles_) {
      image_pool_.Release(handle);
      if (handle.index < image_slots_.size()) {
        image_slots_[handle.index] = ResourceSlot{};
      }
    }
    frame_image_handles_.clear();
    image_handles_.erase(
        std::remove_if(image_handles_.begin(), image_handles_.end(),
                       [this](ImageHandle handle) { return !image_pool_.Validate(handle); }),
        image_handles_.end());

    for (BufferHandle handle : frame_buffer_handles_) {
      buffer_pool_.Release(handle);
      if (handle.index < buffer_slots_.size()) {
        buffer_slots_[handle.index] = ResourceSlot{};
      }
    }
    frame_buffer_handles_.clear();
    buffer_handles_.erase(
        std::remove_if(buffer_handles_.begin(), buffer_handles_.end(),
                       [this](BufferHandle handle) { return !buffer_pool_.Validate(handle); }),
        buffer_handles_.end());

    passes_.clear();
    releases_.clear();
    plan_ = {};
    compiled_passes_.clear();
    release_barriers_.clear();
    used_transient_slots_.clear();
    compiled_ = false;
    recorded_ = false;
    error_.clear();
    ++frame_serial_;
    if (frame_serial_ == 0) {
      frame_serial_ = 1;
    }
  }

  auto AddUse(std::uint32_t pass_index, UseMode mode, ResourceKind kind, std::uint32_t handle_index,
              std::uint32_t handle_generation, VkPipelineStageFlags2 stage, VkAccessFlags2 access,
              VkImageLayout layout, SubresourceRange range) -> void {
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
    });
  }

  auto MergeRawBarriers(const std::vector<RawBarrier> &raw, std::vector<BarrierPlan> &plan_out,
                        std::vector<InternalBarrier> &internal_out) -> void {
    struct BarrierKey {
      std::uint32_t slot_index = 0;
      ResourceKind kind = ResourceKind::Image;
      VkPipelineStageFlags2 src_stage = 0;
      VkAccessFlags2 src_access = 0;
      VkPipelineStageFlags2 dst_stage = 0;
      VkAccessFlags2 dst_access = 0;
      VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;

      auto operator==(const BarrierKey &other) const -> bool {
        return slot_index == other.slot_index && kind == other.kind && src_stage == other.src_stage
               && src_access == other.src_access && dst_stage == other.dst_stage
               && dst_access == other.dst_access && old_layout == other.old_layout
               && new_layout == other.new_layout;
      }
    };

    struct Group {
      BarrierKey key;
      std::uint32_t mips = 1;
      std::uint32_t layers = 1;
      std::vector<std::uint8_t> cells;
    };

    std::vector<Group> groups;
    for (const RawBarrier &barrier : raw) {
      const BarrierKey key{
          .slot_index = barrier.slot_index,
          .kind = barrier.kind,
          .src_stage = barrier.src_stage,
          .src_access = barrier.src_access,
          .dst_stage = barrier.dst_stage,
          .dst_access = barrier.dst_access,
          .old_layout = barrier.old_layout,
          .new_layout = barrier.new_layout,
      };
      std::size_t group_index = groups.size();
      for (std::size_t i = 0; i < groups.size(); ++i) {
        if (groups[i].key == key) {
          group_index = i;
          break;
        }
      }
      if (group_index == groups.size()) {
        const ResourceSlot &slot = SlotAt(barrier.kind, barrier.slot_index);
        Group group;
        group.key = key;
        if (barrier.kind == ResourceKind::Image) {
          group.mips = std::max<std::uint32_t>(1, slot.image_desc.mip_levels);
          group.layers = std::max<std::uint32_t>(1, slot.image_desc.array_layers);
        }
        group.cells.assign(static_cast<std::size_t>(group.mips) * group.layers, 0);
        groups.push_back(std::move(group));
      }
      Group &group = groups[group_index];
      if (barrier.kind == ResourceKind::Image) {
        group.cells[static_cast<std::size_t>(barrier.layer) * group.mips + barrier.mip] = 1;
      } else {
        group.cells[0] = 1;
      }
    }

    for (Group &group : groups) {
      const ResourceSlot &slot = SlotAt(group.key.kind, group.key.slot_index);
      auto emit = [&](std::uint32_t base_mip, std::uint32_t mip_count, std::uint32_t base_layer,
                      std::uint32_t layer_count) {
        BarrierPlan plan;
        plan.resource = SlotName(slot);
        plan.kind = group.key.kind;
        plan.src_stage = group.key.src_stage;
        plan.src_access = group.key.src_access;
        plan.dst_stage = group.key.dst_stage;
        plan.dst_access = group.key.dst_access;
        plan.old_layout = group.key.old_layout;
        plan.new_layout = group.key.new_layout;
        plan.range.base_mip = base_mip;
        plan.range.mip_count = mip_count;
        plan.range.base_layer = base_layer;
        plan.range.layer_count = layer_count;
        plan_out.push_back(plan);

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

  auto Compile(const CompileOptions &options) -> bool {
    if (compiled_) {
      return Fail("Compile already called this frame");
    }
    error_.clear();
    plan_ = {};
    compiled_passes_.clear();
    release_barriers_.clear();
    used_transient_slots_.clear();
    recorded_ = false;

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
        if (desc.extent.width == 0 || desc.extent.height == 0) {
          return Fail(std::format("image '{}': extent must be non-zero", name));
        }
        if (desc.aspect == 0) {
          return Fail(std::format("image '{}': aspect must be non-zero", name));
        }
        if (desc.mip_levels == 0 || desc.array_layers == 0) {
          return Fail(std::format("image '{}': mip_levels and array_layers must be >= 1", name));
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
      validated_releases.push_back(ValidatedRelease{slot_index, release.layout});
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
        if (use.kind == ResourceKind::Image) {
          if (!ResolveRange(slot->image_desc, use.range, resolved_range, error)) {
            return Fail(
                std::format("pass '{}' resource '{}': {}", pass.name, resource_name, error));
          }
        } else {
          resolved_range = ResolvedRange{0, 1, 0, 1};
        }

        validated.uses.push_back(ResolvedUse{
            .slot_index = slot_index,
            .kind = use.kind,
            .mode = use.mode,
            .stage = use.stage,
            .access = use.access,
            .layout = use.layout,
            .range = resolved_range,
        });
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
        const std::uint32_t mips = slot.image_desc.mip_levels;
        for (std::uint32_t layer = use.range.base_layer;
             layer < use.range.base_layer + use.range.layer_count; ++layer) {
          for (std::uint32_t mip = use.range.base_mip;
               mip < use.range.base_mip + use.range.mip_count; ++mip) {
            process_conflict(conflicts[layer * mips + mip], i, is_write, has_read);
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
        plan_.eliminated_passes.push_back(passes_[i].name);
      }
    }

    // ---- Infer / validate usages -------------------------------------------
    std::vector<VkImageUsageFlags> required_img_usage(image_slots_.size(), 0);
    std::vector<VkBufferUsageFlags> required_buf_usage(buffer_slots_.size(), 0);
    std::vector<std::uint8_t> used_img(image_slots_.size(), 0);
    std::vector<std::uint8_t> used_buf(buffer_slots_.size(), 0);

    for (std::uint32_t node : scheduled) {
      for (const ResolvedUse &use : validated_passes[node].uses) {
        if (use.kind == ResourceKind::Image) {
          used_img[use.slot_index] = 1;
          required_img_usage[use.slot_index] |= RequiredImageUsage(use.access, use.layout);
        } else {
          used_buf[use.slot_index] = 1;
          required_buf_usage[use.slot_index] |= RequiredBufferUsage(use.access);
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
    }
    for (BufferHandle handle : buffer_handles_) {
      const std::uint32_t i = handle.index;
      if (!resolve_usage(buffer_slots_[i], required_buf_usage[i], used_buf[i] != 0)) {
        return false;
      }
    }

    // ---- Barrier planning ---------------------------------------------------
    std::vector<std::vector<SubresourceState>> work_images(image_slots_.size());
    std::vector<std::vector<SubresourceState>> work_buffers(buffer_slots_.size());
    for (ImageHandle handle : image_handles_) {
      work_images[handle.index] = image_slots_[handle.index].state;
    }
    for (BufferHandle handle : buffer_handles_) {
      work_buffers[handle.index] = buffer_slots_[handle.index].state;
    }

    struct UsageTrack {
      bool used = false;
      std::uint32_t first = 0;
      std::uint32_t last = 0;
    };

    std::vector<UsageTrack> track_images(image_slots_.size());
    std::vector<UsageTrack> track_buffers(buffer_slots_.size());
    std::vector<std::uint8_t> seen_transient_images(image_slots_.size(), 0);
    std::vector<std::uint8_t> seen_transient_buffers(buffer_slots_.size(), 0);

    for (std::uint32_t sched_pos = 0; sched_pos < scheduled.size(); ++sched_pos) {
      const std::uint32_t node = scheduled[sched_pos];
      const ValidatedPass &pass = validated_passes[node];
      PassPlan pass_plan;
      pass_plan.name = passes_[node].name;
      pass_plan.declaration_index = node;
      pass_plan.side_effect = pass.side_effect;

      CompiledPass compiled_pass;
      compiled_pass.pass_decl_index = node;
      std::vector<RawBarrier> raw_barriers;

      for (const ResolvedUse &use : pass.uses) {
        ResourceSlot &slot = SlotAt(use.kind, use.slot_index);
        std::vector<SubresourceState> &states = use.kind == ResourceKind::Image
                                                    ? work_images[use.slot_index]
                                                    : work_buffers[use.slot_index];
        UsageTrack &track = use.kind == ResourceKind::Image ? track_images[use.slot_index]
                                                            : track_buffers[use.slot_index];
        if (!track.used) {
          track.used = true;
          track.first = sched_pos;
        }
        track.last = sched_pos;
        if (slot.origin == ResourceOrigin::Transient) {
          if (use.kind == ResourceKind::Image) {
            seen_transient_images[use.slot_index] = 1;
          } else {
            seen_transient_buffers[use.slot_index] = 1;
          }
        }

        const bool is_image = use.kind == ResourceKind::Image;
        const VkImageLayout new_layout = is_image ? use.layout : VK_IMAGE_LAYOUT_UNDEFINED;
        const bool use_is_write = IsWriteAccess(use.access);
        std::string transient_error;
        auto process_subresource = [&](std::uint32_t mip, std::uint32_t layer) -> bool {
          const std::uint32_t index = is_image ? layer * slot.image_desc.mip_levels + mip : 0;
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
            raw_barriers.push_back(RawBarrier{
                .slot_index = use.slot_index,
                .kind = use.kind,
                .mip = mip,
                .layer = layer,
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
          if (!process_subresource(0, 0)) {
            return Fail(transient_error);
          }
          continue;
        }
        for (std::uint32_t layer = use.range.base_layer;
             layer < use.range.base_layer + use.range.layer_count; ++layer) {
          for (std::uint32_t mip = use.range.base_mip;
               mip < use.range.base_mip + use.range.mip_count; ++mip) {
            if (!process_subresource(mip, layer)) {
              return Fail(transient_error);
            }
          }
        }
      }

      MergeRawBarriers(raw_barriers, pass_plan.barriers_before, compiled_pass.barriers_before);
      plan_.passes.push_back(std::move(pass_plan));
      compiled_passes_.push_back(std::move(compiled_pass));
    }

    for (ImageHandle handle : image_handles_) {
      if (seen_transient_images[handle.index] != 0) {
        used_transient_slots_.push_back(TransientSlotRef{ResourceKind::Image, handle.index});
      }
    }
    for (BufferHandle handle : buffer_handles_) {
      if (seen_transient_buffers[handle.index] != 0) {
        used_transient_slots_.push_back(TransientSlotRef{ResourceKind::Buffer, handle.index});
      }
    }

    // ---- Release barriers (final external layout) ---------------------------
    for (const ValidatedRelease &release : validated_releases) {
      ResourceSlot &slot = image_slots_[release.slot_index];
      std::vector<SubresourceState> &states = work_images[release.slot_index];
      std::vector<RawBarrier> raw_barriers;
      const std::uint32_t mips = slot.image_desc.mip_levels;
      const std::uint32_t layers = slot.image_desc.array_layers;
      for (std::uint32_t layer = 0; layer < layers; ++layer) {
        for (std::uint32_t mip = 0; mip < mips; ++mip) {
          SubresourceState &state = states[layer * mips + mip];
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
                (state.has_write ? state.write_stage : 0) | (state.has_read ? state.read_stage : 0);
            if (combined_stage != 0) {
              src_stage = combined_stage;
            }
            src_access = (state.has_write ? state.write_access : 0)
                         | (state.has_read ? state.read_access : 0);
          }
          raw_barriers.push_back(RawBarrier{
              .slot_index = release.slot_index,
              .kind = ResourceKind::Image,
              .mip = mip,
              .layer = layer,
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
      MergeRawBarriers(raw_barriers, plan_.release_barriers, release_barriers_);
    }

    // ---- Commit persistent state and fill plan ------------------------------
    for (ImageHandle handle : image_handles_) {
      ResourceSlot &slot = image_slots_[handle.index];
      if (slot.origin == ResourceOrigin::Persistent) {
        slot.state = work_images[handle.index];
      }
    }
    for (BufferHandle handle : buffer_handles_) {
      ResourceSlot &slot = buffer_slots_[handle.index];
      if (slot.origin == ResourceOrigin::Persistent) {
        slot.state = work_buffers[handle.index];
      }
    }

    auto add_resource_plan = [&](const ResourceSlot &slot, bool used, std::uint32_t first,
                                 std::uint32_t last) {
      ResourcePlan resource;
      resource.name = SlotName(slot);
      resource.kind = slot.kind;
      resource.origin = slot.origin;
      resource.used = used;
      resource.first_pass = first;
      resource.last_pass = last;
      plan_.resources.push_back(std::move(resource));
    };
    for (ImageHandle handle : image_handles_) {
      const std::uint32_t i = handle.index;
      add_resource_plan(image_slots_[i], track_images[i].used, track_images[i].first,
                        track_images[i].last);
    }
    for (BufferHandle handle : buffer_handles_) {
      const std::uint32_t i = handle.index;
      add_resource_plan(buffer_slots_[i], track_buffers[i].used, track_buffers[i].first,
                        track_buffers[i].last);
    }

    plan_.total_barriers = 0;
    for (const PassPlan &pass : plan_.passes) {
      plan_.total_barriers += static_cast<std::uint32_t>(pass.barriers_before.size());
    }
    plan_.total_barriers += static_cast<std::uint32_t>(plan_.release_barriers.size());

    compiled_ = true;
    recorded_ = false;
    return true;
  }

  auto EmitBarriers(VkCommandBuffer cmd, const vkw::Device &device,
                    const std::vector<InternalBarrier> &barriers) const -> bool {
    if (barriers.empty()) {
      return true;
    }
    std::vector<VkImageMemoryBarrier2> image_barriers;
    std::vector<VkBufferMemoryBarrier2> buffer_barriers;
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
            .subresourceRange =
                {
                    .aspectMask = slot.image_desc.aspect,
                    .baseMipLevel = barrier.range.base_mip,
                    .levelCount = barrier.range.mip_count,
                    .baseArrayLayer = barrier.range.base_layer,
                    .layerCount = barrier.range.layer_count,
                },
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

  auto Record(VkCommandBuffer cmd, const vkw::Device &device, vkw::Allocator *allocator,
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
      std::uint32_t best_last_used = std::numeric_limits<std::uint32_t>::max();
      for (std::size_t i = 0; i < pool_.size(); ++i) {
        PoolEntry &entry = pool_[i];
        if (entry.used_this_frame || entry.kind != slot.kind) {
          continue;
        }
        bool matches = false;
        if (is_image) {
          const RenderImageDesc &a = entry.image_desc;
          const RenderImageDesc &b = slot.image_desc;
          matches = a.format == b.format && a.extent.width == b.extent.width
                    && a.extent.height == b.extent.height && a.aspect == b.aspect
                    && a.usage == slot.effective_image_usage && a.mip_levels == b.mip_levels
                    && a.array_layers == b.array_layers && a.samples == b.samples;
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
          VkImageCreateInfo image_info =
              vkw::MakeImageCreateInfo2D(desc.format, desc.extent, slot.effective_image_usage,
                                         desc.mip_levels, desc.samples, VK_IMAGE_LAYOUT_UNDEFINED);
          image_info.arrayLayers = desc.array_layers;
          entry.image = allocator->CreateImage(image_info);
          if (!entry.image) {
            error_ = std::format("Record: failed to create transient image '{}'", SlotName(slot));
            return false;
          }
          slot.image = entry.image.Handle();
          slot.view = VK_NULL_HANDLE;
          if (ImageSupportsView(slot.effective_image_usage)) {
            VkImageViewCreateInfo view_info = vkw::MakeImageViewCreateInfo2D(
                entry.image.Handle(), desc.format, desc.aspect, desc.mip_levels);
            if (desc.array_layers > 1) {
              view_info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            }
            view_info.subresourceRange.baseArrayLayer = 0;
            view_info.subresourceRange.layerCount = desc.array_layers;
            entry.view = allocator->CreateImageView(view_info);
            if (!entry.view) {
              error_ =
                  std::format("Record: failed to create transient image view '{}'", SlotName(slot));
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
            error_ = std::format("Record: failed to create transient buffer '{}'", SlotName(slot));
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
      pool_[best_entry].last_used_frame = frame_serial_;
    }

    for (const CompiledPass &pass : compiled_passes_) {
      const PassRecord &record = passes_[pass.pass_decl_index];
      if (options.debug_labels) {
        vkw::CmdBeginLabel(device, cmd, record.name.c_str());
      }
      if (!EmitBarriers(cmd, device, pass.barriers_before)) {
        error_ = std::format("Record: missing Vulkan handle while emitting barriers for pass '{}'",
                             record.name);
        if (options.debug_labels) {
          vkw::CmdEndLabel(device, cmd);
        }
        return false;
      }
      if (record.record) {
        PassContext context(*this, cmd, device);
        record.record(context);
      }
      if (options.debug_labels) {
        vkw::CmdEndLabel(device, cmd);
      }
    }

    if (!release_barriers_.empty()) {
      if (options.debug_labels) {
        vkw::CmdBeginLabel(device, cmd, "RenderGraph::Release");
      }
      if (!EmitBarriers(cmd, device, release_barriers_)) {
        error_ = "Record: missing Vulkan handle while emitting release barriers";
        if (options.debug_labels) {
          vkw::CmdEndLabel(device, cmd);
        }
        return false;
      }
      if (options.debug_labels) {
        vkw::CmdEndLabel(device, cmd);
      }
    }

    recorded_ = true;
    return true;
  }

  auto Dump() const -> std::string {
    std::string out;
    out += std::format("RenderGraph plan: {} pass(es), {} barrier(s)\n", plan_.passes.size(),
                       plan_.total_barriers);
    out += "Passes:\n";
    for (std::size_t i = 0; i < plan_.passes.size(); ++i) {
      const PassPlan &pass = plan_.passes[i];
      out += std::format("  [{}] {}{}\n", i, pass.name, pass.side_effect ? " (side-effect)" : "");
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
    if (!plan_.eliminated_passes.empty()) {
      out += "  culled:";
      for (const std::string &name : plan_.eliminated_passes) {
        out += " " + name;
      }
      out += "\n";
    }
    out += "Resources:\n";
    for (const ResourcePlan &resource : plan_.resources) {
      if (resource.used) {
        out += std::format("  {} {} {} lifetime [{}..{}]\n", KindName(resource.kind), resource.name,
                           OriginName(resource.origin), resource.first_pass, resource.last_pass);
      } else {
        out += std::format("  {} {} {} unused\n", KindName(resource.kind), resource.name,
                           OriginName(resource.origin));
      }
    }
    if (!plan_.release_barriers.empty()) {
      out += "Release:\n";
      for (const BarrierPlan &barrier : plan_.release_barriers) {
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
  return slot != nullptr ? slot->view : VK_NULL_HANDLE;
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
                image.generation, access.stage, access.access, access.layout, access.range);
  return *this;
}

auto PassBuilder::Write(ImageHandle image, ImageAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::Write, ResourceKind::Image, image.index,
                image.generation, access.stage, access.access, access.layout, access.range);
  return *this;
}

auto PassBuilder::ReadWrite(ImageHandle image, ImageAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::ReadWrite, ResourceKind::Image, image.index,
                image.generation, access.stage, access.access, access.layout, access.range);
  return *this;
}

auto PassBuilder::Read(BufferHandle buffer, BufferAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::Read, ResourceKind::Buffer, buffer.index,
                buffer.generation, access.stage, access.access, VK_IMAGE_LAYOUT_UNDEFINED,
                SubresourceRange{});
  return *this;
}

auto PassBuilder::Write(BufferHandle buffer, BufferAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::Write, ResourceKind::Buffer, buffer.index,
                buffer.generation, access.stage, access.access, VK_IMAGE_LAYOUT_UNDEFINED,
                SubresourceRange{});
  return *this;
}

auto PassBuilder::ReadWrite(BufferHandle buffer, BufferAccess access) -> PassBuilder & {
  impl_->AddUse(pass_index_, detail::UseMode::ReadWrite, ResourceKind::Buffer, buffer.index,
                buffer.generation, access.stage, access.access, VK_IMAGE_LAYOUT_UNDEFINED,
                SubresourceRange{});
  return *this;
}

auto PassBuilder::Record(std::function<void(PassContext &)> callback) -> PassBuilder & {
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

RenderGraph::RenderGraph() : impl_(std::make_unique<detail::RenderGraphImpl>()) {}

RenderGraph::~RenderGraph() = default;

void RenderGraph::BeginFrame() { impl_->BeginFrame(); }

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

void RenderGraph::AddPass(std::string_view name, std::function<void(PassBuilder &)> setup) {
  if (!impl_->CanEdit()) {
    return;
  }
  impl_->passes_.push_back(detail::PassRecord{});
  const auto pass_index = static_cast<std::uint32_t>(impl_->passes_.size() - 1);
  impl_->passes_[pass_index].name = std::string(name);
  PassBuilder builder(*impl_, pass_index);
  if (setup) {
    setup(builder);
  }
}

void RenderGraph::ReleaseImage(ImageHandle image, VkImageLayout final_layout) {
  if (!impl_->CanEdit()) {
    return;
  }
  impl_->releases_.push_back(detail::ReleaseDecl{image, final_layout});
}

auto RenderGraph::Compile(const CompileOptions &options) -> bool { return impl_->Compile(options); }

auto RenderGraph::Record(VkCommandBuffer cmd, const vkw::Device &device, vkw::Allocator *allocator,
                         const RecordOptions &options) -> bool {
  return impl_->Record(cmd, device, allocator, options);
}

auto RenderGraph::Plan() const -> const GraphPlan & { return impl_->plan_; }

auto RenderGraph::Dump() const -> std::string { return impl_->Dump(); }

auto RenderGraph::LastError() const -> std::string_view { return impl_->error_; }

}  // namespace vkw

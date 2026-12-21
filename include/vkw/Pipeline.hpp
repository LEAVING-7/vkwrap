#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <utility>
#include <vector>

#include <volk.h>

namespace vkw {

// Reads a SPIR-V binary from disk and validates word count and magic number.
auto LoadSpirv(const std::filesystem::path &path) -> std::vector<std::uint32_t>;

// Move-only RAII wrapper over a VkPipelineLayout.
class PipelineLayout final {
 public:
  PipelineLayout() = default;
  PipelineLayout(const PipelineLayout &) = delete;
  auto operator=(const PipelineLayout &) -> PipelineLayout & = delete;

  PipelineLayout(PipelineLayout &&other) noexcept { *this = std::move(other); }

  auto operator=(PipelineLayout &&other) noexcept -> PipelineLayout & {
    if (this != &other) {
      Reset();
      device_ = std::exchange(other.device_, VK_NULL_HANDLE);
      layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~PipelineLayout() { Reset(); }

  auto Init(VkDevice device, std::span<const VkDescriptorSetLayout> set_layouts = {},
            std::span<const VkPushConstantRange> push_constant_ranges = {}) -> VkResult;
  // Convenience overload for a single push-constant block [0, push_size).
  auto Init(VkDevice device, std::span<const VkDescriptorSetLayout> set_layouts,
            VkShaderStageFlags push_stages, std::uint32_t push_size) -> VkResult;
  void Reset();

  [[nodiscard]]
  auto Handle() const -> VkPipelineLayout {
    return layout_;
  }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
};

struct ShaderStage {
  VkShaderStageFlagBits stage = VK_SHADER_STAGE_VERTEX_BIT;
  std::span<const std::uint32_t> spirv;
  const char *entry_point = "main";
  const VkSpecializationInfo *specialization = nullptr;
};

// Dynamic-rendering graphics pipeline state. Viewport, scissor and the whole
// vertex input state are always dynamic (set per draw via CmdSetViewportScissor
// / CmdSetVertexInput); everything else is baked at pipeline creation.
struct GraphicsPipelineDesc {
  std::span<const VkFormat> color_formats;
  VkFormat depth_format = VK_FORMAT_UNDEFINED;
  VkFormat stencil_format = VK_FORMAT_UNDEFINED;
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  bool primitive_restart = false;
  VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
  VkCullModeFlags cull_mode = VK_CULL_MODE_NONE;
  VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  bool depth_test = false;
  bool depth_write = false;
  VkCompareOp depth_op = VK_COMPARE_OP_LESS;
  bool depth_bounds_test = false;
  float min_depth_bounds = 0.0F;
  float max_depth_bounds = 1.0F;
  bool stencil_test = false;
  VkStencilOpState front{};
  VkStencilOpState back{};
  // Default per-attachment blend: disabled, or SRC_ALPHA / ONE_MINUS_SRC_ALPHA.
  bool alpha_blend = false;
  // Optional explicit per-attachment blend states; overrides alpha_blend.
  std::span<const VkPipelineColorBlendAttachmentState> blend_attachments;
  std::array<float, 4> blend_constants{0.0F, 0.0F, 0.0F, 0.0F};
  bool logic_op_enable = false;
  VkLogicOp logic_op = VK_LOGIC_OP_COPY;
  VkPipelineCreateFlags flags = 0;
};

// Move-only RAII wrapper over a graphics VkPipeline created for dynamic
// rendering (no VkRenderPass). The pipeline layout is shared and owned by the
// caller.
class GraphicsPipeline final {
 public:
  GraphicsPipeline() = default;
  GraphicsPipeline(const GraphicsPipeline &) = delete;
  auto operator=(const GraphicsPipeline &) -> GraphicsPipeline & = delete;

  GraphicsPipeline(GraphicsPipeline &&other) noexcept { *this = std::move(other); }

  auto operator=(GraphicsPipeline &&other) noexcept -> GraphicsPipeline & {
    if (this != &other) {
      Reset();
      device_ = std::exchange(other.device_, VK_NULL_HANDLE);
      pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
      layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~GraphicsPipeline() { Reset(); }

  auto Init(VkDevice device, VkPipelineLayout layout, std::span<const ShaderStage> stages,
            const GraphicsPipelineDesc &desc, VkPipelineCache cache = VK_NULL_HANDLE) -> VkResult;
  auto Init(VkDevice device, VkPipelineLayout layout, std::span<const std::uint32_t> vert_spirv,
            std::span<const std::uint32_t> frag_spirv, const GraphicsPipelineDesc &desc,
            VkPipelineCache cache = VK_NULL_HANDLE) -> VkResult;
  void Reset();

  [[nodiscard]]
  auto Handle() const -> VkPipeline {
    return pipeline_;
  }

  [[nodiscard]]
  auto Layout() const -> VkPipelineLayout {
    return layout_;
  }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;  // non-owning, shared with sibling pipelines
};

// Move-only RAII wrapper over a compute VkPipeline. The layout is shared and
// owned by the caller.
class ComputePipeline final {
 public:
  ComputePipeline() = default;
  ComputePipeline(const ComputePipeline &) = delete;
  auto operator=(const ComputePipeline &) -> ComputePipeline & = delete;

  ComputePipeline(ComputePipeline &&other) noexcept { *this = std::move(other); }

  auto operator=(ComputePipeline &&other) noexcept -> ComputePipeline & {
    if (this != &other) {
      Reset();
      device_ = std::exchange(other.device_, VK_NULL_HANDLE);
      pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
      layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
    }
    return *this;
  }

  ~ComputePipeline() { Reset(); }

  auto Init(VkDevice device, VkPipelineLayout layout, std::span<const std::uint32_t> spirv,
            const char *entry_point = "main", const VkSpecializationInfo *specialization = nullptr,
            VkPipelineCache cache = VK_NULL_HANDLE, VkPipelineCreateFlags flags = 0) -> VkResult;
  void Reset();

  [[nodiscard]]
  auto Handle() const -> VkPipeline {
    return pipeline_;
  }

  [[nodiscard]]
  auto Layout() const -> VkPipelineLayout {
    return layout_;
  }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;  // non-owning, shared with sibling pipelines
};

}  // namespace vkw

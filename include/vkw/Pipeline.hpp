#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <volk.h>

namespace vkw {

class Context;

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
      push_constant_ranges_ = std::move(other.push_constant_ranges_);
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

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return layout_ != VK_NULL_HANDLE;
  }

  // Push constant ranges passed to the last successful Init().
  [[nodiscard]]
  auto PushConstantRanges() const -> std::span<const VkPushConstantRange> {
    return push_constant_ranges_;
  }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  std::vector<VkPushConstantRange> push_constant_ranges_;
};

struct ShaderModuleIdentifier {
  std::uint32_t size = 0;
  std::array<std::uint8_t, VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT> bytes{};

  [[nodiscard]]
  auto Empty() const -> bool {
    return size == 0;
  }

  [[nodiscard]]
  auto operator==(const ShaderModuleIdentifier &other) const -> bool;
};

// Queries the driver-specific VK_EXT_shader_module_identifier identifier for
// `spirv` without creating a VkShaderModule. Returns an empty identifier when
// Context::ShaderModuleIdentifierSupported() is false.
[[nodiscard]]
auto GetShaderModuleIdentifier(const Context &context, std::span<const std::uint32_t> spirv)
    -> ShaderModuleIdentifier;

struct ShaderStage {
  VkShaderStageFlagBits stage = VK_SHADER_STAGE_VERTEX_BIT;
  std::span<const std::uint32_t> spirv;
  const char *entry_point = "main";
  const VkSpecializationInfo *specialization = nullptr;
  // Optional VK_EXT_shader_module_identifier fast path. The SPIR-V module is
  // still required as the fallback when the cached pipeline is unavailable.
  ShaderModuleIdentifier identifier{};
};

// Move-only RAII wrapper over a graphics VkPipeline created for dynamic
// rendering (no VkRenderPass). The pipeline layout is shared and owned by the
// caller. Create pipelines through GraphicsPipelineBuilder.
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
      dynamic_vertex_input_ = std::exchange(other.dynamic_vertex_input_, false);
    }
    return *this;
  }

  ~GraphicsPipeline() { Reset(); }

  void Reset();

  [[nodiscard]]
  auto Handle() const -> VkPipeline {
    return pipeline_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return pipeline_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Layout() const -> VkPipelineLayout {
    return layout_;
  }

  // True when the pipeline was created with DynamicVertexInput().
  [[nodiscard]]
  auto UsesDynamicVertexInput() const -> bool {
    return dynamic_vertex_input_;
  }

 private:
  friend class GraphicsPipelineBuilder;

  VkDevice device_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;  // non-owning, shared with sibling pipelines
  bool dynamic_vertex_input_ = false;
};

// Fluent builder for dynamic-rendering graphics pipelines. This is the only
// public creation path for GraphicsPipeline.
//
// Viewport and scissor are always dynamic (set with CmdSetViewportScissor or
// the WithCount helpers). Vertex input is selected with either
// VertexInput(bindings, attributes) for a static pVertexInputState or
// DynamicVertexInput() for VK_EXT_vertex_input_dynamic_state (requires
// Context::VertexInputDynamicStateSupported()). When neither is called the
// pipeline uses an empty static vertex input state. Everything else is baked
// at pipeline creation by the builder methods.
//
// Additional dynamic states (Vulkan 1.3+ core extended dynamic state, or
// extension states enabled through ContextCreateInfo::device_extensions /
// extra_features) are requested with DynamicState(); the caller is responsible
// for calling the matching vkCmdSet* command before drawing. The SPIR-V
// memory referenced by shader stages must stay alive until Build() returns.
class GraphicsPipelineBuilder final {
 public:
  GraphicsPipelineBuilder(VkPipelineLayout layout, std::span<const ShaderStage> stages);
  GraphicsPipelineBuilder(VkPipelineLayout layout, std::span<const std::uint32_t> vert_spirv,
                          std::span<const std::uint32_t> frag_spirv);

  auto ColorFormats(std::span<const VkFormat> formats) -> GraphicsPipelineBuilder & {
    color_formats_.assign(formats.begin(), formats.end());
    return *this;
  }

  auto DepthFormat(VkFormat format) -> GraphicsPipelineBuilder & {
    depth_format_ = format;
    return *this;
  }

  auto StencilFormat(VkFormat format) -> GraphicsPipelineBuilder & {
    stencil_format_ = format;
    return *this;
  }

  auto Samples(VkSampleCountFlagBits samples) -> GraphicsPipelineBuilder & {
    samples_ = samples;
    return *this;
  }

  auto Topology(VkPrimitiveTopology topology) -> GraphicsPipelineBuilder & {
    topology_ = topology;
    return *this;
  }

  auto PrimitiveRestart(bool enable) -> GraphicsPipelineBuilder & {
    primitive_restart_ = enable;
    return *this;
  }

  auto PolygonMode(VkPolygonMode mode) -> GraphicsPipelineBuilder & {
    polygon_mode_ = mode;
    return *this;
  }

  auto CullMode(VkCullModeFlags mode) -> GraphicsPipelineBuilder & {
    cull_mode_ = mode;
    return *this;
  }

  auto FrontFace(VkFrontFace face) -> GraphicsPipelineBuilder & {
    front_face_ = face;
    return *this;
  }

  auto DepthTest(bool enable) -> GraphicsPipelineBuilder & {
    depth_test_ = enable;
    return *this;
  }

  auto DepthWrite(bool enable) -> GraphicsPipelineBuilder & {
    depth_write_ = enable;
    return *this;
  }

  auto DepthCompareOp(VkCompareOp op) -> GraphicsPipelineBuilder & {
    depth_op_ = op;
    return *this;
  }

  auto DepthBoundsTest(bool enable) -> GraphicsPipelineBuilder & {
    depth_bounds_test_ = enable;
    return *this;
  }

  auto DepthBounds(float min_depth, float max_depth) -> GraphicsPipelineBuilder & {
    min_depth_bounds_ = min_depth;
    max_depth_bounds_ = max_depth;
    return *this;
  }

  auto StencilTest(bool enable) -> GraphicsPipelineBuilder & {
    stencil_test_ = enable;
    return *this;
  }

  auto StencilFront(VkStencilOpState state) -> GraphicsPipelineBuilder & {
    front_ = state;
    return *this;
  }

  auto StencilBack(VkStencilOpState state) -> GraphicsPipelineBuilder & {
    back_ = state;
    return *this;
  }

  // Default per-attachment blend: disabled, or SRC_ALPHA / ONE_MINUS_SRC_ALPHA.
  auto AlphaBlend(bool enable) -> GraphicsPipelineBuilder & {
    alpha_blend_ = enable;
    return *this;
  }

  // Optional explicit per-attachment blend states; overrides AlphaBlend.
  auto BlendAttachments(std::span<const VkPipelineColorBlendAttachmentState> attachments)
      -> GraphicsPipelineBuilder & {
    blend_attachments_.assign(attachments.begin(), attachments.end());
    return *this;
  }

  auto BlendConstants(std::array<float, 4> constants) -> GraphicsPipelineBuilder & {
    blend_constants_ = constants;
    return *this;
  }

  auto LogicOp(bool enable, VkLogicOp op = VK_LOGIC_OP_COPY) -> GraphicsPipelineBuilder & {
    logic_op_enable_ = enable;
    logic_op_ = op;
    return *this;
  }

  auto Flags(VkPipelineCreateFlags flags) -> GraphicsPipelineBuilder & {
    flags_ = flags;
    return *this;
  }

  auto VertexInput(std::span<const VkVertexInputBindingDescription> bindings,
                   std::span<const VkVertexInputAttributeDescription> attributes)
      -> GraphicsPipelineBuilder & {
    vertex_bindings_.assign(bindings.begin(), bindings.end());
    vertex_attributes_.assign(attributes.begin(), attributes.end());
    dynamic_vertex_input_ = false;
    return *this;
  }

  auto DynamicVertexInput() -> GraphicsPipelineBuilder & {
    vertex_bindings_.clear();
    vertex_attributes_.clear();
    dynamic_vertex_input_ = true;
    return *this;
  }

  auto DynamicState(VkDynamicState state) -> GraphicsPipelineBuilder & {
    if (state == VK_DYNAMIC_STATE_VERTEX_INPUT_EXT) {
      return DynamicVertexInput();
    }
    extra_dynamic_states_.push_back(state);
    return *this;
  }

  // Creates the pipeline on `context.Device()`. For DynamicVertexInput(),
  // returns VK_ERROR_FEATURE_NOT_PRESENT when
  // context.VertexInputDynamicStateSupported() is false. On failure `pipeline`
  // is reset to an empty handle.
  auto Build(const Context &context, GraphicsPipeline &pipeline,
             VkPipelineCache cache = VK_NULL_HANDLE) const -> VkResult;

 private:
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  std::vector<ShaderStage> stages_;
  std::vector<VkFormat> color_formats_;
  VkFormat depth_format_ = VK_FORMAT_UNDEFINED;
  VkFormat stencil_format_ = VK_FORMAT_UNDEFINED;
  VkSampleCountFlagBits samples_ = VK_SAMPLE_COUNT_1_BIT;
  VkPrimitiveTopology topology_ = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  bool primitive_restart_ = false;
  VkPolygonMode polygon_mode_ = VK_POLYGON_MODE_FILL;
  VkCullModeFlags cull_mode_ = VK_CULL_MODE_NONE;
  VkFrontFace front_face_ = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  bool depth_test_ = false;
  bool depth_write_ = false;
  VkCompareOp depth_op_ = VK_COMPARE_OP_LESS;
  bool depth_bounds_test_ = false;
  float min_depth_bounds_ = 0.0F;
  float max_depth_bounds_ = 1.0F;
  bool stencil_test_ = false;
  VkStencilOpState front_{};
  VkStencilOpState back_{};
  bool alpha_blend_ = false;
  std::vector<VkPipelineColorBlendAttachmentState> blend_attachments_;
  std::array<float, 4> blend_constants_{0.0F, 0.0F, 0.0F, 0.0F};
  bool logic_op_enable_ = false;
  VkLogicOp logic_op_ = VK_LOGIC_OP_COPY;
  VkPipelineCreateFlags flags_ = 0;
  bool dynamic_vertex_input_ = false;
  std::vector<VkVertexInputBindingDescription> vertex_bindings_;
  std::vector<VkVertexInputAttributeDescription> vertex_attributes_;
  std::vector<VkDynamicState> extra_dynamic_states_;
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
  // Tries `identifier` first when non-empty and
  // Context::ShaderModuleIdentifierSupported(), then falls back to `spirv` when
  // the driver reports VK_PIPELINE_COMPILE_REQUIRED.
  auto Init(const Context &context, VkPipelineLayout layout, std::span<const std::uint32_t> spirv,
            ShaderModuleIdentifier identifier, const char *entry_point = "main",
            const VkSpecializationInfo *specialization = nullptr,
            VkPipelineCache cache = VK_NULL_HANDLE, VkPipelineCreateFlags flags = 0) -> VkResult;
  void Reset();

  [[nodiscard]]
  auto Handle() const -> VkPipeline {
    return pipeline_;
  }

  [[nodiscard]]
  explicit operator bool() const noexcept {
    return pipeline_ != VK_NULL_HANDLE;
  }

  [[nodiscard]]
  auto Layout() const -> VkPipelineLayout {
    return layout_;
  }

 private:
  auto InitImpl(VkDevice device, VkPipelineLayout layout, std::span<const std::uint32_t> spirv,
                ShaderModuleIdentifier identifier, bool try_identifier, const char *entry_point,
                const VkSpecializationInfo *specialization, VkPipelineCache cache,
                VkPipelineCreateFlags flags) -> VkResult;

  VkDevice device_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;  // non-owning, shared with sibling pipelines
};

}  // namespace vkw

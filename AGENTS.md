# AGENTS.md

本文件记录 vkwrap 的详细设计、API 行为、目录/文件分工与开发备注，供参与开发的
agent 与维护者参考；面向使用者的快速开始、依赖与构建见 [README.md](README.md)。

## 特性

### 固定 Vulkan 1.4

`Instance` / `Device` 强制要求 Vulkan 1.4 loader / 设备，并校验、启用 Vulkan 1.4 必需的核心特性；此外 `Device` 强制要求设备扩展 `VK_EXT_load_store_op_none`（缺失该扩展的物理设备会被拒绝，渲染图的目标附件 `VK_ATTACHMENT_STORE_OP_NONE` 依赖它）：

- 动态渲染（`dynamicRendering`，无 `VkRenderPass` / `VkFramebuffer`）
- `synchronization2`（`vkCmdPipelineBarrier2` / `vkQueueSubmit2`）
- 时间线信号量（`timelineSemaphore`）— `FrameSync` 用单条单调递增时间线做帧节流
- 缓冲区设备地址（`bufferDeviceAddress`）+ `scalarBlockLayout`
- `maintenance4` / `maintenance5` / `maintenance6`：
  - 64 位 `VkBufferUsageFlags2`（经 `VkBufferUsageFlags2CreateInfo`）
  - `vkCmdBindIndexBuffer2`
  - 管线创建时将 `VkShaderModuleCreateInfo` 直接链入
    `VkPipelineShaderStageCreateInfo::pNext`，不再创建 `VkShaderModule` 中间对象
- `pushDescriptor`（Vulkan 1.4 核心化的 push descriptors，无需 descriptor pool）

可选能力在设备支持时查询并自动启用，不作为设备选择硬条件：

- 描述符索引（`descriptorIndexing` 及 bindless 相关位）：`DescriptorSetLayout` 仍支持
  `binding_flags` 透传；legacy 设备缺少对应位时需由使用方自行避免使用这些特性
- `shaderDrawParameters`
- `VK_EXT_vertex_input_dynamic_state`：设备支持时自动启用并可通过
  `Device::VertexInputDynamicStateSupported()` 查询；`GraphicsPipelineBuilder`
  默认使用静态 `pVertexInputState`（不需要该扩展），只有显式调用
  `DynamicVertexInput()` 时才要求它，并在绘制前通过 `CmdSetVertexInput` /
  `vkCmdSetVertexInputEXT` 动态绑定完整顶点输入状态
- `VK_EXT_host_image_copy`（Vulkan 1.4 核心特性 `hostImageCopy`，可选加速）：
  - `Allocator::CreateImage` 在设备支持且图像符合条件时自动追加
    `VK_IMAGE_USAGE_HOST_TRANSFER_BIT`（`Image::Usage()` 返回最终生效的 usage）；
  - `UploadImageData` 优先使用 `vkTransitionImageLayout` + `vkCopyMemoryToImage`
    直接从主机内存上传到图像，**无需 staging buffer 和队列提交**；
  - 不满足条件（格式不支持、usage 含 storage/attachment、加入 `HOST_TRANSFER`
    会丢失设备本地 VRAM heap、目标 layout 不受支持等）时自动回退到
    staging buffer + `vkCmdCopyBufferToImage` 路径；
  - host copy 路径不与 GPU 同步，只适用于新创建图像的首次上传；对可能仍在
    GPU 使用的图像请传 `allow_host_copy = false` 强制走同步的 staging 路径
- `VK_EXT_shader_module_identifier`：设备支持时自动启用，可通过
  `Device::ShaderModuleIdentifierSupported()` 与 `ShaderModuleIdentifierAlgorithmUUID()`
  查询；`GetShaderModuleIdentifier(device, spirv)` 在不创建 `VkShaderModule` 的前提下返回短标识符
  （不支持时为空）。`ShaderStage::identifier` 或 `ComputePipeline::Init(context, ..., identifier)`
  会先用标识符探测驱动缓存，若返回 `VK_PIPELINE_COMPILE_REQUIRED` 则自动回退完整 SPIR-V 创建。
- 任意额外扩展可通过 `DeviceCreateInfo::device_extensions` 与
  `extra_features`（pNext 特性链）按需开启

### 图形管线构建（GraphicsPipelineBuilder）

`GraphicsPipeline` 只作为 RAII 句柄，唯一创建入口是 `GraphicsPipelineBuilder`：

- viewport / scissor 始终动态（`CmdSetViewportScissor` 可直接设置单个 viewport/scissor，
  或使用 `CmdSetViewport` / `CmdSetScissor`、`CmdSetViewportWithCount` /
  `CmdSetScissorWithCount` 传入 `std::span`）；其余状态由 builder 方法静态烘焙
  （blend attachment、blend constants、stencil、depth bounds、logic op 等）。
- 顶点输入二选一：
  - 默认：空静态 `pVertexInputState`；
  - `VertexInput(bindings, attributes)`：静态 `pVertexInputState`，`CmdBindVertexBuffer`
    绑定缓冲即可，不依赖任何扩展；
  - `DynamicVertexInput()`：启用 `VK_DYNAMIC_STATE_VERTEX_INPUT_EXT`，绘制前调用
    `CmdSetVertexInput`（基于 `VkVertexInputBindingDescription2EXT`，含 `divisor`）。
- `DynamicState(VkDynamicState)` 是额外动态状态的通用入口：
  - Vulkan 1.3+ 已并入核心的 extended dynamic state 1 和 EDS2 core 子集
    （`VK_DYNAMIC_STATE_CULL_MODE`、`DEPTH_TEST_ENABLE`、`PRIMITIVE_TOPOLOGY`、
    `RASTERIZER_DISCARD_ENABLE`、`DEPTH_BIAS_ENABLE`、`PRIMITIVE_RESTART_ENABLE`、
    `VIEWPORT_WITH_COUNT` / `SCISSOR_WITH_COUNT` 等）无需扩展/feature，绘制前
    通过 `Commands.hpp` 的 `CmdSet*` 封装设置（如 `CmdSetCullMode`、
    `CmdSetDepthTestEnable`，布尔/数组参数使用 `bool` / `std::span`）；
  - EDS2 可选状态（`LOGIC_OP` / `PATCH_CONTROL_POINTS`）与 EDS3 状态不内建封装：
    通过 `device_extensions` + `extra_features` 显式开启扩展/feature 后，在 builder 中
    用 `DynamicState(token)` 加入 token，并直接调用对应的 `vkCmdSet*EXT`。
- 动态顶点输入但设备不支持时，`Build()` 返回 `VK_ERROR_FEATURE_NOT_PRESENT`；
  失败时输出管线为空句柄。
- `ComputePipeline` 仍使用简单 `Init(...)`，不需要 builder。

### SPIR-V 反射与布局生成（SpirvReflection）

`SpirvReflection` 使用 Vulkan SDK 的 SPIRV-Reflect 解析一个或多个着色器入口点，并按 `(set, binding)` 合并资源：

- `AddStage(stage, spirv, entry_point = "main")`：解析 SPIR-V，校验入口点执行模型与 `stage`
  一致；跨阶段相同绑定合并 `stageFlags`，类型冲突会返回 `false`，数组数量取最大值
  （运行期数组的 `descriptor_count == 0`）。失败时反射状态保持不变。
- `Bindings()` / `DescriptorSetCount()` / `DescriptorSetBindings(set)`：查询合并后的绑定、
  集合数量及生成的 `VkDescriptorSetLayoutBinding`（包含空集合空洞）。
- `PushConstantRanges()`：按阶段合并 push constant 块生成 `VkPushConstantRange`；同一阶段
  保持单个范围，跨阶段相同/重叠范围合并 `stageFlags`，生成范围按 16 字节块对齐以兼容
  压入带尾部填充的 C++ 结构体。
- 布局生成：`InitDescriptorSetLayout(...)`、`InitDescriptorSetLayouts(device, out, flags)`
  （可传 `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT` 等）以及
  `InitPipelineLayout(device, set_layouts, out)`；运行期描述符数组需通过
  `DescriptorSetBindings` 手动补全显式 `descriptorCount` 后创建布局。
- 校验：`ValidateDescriptorSetBindings(set, bindings)`、`ValidatePushConstantRanges(ranges)`
  与 `Validate(set_layouts, ranges / pipeline_layout)`；检查缺失绑定、类型/数量/stageFlags
  不匹配以及 push constant 区间覆盖和重复 stage 范围，校验失败返回
  `false`；布局中多余的绑定或有效范围允许存在。
- 顶点输入：`VertexInputs()` 返回按 location 排序的非内建顶点输入；`VertexInputBindings()` /
  `VertexInputAttributes()` 生成紧凑单 binding（binding 0）布局（偏移按格式大小顺序累加）；
  `ValidateVertexInput(bindings, attributes)` 校验所有反射 location/format 存在、binding
  有效且属性区间不超过 stride。
- 特化常量：`SpecializationConstants()` / `SpecializationConstants(stage)` 返回常量 ID、
  类型（`bool/int/uint/float`）、字节大小、名称、所属 stage 和默认值指针；
  `ValidateSpecialization(stage, info / entries+data)` 校验 map entry ID 属于该 stage、
  无重复、大小匹配且 data 区间不越界；空指针/空 entry 视为使用默认值通过。

```cpp
vkw::SpirvReflection reflection;
reflection.AddStage(VK_SHADER_STAGE_VERTEX_BIT, vert_spirv);
reflection.AddStage(VK_SHADER_STAGE_FRAGMENT_BIT, frag_spirv);
std::vector<vkw::DescriptorSetLayout> set_layouts;
reflection.InitDescriptorSetLayouts(device, set_layouts,
                                    VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT);
vkw::PipelineLayout layout;
reflection.InitPipelineLayout(device, set_layouts, layout);
if (!reflection.Validate(set_layouts, layout)) return 1;
```

### 队列选择与跨队列协作

- `Instance` 与 `Device` 分离：`Instance` 持有 `VkInstance` / `VolkInstanceTable` / debug
  messenger，`Device` 持有 `VkDevice` / `VolkDeviceTable` / queues，每个设备有独立的
  volk 函数表，支持多个 `Device`（以及多个 `Instance`）并存；`Device::operator->()` 可直接
  访问该设备的 `vk*` 函数指针。
- `Device` 支持两阶段初始化：
  1. `SelectPhysicalDevice(instance, create_info)`：选择物理设备并查询扩展 / 特性 / 队列族；
  2. `QueueFamilies()`：查询 `QueueFamilyInfo`（flags、queue_count、
     timestamp_valid_bits、min_image_transfer_granularity）；
  3. 用户自行构造 `QueueSelection` 列表（同一 family 可出现多次，队列数按 family
     聚合校验），调用 `InitDevice(selections)` 创建逻辑设备；
  4. `Queue(selection_index, queue_index = 0)` 取对应已解析队列。
  一键 `Device::Init(instance, info)` 仍保留，内部自动按 `DeviceCreateInfo::queues` 选择队列。
- `BufferDesc` 增加 `sharing_mode` 与 `queue_families`，跨 queue family 的
  buffer 可用 `VK_SHARING_MODE_CONCURRENT` 在多队列间共享。

### 简洁的同步与渲染约定

- 渲染 / 离屏颜色图像统一使用 `VK_IMAGE_LAYOUT_GENERAL` 约定（`CmdInitImageGeneral`），
  只有 swapchain 图像在 acquire 后与 present 前做布局转换；需要深度测试的深度附件使用
  `VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL`（在部分驱动上 `GENERAL` 深度清除不可靠）。
- `Swapchain` 采用 vk_minimal_latest 的同步模型：
  - 每个 swapchain 图像持有自己的二进制 `present` 信号量（acquire 可能乱序返回图像）；
  - 每个 in-flight 槽位持有自己的二进制 `acquire` 信号量；
  - 图像数（默认 3）与 frames-in-flight（默认 2）解耦。
- `FrameSync` 管理一条时间线信号量：`BeginFrame(slot)` 等待该槽位上次提交完成并返回
  下一次要 signal 的单调值，`Submit(...)` 自动把时间线信号附加到 `vkQueueSubmit2` 的
  signal 列表里。

### 错误处理与返回值

- **不使用 `std::expected` / `absl::Status`**：可失败操作直接返回 `VkResult`，
  资源工厂直接返回 RAII 对象（失败时为空句柄，`Handle() == VK_NULL_HANDLE`），
  查询函数直接返回句柄 / 值。
- **自定义断言 `VKW_ASSERT(condition)`**（`vkw/Assert.hpp`）：用于保护明显不应
  失败的编程前提与内部不变量（未初始化句柄、非法参数、不可能到达的状态等）。
  Debug 构建生效，失败时打印条件、文件与行号到 stderr 并 `std::abort()`；
  定义 `NDEBUG`（Release）时为空操作，不评估条件表达式。
- Vulkan 调用按返回码语义处理：`vkEnumerate*`、`vkGetPhysicalDeviceSurface*`、
  `vkGetSwapchainImagesKHR` 等查询，以及 `vkCreateDescriptorSetLayout`、
  `vkCreatePipelineLayout`、`vkCreateImageView`、`vkCreateSampler`、`vkCreateSemaphore`、
  `vkCreateFence`、`vkCreateCommandPool`、`vkAllocateCommandBuffers`、
  `vkBeginCommandBuffer` / `vkEndCommandBuffer` 等合法使用下只可能返回 OOM /
  `VK_ERROR_UNKNOWN` / validation 错误的调用，直接 `VKW_ASSERT(result == VK_SUCCESS)`；
  真正可能由运行环境、资源或着色器导致的失败（instance/device/swapchain 创建、
  acquire/present、queue submit/wait、管线编译、VMA 分配、host image copy、模型加载等）
  仍通过 `VkResult` / 空句柄 / 布尔返回值返回。
- `ReportError` 只在内部封装了多个 Vulkan 调用、需要区分具体哪个调用失败的复合函数中使用
  （如 `Instance::Init`、`Device` 选择/初始化、`Swapchain::InitResources`、宿主 copy 上传、
  `BindlessResources::Init`、`ImmediateSubmit`、`FrameLoop` 帧操作等）；单次 Vulkan 调用封装、
  参数/特性校验和纯 CPU 逻辑（如 `SpirvReflection`）不调用 `ReportError`，只返回
  `VkResult` / 空句柄 / `false`。
- 框架内的报错通过 `vkw::detail::ReportError(...)` / `ReportWarning(...)` 格式化后只走
  诊断回调（`InstanceCreateInfo::diagnostic_sink`，存在实例上，有上下文时直接在该实例上
  调回调），不再调用 `vkSubmitDebugUtilsMessageEXT`、也没有 stderr 回退；未注册回调的
  实例消息直接丢弃。验证层消息仍经 `Instance` 注册的 debug messenger 回调转发到同一
  sink。公开头文件不提供日志 / 报错函数，只暴露 `DiagnosticSink` 作为应用接收诊断的
  出口；`SubmitDebugMessage` 与 `ReportError` / `ReportWarning`（`Instance` / `Device`
  上下文重载）全部位于 `src/Internal/DebugUtils.hpp`（`vkw::detail`），仅框架内部使用。
  框架本身不包含独立的日志模块 / 头文件。
- Debug 构建默认开启 `VK_LAYER_KHRONOS_validation` 与
  `VK_EXT_layer_settings` 配置；`VK_EXT_debug_utils` 可用时始终创建 messenger，
  验证消息与框架上报错误都汇入实例的诊断回调。
- `ReportError` 内部使用 `std::format`；`VkResultName` 使用 SDK 的
  `vulkan/vk_enum_string_helper.h`（`string_VkResult`），不手写枚举名表。

### Render Graph（RenderGraph）

`RenderGraph` 是 RPS 风格的图编译器 + sync2 录制器（仅 Vulkan，不提供 DSL）：

- 资源：`ImportImage/Buffer`（persistent，跨帧状态）、`ImportFrameImage/Buffer`、`CreateImage/Buffer`（瞬态，按描述符签名池化）；支持 mip/layer 子资源范围、usage 自动推断；depth+stencil 组合格式按 aspect 独立跟踪布局与 barrier（`SubresourceRange::Aspect()` / `ImageAccess::WithAspect()`）；`SubresourceRange::aspect` 为 0 时使用图片自身 aspect。
- 访问声明：保留原始 sync2 `stage/access/layout` 入口，另外提供 `vkw::image_access::*` / `vkw::buffer_access::*` 语义 helper（如 `SampledRead()`、`StorageReadWrite()`、`UniformRead()`）作为合法组合的便捷构造。
- 目标附件 `store_op` 可直接使用 `VK_ATTACHMENT_STORE_OP_NONE`：`Device` 强制要求并启用 `VK_EXT_load_store_op_none`，缺失该扩展的物理设备会被 `SelectPhysicalDevice()` 拒绝。
- 资源描述与视图：`RenderImageDesc` 支持 `image_type`（1D/2D/3D）、`depth`、`flags` 与 `view_formats`（自动推断 `MUTABLE_FORMAT` / `CUBE_COMPATIBLE` 等 create flags，并为瞬态图像链入 `VkImageFormatListCreateInfo`）；`ImageAccess::view`（`ImageViewDesc`：格式/视图类型/组件映射，范围取 access range）与 `BufferAccess::view`（`BufferViewDesc`：格式/偏移/范围）声明 per-access 视图，由 `Record` 按帧创建/缓存并延迟到帧完成后销毁，pass 回调通过 `PassContext::ImageView()` / `PassContext::BufferView()` 获取；`Allocator` 新增 `BufferView` RAII 与 `CreateBufferView()`。
- 帧生命周期：`BeginFrame()` 假设上一帧已完成；`BeginFrame(completed_frame_index)` 传入已完成的 `FrameIndex()`，未完成帧用过的瞬态池条目不会被复用；`FrameIndex()` 查询当前帧号。
- Pass：`AddPass(name, setup)` 声明 `Read/Write/ReadWrite`（原始 sync2 stage/access/layout）、`After()`、`SideEffect()`；编译做 DAG、DCE、保序/关键路径调度、子资源状态机与 barrier 合并；`ReleaseImage()` / `SetFinalLayout()` 生成帧末布局转换。
- 图托管渲染作用域：`PassBuilder::ColorTarget()` / `DepthStencilTarget()` 同时登记写访问并生成 `VkRenderingInfo`（loadOp/storeOp/clear/resolve），`Record` 自动 `vkCmdBeginRendering/EndRendering`、设置 viewport/scissor（`CustomViewportScissor()`、`CustomRendering()` 可关闭）；支持 `RenderArea()`；`PassPlan::auto_rendering` 反映是否托管。
- 内置节点：`AddClearColorPass`、`AddClearDepthStencilPass`、`AddCopyImagePass`、`AddCopyBufferPass`、`AddCopyImageToBufferPass`、`AddCopyBufferToImagePass`、`AddResolveImagePass`（自动声明 transfer 访问与 barrier）。
- 诊断：`Plan()` 提供结构化数据（每 pass 的 `AccessPlan`、资源元数据/有效 usage、`dependencies` 数据/顺序依赖边、barrier、`(auto-render)` 标记）；`Dump()` 文本计划；`DumpDot()` 输出 Graphviz DOT（资源/Pass 节点、R/W 访问边、DAG 依赖边和 Release 节点）；`LastError()`。
- 显存 aliasing（opt-in）：`CompileOptions::enable_memory_aliasing` 开启后，Record 对瞬态资源按 `(size, alignment, memoryTypeBits)` 与生命周期做贪心堆内放置，生命周期不重叠且内存区间重叠的资源共享同一 `vkw::MemoryBlock`（`Allocator::Query*MemoryRequirements` / `AllocateMemoryBlock` / `CreateImageOnMemory` / `CreateBufferOnMemory`，图像自动加 `VK_IMAGE_CREATE_ALIAS_BIT`）；首次使用新别名资源前插入全局 `VkMemoryBarrier2` 等待旧别名资源的最后访问，资源按帧创建并延迟到完成帧后释放；`ResourcePlan::memory_size / memory_offset / memory_aliased` 在 Record 后填充。默认关闭，关闭时仍走跨帧描述符池化路径。
- 命令批处理与队列规划：`PassBuilder::Queue(index)` 指定队列槽（默认 0）；`Compile` 将调度顺序中相邻同队列 pass 分组为 `GraphPlan::batches`（`BatchPlan`：`queue_index`、`first_pass`、`pass_count`、`wait_batches` 跨队列依赖，开启 aliasing 时强制链式等待）；`Record` 仍把全部 pass 按调度顺序录进单个 command buffer，`RecordBatches` 按 `batches` 把每个 batch 录进独立 command buffer（release barrier 写入最后一个 batch）。跨队列 semaphore 等待/信号、队列族所有权转移与实际提交由调用方负责。
- CPU 优化：`Compile` 会缓存上一次成功的图拓扑快照（资源描述/初始布局/句柄槽位、pass 声明与访问、release 声明、编译选项）；后续帧若结构不变（回调可变化、帧资源句柄可变化），跳过资源/pass 校验、DAG、DCE、调度、usage 推断与 batch 规划，只重跑 barrier 规划（`ComputeBarriers`）并复用 `compiled_passes_` 骨架。`GraphPlan` 改为 `Plan()/Dump()/DumpDot()` 时按需构建（懒诊断），普通 `Record` 路径不生成 Plan 字符串/结构；frame 资源按创建逆序释放以保证相同声明顺序下复用同一批槽位索引；`PassRecord` 内部向量容量跨帧复用；`AddPass` 模板重载内联调用 setup（无 `std::function` 分配），`PassBuilder::Record` 使用 192 字节内联存储的通用 move-only `detail::SmallFunction<void(PassContext&)>`（定义于 `include/vkw/detail/SmallFunction.hpp`，超出容量才堆分配）；`ResourceSlot` 复用 `state` 向量容量；屏障合并分组、Record 的附件数组、`EmitBarriers`/`ComputeBarriers` 的临时数组全部使用可复用 scratch；稳态帧声明 + `Compile`（不含 Record）的堆分配次数降为 0。

## 依赖（详细）

- Vulkan SDK 1.4（`VULKAN_SDK` 环境变量；核心库使用其头文件以及其中的
  Volk、VMA 与 SPIRV-Reflect）：
  - Volk：`$VULKAN_SDK/Include/Volk/volk.h` 与 `volk.c`（动态加载 Vulkan 入口点）
  - VMA：`$VULKAN_SDK/Include/vma/vk_mem_alloc.h`（`src/VmaImpl.cpp` 编译实现）
  - SPIRV-Reflect：`$VULKAN_SDK/Source/SPIRV-Reflect/spirv_reflect.h` 与
    `spirv_reflect.c`（编译为静态库 `vkwrap_spirv_reflect`，供 `SpirvReflection` 使用）
  - CMake 会检查上述路径，可在配置时用 `VKWRAP_VOLK_INCLUDE_DIR` /
    `VKWRAP_VMA_INCLUDE_DIR` / `VKWRAP_SPIRV_REFLECT_DIR` 覆盖；找不到即报错
- `glslangValidator`（仅当 `VKWRAP_BUILD_TESTS` 或 `VKWRAP_BUILD_EXAMPLES`
  开启时需要，供测试/示例在配置后编译或嵌入 GLSL 着色器）
- 示例专用第三方源码由 git submodule 管理（`.gitmodules` 中设置 `update = none`，
  默认不拉取；仅在 `VKWRAP_BUILD_EXAMPLES=ON` 时要求存在）：
  - `third_party/cgltf`（glTF/GLB 解析）
  - `third_party/stb`（`stb_image.h` 纹理解码）
  - `third_party/glm`（OpenGL Mathematics，header-only 数学库；
    `examples/CMakeLists.txt` 暴露 `vkw::examples_glm` 并定义
    `GLM_FORCE_DEPTH_ZERO_TO_ONE` 以匹配 Vulkan 深度范围）
- 无 Abseil、无独立日志模块、无窗口系统依赖（窗口/表面由使用方提供）

## 作为其他项目的依赖（细节）

不提供 `install()` / `find_package(vkwrap)`；把 vkwrap 作为库依赖时只需源码树接入，
不需要 `glslangValidator` 或示例 submodule：

- 必需环境只有 Vulkan SDK 1.4 的头文件与 Volk / VMA / SPIRV-Reflect 源码
  （`VULKAN_SDK` 环境变量，或配置期用 `VKWRAP_VOLK_INCLUDE_DIR` /
  `VKWRAP_VMA_INCLUDE_DIR` / `VKWRAP_SPIRV_REFLECT_DIR` 覆盖）
- `VKWRAP_BUILD_TESTS` / `VKWRAP_BUILD_EXAMPLES` 默认等于
  `PROJECT_IS_TOP_LEVEL`：作为 add_subdirectory / FetchContent 子工程时默认 OFF，
  在仓库顶层构建时默认 ON
- 链接 `vkw::vkwrap` 即可，它会传递 C++23、头文件路径、`VK_NO_PROTOTYPES`
  （Windows 下还包括 `VK_USE_PLATFORM_WIN32_KHR`）、VMA 头路径以及 volk /
  SPIRV-Reflect 的链接依赖
- 公共头文件需要 C++23；当前工具链策略为 Clang（MSVC ABI）。库内部不依赖
  exceptions / RTTI，也不会向消费方强制 `-fno-exceptions` / `-fno-rtti`，
  是否启用由上层工程自己的编译选项决定
- CMake 命令示例：

```cmake
add_subdirectory(third_party/vkwrap)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE vkw::vkwrap)
```

使用 FetchContent 时同样直接 `FetchContent_MakeAvailable(vkwrap)` 后链接
`vkw::vkwrap`。`ctest` 中的 `vkw_consumer_subproject` 会用独立的
`add_subdirectory` 消费者工程验证上述默认行为和依赖传递。

## 目录结构

```
include/vkw/
  Assert.hpp        VKW_ASSERT 自定义断言宏
  Common.hpp        VkResultName
  DebugUtils.hpp    SetObjectName、命令标签（ScopedCmdLabel）、DiagnosticSink
  Instance.hpp      Instance：VkInstance / VolkInstanceTable / debug messenger / 物理设备枚举
  Device.hpp        Device：VkDevice / VolkDeviceTable / queues / 物理设备选择与特性
  Enumerate.hpp     两阶段 vector 枚举模板 EnumerateVector(out, fn, prefix_args...)
  Allocator.hpp     Allocator、Buffer、Image、ImageView、Sampler、
                    UploadBuffer、UploadImageData、MipLevelCount、GenerateMipmaps
  Commands.hpp      CommandPool、ImmediateSubmit、Sync2 屏障、动态渲染、
                    viewport/scissor、动态顶点输入、push constants / push descriptors
  Enum.hpp          VK_PIPELINE_STAGE_2_* / VK_ACCESS_2_* 常量别名
                    （vkw::stage / vkw::access）
  Descriptors.hpp   DescriptorSetLayout（支持 binding flags 自动链接）
  Pipeline.hpp      PipelineLayout、GraphicsPipeline、GraphicsPipelineBuilder、
                    ComputePipeline
  Reflection.hpp    SpirvReflection：SPIRV-Reflect 解析、binding/pipeline layout
                    生成与布局校验
  Swapchain.hpp     Swapchain（images / frames-in-flight 解耦）
  FrameSync.hpp     FrameSync（时间线信号量帧同步）
src/                对应实现 + DebugUtils.cpp、VmaImpl.cpp；
  Internal/         框架内部头文件（不对外暴露，如 Internal/DebugUtils.hpp）
tests/              vkw_tests：计算（BDA+push constants）、离屏图形
                    （动态渲染 + push descriptors + 静态/动态顶点输入 + 纹理采样）、
                    FrameSync、Device 两阶段队列选择、多设备并存、SPIR-V 反射布局/顶点输入/
                    特化常量生成与校验、mipmap 生成
examples/
  common/           Win32Window（窗口类注册、创建、消息循环、ESC 关闭、鼠标输入捕获）+
                    CreateWin32Surface；Scene / GpuScene（cgltf 解析 glTF、
                    stb_image 解码纹理、GPU 顶点/索引/纹理上传，公共数据结构
                    使用 glm::vec3 / glm::vec4 / glm::mat4）；FpsCamera（默认自由视角：
                    按住鼠标拖动看向、WASD 移动、Q/E 上下、滚轮前后）与 ArcballCamera
                    （轨道相机：左键拖动旋转、右键/中键平移、滚轮缩放）；
                    Screenshot（通过 VK_LAYER_LUNARG_screenshot 抓帧），供示例复用
  queue_coop/       vkw_queue_coop：transfer + compute 队列协同（两阶段选队列、
                    跨队列信号量同步、可自动回退同队列）
  triangle_win32/   vkw_triangle：复用 common/Win32Window + swapchain + 三角形，
                    支持 --frames N、--screenshot frames
  gltf_renderer/    vkw_gltf_renderer：从 ErfanMo77/gltf-research-scenes 按需下载
                    的 glTF 场景（默认 vintage-car），用全局 bindless 描述符集 +
                    深度缓冲 deferred 管线（Shadow/GBuffer/Lighting）渲染，
                    默认 FPS 相机（--camera orbit 可切回 Arcball 轨道相机）、
                    --scene classroom|vintage-car|coffee-maker、--frames N、
                    --model path、--screenshot frames
cmake/              ShaderCompiler.cmake（GLSL -> SPIR-V / 嵌入头文件）
third_party/        示例专用 git submodule：cgltf、stb（stb_image）、glm
```

## 构建、示例与运行细节

```powershell
# 仅核心库 / 测试：不需要初始化任何第三方 submodule
# （例如在 win-clang-base 配置中把 VKWRAP_BUILD_EXAMPLES 设为 OFF）

# 需要示例时首次初始化示例专用 submodule（默认源里不会自动拉取）
git submodule update --init --recursive --checkout `
  third_party/cgltf third_party/stb third_party/glm

cmake --preset win-clang-debug
cmake --build build/win-clang-debug
ctest --preset win-clang-debug

# 或直接运行
.\build\win-clang-debug\tests\vkw_tests.exe
.\build\win-clang-debug\examples\vkw_triangle.exe --frames 60
.\build\win-clang-debug\examples\vkw_gltf_renderer.exe --frames 60
.\build\win-clang-debug\examples\vkw_gltf_renderer.exe --scene classroom --frames 60

# 使用 Vulkan SDK 的 VK_LAYER_LUNARG_screenshot 抓帧（帧号从 0 开始，输出 .ppm）
.\build\win-clang-debug\examples\vkw_gltf_renderer.exe --frames 3 `
  --screenshot 0 --screenshot-dir shots
```

glTF 渲染示例的场景模型不提交进仓库，配置阶段按 `VKW_GLTF_SCENES`
（默认只下载 `vintage-car`，约 26 MB）从上游 `ErfanMo77/gltf-research-scenes`
的固定 ref（默认标签 `v1.3.0`，见 `VKW_GLTF_RESEARCH_REF`）逐文件下载到构建目录
`gltf-scenes/`（镜像上游 `scenes/` 布局）；下载已存在则跳过，`VKW_DOWNLOAD_GLTF_SCENES=OFF`
可关闭下载并在文件缺失时于配置期报错。下载其它场景示例：

```powershell
cmake --preset win-clang-debug -DVKW_GLTF_SCENES="vintage-car;classroom;coffee-maker"
```

示例的抓帧参数（仅启用时才加载截图层，需要 Vulkan SDK 的 `VkLayer_screenshot.json`）：

- `--screenshot <frames>`：传给截图层的帧列表，例如 `0`、`1,3`、`0-4-2` 或 `all`；
- `--screenshot-dir <dir>`：输出目录，默认当前工作目录，不存在时自动创建；
- `--screenshot-format <format>`：截图层的色彩格式设置，默认使用 swapchain 色彩空间。

输出文件名为 `<dir>/<frame>.ppm`；它直接利用层在 `vkQueuePresentKHR` 阶段抓取交换链图像，
示例本身不再内置回读代码。

Release 构建：

```powershell
cmake --preset win-clang-release
cmake --build build/win-clang-release
```

工具链策略与 opengl-engine 一致：`clang++`（MSVC ABI）、C++23、
`-Wall -Wextra -Wpedantic`。库内部不依赖异常与 RTTI，但 CMake 不会强制添加
`-fno-exceptions` / `-fno-rtti`，是否启用由上层工程的编译选项决定。
不使用 C++ iostream / 流库（输出、示例与测试的文件读取使用 C stdio）。
框架不提供文件读取接口，SPIR-V 由使用方自行读入后传给管线创建接口。
需要 CMake ≥ 3.31、Ninja、Vulkan SDK 1.4。

## 最小用法示例（完整）


```cpp
#include <cstdint>
#include <vector>

#include "vkw/Allocator.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Device.hpp"
#include "vkw/Instance.hpp"
#include "vkw/Pipeline.hpp"

vkw::Instance inst;
if (inst.Init({.app_name = "app"}) != VK_SUCCESS) return 1;
vkw::Device dev;
if (dev.Init(inst, {}) != VK_SUCCESS) return 1;

vkw::Allocator allocator;
allocator.Init(dev);

// 设备本地缓冲 + 暂存上传（返回 Buffer，失败为空句柄）
vkw::Buffer buffer = vkw::UploadBuffer(
    dev, allocator,
    VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
    std::as_bytes(std::span(data)));

// 着色器与计算管线（SPIR-V 由使用方自行读入 std::vector<std::uint32_t>）
std::vector<std::uint32_t> spirv = /* read "shader.comp.spv" */;
vkw::PipelineLayout layout;
layout.Init(dev, {}, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(PushData));
vkw::ComputePipeline pipeline;
pipeline.Init(dev, layout.Handle(), spirv);

// 图形管线唯一入口：GraphicsPipelineBuilder（默认静态空顶点输入；可选静态或动态）
std::vector<std::uint32_t> vert_spirv = /* read "shader.vert.spv" */;
std::vector<std::uint32_t> frag_spirv = /* read "shader.frag.spv" */;
const std::array<VkFormat, 1> color_formats = {VK_FORMAT_R8G8B8A8_UNORM};
vkw::GraphicsPipeline graphics;
if ((vkw::GraphicsPipelineBuilder(layout.Handle(), vert_spirv, frag_spirv)
         .ColorFormats(color_formats)
         // .VertexInput(bindings, attributes)   // 静态 pVertexInputState
         // .DynamicVertexInput()                // 动态顶点输入（需设备支持）
         .Build(dev, graphics))
    != VK_SUCCESS) {
  return 1;
}

// 录制与提交
vkw::CommandPool pool;
pool.Init(dev, dev.GraphicsQueue().family_index);
const VkCommandBuffer cmd = pool.Allocate();
// ... dev->vkBeginCommandBuffer / vkw::CmdBindPipeline / vkw::CmdPushConstants /
//     vkw::CmdDispatch / dev->vkEndCommandBuffer ...
```

## 文件分工速览

| 模块 | 主要内容 |
| --- | --- |
| `Instance` / `Device` | `Instance` 持有 `VkInstance`、`VolkInstanceTable`、debug messenger、实例层/扩展/验证配置与物理设备枚举；`Device` 持有 `VkDevice`、`VolkDeviceTable`（每设备独立函数表，支持多 device 并存）、队列、物理设备选择与设备特性（host image copy、vertex input dynamic state、shader module identifier 等）；支持一键 `Init` 与两阶段 `SelectPhysicalDevice` → `QueueFamilies` → `InitDevice(selections)` → `Queue(index)` 显式队列选择；`Device::operator->()` / `Instance::operator->()` 直接调用对应对象的 `vk*` 函数指针；支持额外 `instance_layers`、`layer_settings`、`extra_features` 扩展特性链与队列命名。 |
| `Enumerate` | 两阶段 vector 枚举模板 `EnumerateVector(out, fn, prefix_args...)`：`fn` 为 volk 函数指针（全局函数或 `InstTable()` / `DevTable()` 成员），元素类型从 `std::vector<T> &out` 推导，自动查询 count、resize、填充并处理 `VK_INCOMPLETE`，兼容返回 `VkResult` 或 `void` 的枚举接口（如 queue family properties）。 |
| `Allocator` | VMA 初始化（BDA + maintenance4/5 flags）；`Buffer` / `Image` / `ImageView` / `Sampler` 为 move-only RAII；`Image` 记录 imageType / tiling / samples 元数据；`Buffer` 自动查询 BDA 并提供 `Write` / `Flush` / `Invalidate`；`BufferDesc` 支持共享模式 `sharing_mode` / `queue_families`；`CreateImage` 在可用/安全时为图像启用 `VK_IMAGE_USAGE_HOST_TRANSFER_BIT`；`UploadBuffer` 基于 `ImmediateSubmit`；`UploadImageData` 优先 host image copy，失败/不适用时回退 staging 路径；`MipLevelCount` 计算完整 mip 链层数，`GenerateMipmaps` 通过逐级 blit 生成 mip 并对全部层做最终布局转换。 |
| `Commands` | `CommandPool` RAII；`ImmediateSubmit`；`CreateVkSemaphore` / `CreateVkTimelineSemaphore` / `CreateVkFence`；`QueueSubmit2`（`std::span<const VkSubmit*Info>`，可直接传 `std::vector` / `std::array`，inline）；`MakeColorAttachment` / `MakeDepthAttachment`；`CmdBeginRendering` / `CmdEndRendering`；`CmdPipelineBarrier2` / `CmdMemoryBarrier` / `CmdBufferBarrier` / `CmdImageBarrier`；`CmdBindPipeline`、`CmdDraw` / `CmdDrawIndexed` / `CmdDispatch`、`CmdCopyBuffer` / `CmdCopyBufferToImage` / `CmdCopyImageToBuffer` / `CmdBlitImage`（数组参数用 `std::span`）；`CmdBindVertexBuffers` / `CmdBindVertexBuffers2`（`std::span`）、`CmdBindVertexBuffer` / `CmdBindVertexBuffer2`、`CmdBindIndexBuffer`；`CmdSetViewport` / `CmdSetScissor` / `CmdSetViewportWithCount` / `CmdSetScissorWithCount`（`std::span`）、`CmdSetViewportScissor`；动态状态 `CmdSet*` 封装（开关用 `bool`）；`CmdSetVertexInput` + `VertexInputBinding` / `VertexInputAttribute`；`CmdPushConstants`（类型化值或 `std::span<const std::byte>`）；`CmdPushDescriptors`。 |
| `Enum`（`vkw::stage` / `vkw::access`） | `vkw::stage::k...`：`VK_PIPELINE_STAGE_2_*` 的 `VkPipelineStageFlags2` 常量别名；`vkw::access::k...`：`VK_ACCESS_2_*` 的 `VkAccessFlags2` 常量别名，均可直接用 `|` 组合。 |
| `Pipeline` | `PipelineLayout`（保留 `PushConstantRanges()` 供校验）；`ShaderModuleIdentifier` 与 `GetShaderModuleIdentifier(device, spirv)`；`GraphicsPipeline`（RAII 句柄）与唯一创建入口 `GraphicsPipelineBuilder`（动态渲染 `VkPipelineRenderingCreateInfo`，viewport/scissor 始终动态，静态 `pVertexInputState` 或动态顶点输入可选，支持额外 `DynamicState(token)`、自定义 blend attachment、stencil、depth bounds；通过 maintenance5 内联 `VkShaderModuleCreateInfo`，不创建 `VkShaderModule`；`ShaderStage::identifier` 非空时先探测驱动缓存并在 `VK_PIPELINE_COMPILE_REQUIRED` 时回退 SPIR-V）；`ComputePipeline`（支持带 `ShaderModuleIdentifier` 的 `Init(device, ...)` 重载与自动回退）。 |
| `Reflection` | Vulkan SDK SPIRV-Reflect 封装 `SpirvReflection`：`AddStage` 合并多阶段绑定、push constant、顶点输入与特化常量；`Bindings` / `DescriptorSetBindings` / `PushConstantRanges` / `VertexInputs` / `SpecializationConstants` 查询；`InitDescriptorSetLayout(s)` / `InitPipelineLayout` 动态生成 descriptor/pipeline 布局，`VertexInputBindings` / `VertexInputAttributes` 生成紧凑顶点输入布局；`ValidateDescriptorSetBindings` / `ValidatePushConstantRanges` / `Validate` / `ValidateVertexInput` / `ValidateSpecialization` 校验绑定、push constant、顶点输入与特化常量。`DescriptorSetLayout` 保留 `Bindings()`、`PipelineLayout` 保留 `PushConstantRanges()` 供校验。 |
| `Swapchain` | 表面格式 / present mode 选择（vsync 优先 FIFO_RELAXED，无 vsync 优先 MAILBOX）；`AcquireNextImage` / `Present` / `Recreate`；`NeedRebuild`。 |
| `FrameSync` | 时间线信号量；`BeginFrame` / `Submit`（接收 waits/commands/signals spans，追加时间线信号）/ `Wait`；`SlotValue` 查询。 |
| `DebugUtils` | 任意句柄类型 `SetObjectName`；`ScopedCmdLabel`；公开 `DiagnosticSink` 诊断回调出口。`ReportError` / `ReportWarning` 与 `SubmitDebugMessage` 全部仅在 `src/Internal/DebugUtils.hpp`（`vkw::detail`），不对外提供日志函数。 |

## 备注

- `.clang-tidy` 沿用 opengl-engine 的检查集，仅把 `HeaderFilterRegex` 调整为本仓库目录并
  关闭了与 `#pragma once` 风格冲突的 `portability-avoid-pragma-once`。
  clang-tidy 23 的 `readability-trailing-comma` 对默认参数等场景存在误报，当前暂未强制
  通过 tidy；`clang-format` 已统一执行。
- Win32 示例共用 `examples/common/Win32Window`（窗口与消息循环封装）和
  `CreateWin32Surface`；后者接受 `const Instance&` 并从 `InstTable()` 调用
  `vkCreateWin32SurfaceKHR`（`vkwrap_volk` 在 Windows 下公开定义
  `VK_USE_PLATFORM_WIN32_KHR`，volk 会加载对应入口点）。
  `Win32Window::TakeMouseInput()` 返回上一帧以来累计的鼠标位移、滚轮步数与按键状态
  并清零累计值；按住鼠标键时自动捕获鼠标，释放全部按键后归还捕获。
- `gltf_renderer` 默认使用 `examples/common/FpsCamera`（位置 + yaw/pitch 自由视角，
  按住鼠标拖动转向，WASD/QE 移动，速度按场景包围半径缩放）；
  `--camera orbit` 切回 `ArcballCamera` 围绕包围盒中心观察：yaw/pitch 球面轨道、
  `Pan` 按距离和垂直 FOV 换算世界位移、`Zoom` 指数缩放并限制距离范围；两者的投影
  矩阵均直接适配 Vulkan 裁剪空间（Y 翻转、深度 `[0, 1]`）。
- 生成 mipmap 时，在 `Allocator::CreateImage` 中用 `MipLevelCount(width, height)`
  设置 `mipLevels`，并确保 `usage` 含 `VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
  VK_IMAGE_USAGE_TRANSFER_DST_BIT` 且为单采样；`UploadImageData` 上传 mip 0 后调用
  `GenerateMipmaps(device, image, initial_layout, final_layout, filter)` 逐级 blit
  生成其余层并把全部层转换到 `final_layout`。格式必须支持 blit 目标/源，`VK_FILTER_LINEAR`
  还要求线性过滤支持，否则返回 `VK_ERROR_FORMAT_NOT_SUPPORTED`。
- 示例的 glTF 场景管理在 `examples/common/Scene`：`Scene` 通过 cgltf 解析 glTF/GLB、
  加载外部缓冲区、展开节点层级/相机/材质，并通过 stb_image 将内嵌或外部纹理解码为
  RGBA8；`GpuScene` 负责上传顶点/索引缓冲、纹理与采样器并提供默认白色纹理。
- 示例通过 `vkw::examples_glm` 使用 `third_party/glm` submodule（`GLM_FORCE_DEPTH_ZERO_TO_ONE`）：
  场景顶点/材质/实例矩阵与 `gltf_renderer` 的相机、透视、lookAt 计算均使用 glm 类型；
  Vulkan NDC 与 OpenGL 的 Y 方向相反，透视矩阵在 `gltf_renderer` 中翻转 Y 分量。
- 示例抓帧走 `VK_LAYER_LUNARG_screenshot`：`examples/common/Screenshot` 把层名与
  `frames` / `dir` / `format` 设置填入 `InstanceCreateInfo::instance_layers` /
  `layer_settings`，由 `Instance` 通过 `VK_EXT_layer_settings` 链入 instance 创建，
  无需在示例内实现 GPU→CPU 回读或额外同步。
- Stage / access mask 使用 `vkw::stage` / `vkw::access` 下的
  `VkPipelineStageFlags2` / `VkAccessFlags2` 常量别名：例如
  `vkw::stage::kColorAttachmentOutput | vkw::stage::kTransfer`、
  `vkw::access::kColorAttachmentWrite | vkw::access::kTransferRead`，无需转换即可传给
  Vulkan 结构体或 barrier helper。

# vkwrap

一个独立的 **Vulkan 1.4 薄封装**（命名空间 `vkw`，静态库 target `vkw::vkwrap`）。
只保留一层紧贴 Vulkan 的现代 C++ 封装：不隐藏 Vulkan、不引入引擎级抽象，
并利用 Vulkan 1.4 特性消除传统样板代码。详细设计、API 行为、目录与开发约定见
[AGENTS.md](AGENTS.md)。

## 依赖

- Vulkan SDK 1.4，并设置 `VULKAN_SDK` 环境变量（核心库使用其中的头文件以及
  Volk、VMA、SPIRV-Reflect 源码；具体路径可用 `VKWRAP_*_DIR` 覆盖）
- CMake ≥ 3.31、Ninja、Clang（MSVC ABI，C++23）
- 构建测试/示例时额外需要 `glslangValidator` 和 third_party submodule
  （`cgltf`、`stb`、`glm`）；只链接核心库时不需要

## 构建与运行

```powershell
# 需要示例时初始化示例专用 submodule（只构建核心库/测试可跳过）
git submodule update --init --recursive --checkout `
  third_party/cgltf third_party/stb third_party/glm

cmake --preset win-clang-debug
cmake --build build/win-clang-debug
ctest --preset win-clang-debug
```

- 顶层构建默认 `VKWRAP_BUILD_TESTS=ON`、`VKWRAP_BUILD_EXAMPLES=ON`
- 只构建核心库可传 `-DVKWRAP_BUILD_EXAMPLES=OFF`
- 示例运行参数、glTF 场景下载、截图参数等细节见 [AGENTS.md](AGENTS.md)

## 作为其他项目的依赖

不提供 `install()` / `find_package(vkwrap)`；把源码树加入工程并链接 `vkw::vkwrap`
即可：

```cmake
add_subdirectory(third_party/vkwrap)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE vkw::vkwrap)
```

使用 FetchContent 时同样直接 `FetchContent_MakeAvailable(vkwrap)` 后链接
`vkw::vkwrap`。作为子工程时 `VKWRAP_BUILD_TESTS` / `VKWRAP_BUILD_EXAMPLES` 默认
OFF，不需要 `glslangValidator` 与示例 submodule；`vkw::vkwrap` 会传递 C++23、
头文件路径、`VK_NO_PROTOTYPES`（Windows 下还有 `VK_USE_PLATFORM_WIN32_KHR`）、
VMA 头路径与 volk / SPIRV-Reflect 链接依赖。库内部不依赖异常和 RTTI，也不强制
消费方设置 `-fno-exceptions` / `-fno-rtti`。

## 最小用法

```cpp
#include <span>

#include "vkw/Allocator.hpp"
#include "vkw/Commands.hpp"
#include "vkw/Device.hpp"
#include "vkw/Instance.hpp"
#include "vkw/Pipeline.hpp"

vkw::Instance instance;
if (instance.Init({.app_name = "app"}) != VK_SUCCESS) return 1;

vkw::Device device;
if (device.Init(instance, {}) != VK_SUCCESS) return 1;

vkw::Allocator allocator;
allocator.Init(device);

vkw::Buffer buffer = vkw::UploadBuffer(
    device, allocator,
    VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT,
    std::as_bytes(std::span(data)));

// 着色器与管线创建、SPIR-V 反射、完整示例见 AGENTS.md
```

## 文档

- [AGENTS.md](AGENTS.md)：详细特性、API 说明、目录结构、完整用法示例、文件分工与开发备注

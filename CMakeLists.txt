cmake_minimum_required(VERSION 3.31)
project(vkwrap VERSION 0.1.0 LANGUAGES C CXX)

# Toolchain policy mirrors opengl-engine: clang++ (MSVC ABI target), C++23,
# exceptions and RTTI disabled in first-party code.
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(WARNING "Expected clang++, got ${CMAKE_CXX_COMPILER_ID} (${CMAKE_CXX_COMPILER})")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(VKWRAP_BUILD_TESTS "Build vkwrap smoke tests" ON)
option(VKWRAP_BUILD_EXAMPLES "Build vkwrap examples" ON)
option(VKWRAP_WARNINGS_AS_ERRORS "Treat warnings as errors in first-party code" OFF)

# Vulkan 1.4 SDK provides headers, volk and VMA; example-only third-party
# repositories are managed as git submodules under third_party/.
if(NOT DEFINED ENV{VULKAN_SDK})
    message(FATAL_ERROR "VULKAN_SDK environment variable is not set.")
endif()
set(VKWRAP_VULKAN_INCLUDE_DIR "$ENV{VULKAN_SDK}/Include" CACHE PATH
    "Vulkan SDK include directory")
if(NOT EXISTS "${VKWRAP_VULKAN_INCLUDE_DIR}/vulkan/vulkan_core.h")
    message(FATAL_ERROR "vulkan_core.h not found under ${VKWRAP_VULKAN_INCLUDE_DIR}")
endif()
set(VKWRAP_VOLK_INCLUDE_DIR "$ENV{VULKAN_SDK}/Include/Volk" CACHE PATH
    "Vulkan SDK Volk directory (volk.h and volk.c)")
if(NOT EXISTS "${VKWRAP_VOLK_INCLUDE_DIR}/volk.h"
   OR NOT EXISTS "${VKWRAP_VOLK_INCLUDE_DIR}/volk.c")
    message(FATAL_ERROR
        "Vulkan SDK Volk sources (volk.h and volk.c) not found under ${VKWRAP_VOLK_INCLUDE_DIR}")
endif()
set(VKWRAP_VMA_INCLUDE_DIR "$ENV{VULKAN_SDK}/Include/vma" CACHE PATH
    "Vulkan SDK VMA include directory")
if(NOT EXISTS "${VKWRAP_VMA_INCLUDE_DIR}/vk_mem_alloc.h")
    message(FATAL_ERROR
        "Vulkan SDK VMA header (vk_mem_alloc.h) not found under ${VKWRAP_VMA_INCLUDE_DIR}")
endif()
set(VKWRAP_SPIRV_REFLECT_DIR "$ENV{VULKAN_SDK}/Source/SPIRV-Reflect" CACHE PATH
    "Vulkan SDK SPIRV-Reflect source directory")
if(NOT EXISTS "${VKWRAP_SPIRV_REFLECT_DIR}/spirv_reflect.h"
   OR NOT EXISTS "${VKWRAP_SPIRV_REFLECT_DIR}/spirv_reflect.c")
    message(FATAL_ERROR
        "Vulkan SDK SPIRV-Reflect sources (spirv_reflect.h and spirv_reflect.c) not found under ${VKWRAP_SPIRV_REFLECT_DIR}")
endif()

find_program(VKWRAP_GLSLANG_VALIDATOR glslangValidator
    HINTS "$ENV{VULKAN_SDK}/Bin"
    REQUIRED)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ShaderCompiler)

# --- Third-party ------------------------------------------------------------

add_library(vkwrap_vulkan_headers INTERFACE)
target_include_directories(vkwrap_vulkan_headers SYSTEM INTERFACE
    "${VKWRAP_VULKAN_INCLUDE_DIR}")

add_library(vkwrap_volk STATIC "${VKWRAP_VOLK_INCLUDE_DIR}/volk.c")
target_include_directories(vkwrap_volk SYSTEM PUBLIC "${VKWRAP_VOLK_INCLUDE_DIR}")
target_link_libraries(vkwrap_volk PUBLIC vkwrap_vulkan_headers)
target_compile_definitions(vkwrap_volk PUBLIC VK_NO_PROTOTYPES)
if(WIN32)
    # Makes vkCreateWin32SurfaceKHR available through volk on Windows.
    target_compile_definitions(vkwrap_volk PUBLIC VK_USE_PLATFORM_WIN32_KHR)
endif()
target_compile_options(vkwrap_volk PRIVATE -w)

add_library(vkwrap_spirv_reflect STATIC "${VKWRAP_SPIRV_REFLECT_DIR}/spirv_reflect.c")
target_include_directories(vkwrap_spirv_reflect SYSTEM PUBLIC "${VKWRAP_SPIRV_REFLECT_DIR}")
target_compile_options(vkwrap_spirv_reflect PRIVATE -w)

# --- vkwrap -----------------------------------------------------------------

function(vkwrap_apply_options target)
    target_compile_options(${target} PRIVATE
        -fno-exceptions
        -fno-rtti
        -Wall -Wextra -Wpedantic
        # Vulkan structs are routinely initialized with partial designated
        # initializers (zero-initialized pNext etc.); that is intentional.
        -Wno-missing-designated-field-initializers
        $<$<BOOL:${VKWRAP_WARNINGS_AS_ERRORS}>:-Werror>
    )
    if(WIN32)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    endif()
endfunction()

add_library(vkwrap STATIC
    src/Common.cpp
    src/DebugUtils.cpp
    src/Instance.cpp
    src/Device.cpp
    src/Allocator.cpp
    src/Commands.cpp
    src/Descriptors.cpp
    src/Reflection.cpp
    src/Swapchain.cpp
    src/FrameSync.cpp
    src/Pipeline.cpp
    src/VmaImpl.cpp
)
add_library(vkw::vkwrap ALIAS vkwrap)
target_include_directories(vkwrap PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(vkwrap SYSTEM PUBLIC "${VKWRAP_VMA_INCLUDE_DIR}")
target_link_libraries(vkwrap PUBLIC vkwrap_volk PRIVATE vkwrap_spirv_reflect)
vkwrap_apply_options(vkwrap)

if(VKWRAP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(VKWRAP_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

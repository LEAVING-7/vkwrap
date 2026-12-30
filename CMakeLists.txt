cmake_minimum_required(VERSION 3.31)
project(vkwrap VERSION 0.1.0 LANGUAGES C CXX)

# Toolchain policy mirrors opengl-engine: clang++ (MSVC ABI target), C++23.
# Exceptions/RTTI are not required internally and are left to the consuming
# toolchain rather than forced on the vkwrap target.
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(WARNING "Expected clang++, got ${CMAKE_CXX_COMPILER_ID} (${CMAKE_CXX_COMPILER})")
endif()

option(VKWRAP_BUILD_TESTS "Build vkwrap smoke tests" ${PROJECT_IS_TOP_LEVEL})
option(VKWRAP_BUILD_EXAMPLES "Build vkwrap examples" ${PROJECT_IS_TOP_LEVEL})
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

# glslangValidator and ShaderCompiler.cmake are only needed for tests/examples.
if(VKWRAP_BUILD_TESTS OR VKWRAP_BUILD_EXAMPLES)
    find_program(VKWRAP_GLSLANG_VALIDATOR glslangValidator
        HINTS "$ENV{VULKAN_SDK}/Bin"
        REQUIRED)
    list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
    include(ShaderCompiler)
endif()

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
target_compile_features(vkwrap_volk PRIVATE c_std_11)
if(MSVC)
    target_compile_options(vkwrap_volk PRIVATE /w)
else()
    target_compile_options(vkwrap_volk PRIVATE -w)
endif()

add_library(vkwrap_spirv_reflect STATIC "${VKWRAP_SPIRV_REFLECT_DIR}/spirv_reflect.c")
target_include_directories(vkwrap_spirv_reflect SYSTEM PRIVATE "${VKWRAP_SPIRV_REFLECT_DIR}")
target_compile_features(vkwrap_spirv_reflect PRIVATE c_std_11)
if(MSVC)
    target_compile_options(vkwrap_spirv_reflect PRIVATE /w)
else()
    target_compile_options(vkwrap_spirv_reflect PRIVATE -w)
endif()

# --- vkwrap -----------------------------------------------------------------

function(vkwrap_apply_options target)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic
            # Vulkan structs are routinely initialized with partial designated
            # initializers (zero-initialized pNext etc.); that is intentional.
            -Wno-missing-designated-field-initializers
            $<$<BOOL:${VKWRAP_WARNINGS_AS_ERRORS}>:-Werror>
        )
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic
            $<$<BOOL:${VKWRAP_WARNINGS_AS_ERRORS}>:-Werror>
        )
    elseif(MSVC)
        target_compile_options(${target} PRIVATE
            /W4
            $<$<BOOL:${VKWRAP_WARNINGS_AS_ERRORS}>:/WX>
        )
    endif()
    if(WIN32)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    endif()
    set_target_properties(${target} PROPERTIES
        CXX_EXTENSIONS OFF
        CXX_SCAN_FOR_MODULES OFF)
endfunction()

add_library(vkwrap STATIC
    src/Common.cpp
    src/DebugUtils.cpp
    src/Instance.cpp
    src/Device.cpp
    src/Allocator.cpp
    src/Commands.cpp
    src/Descriptors.cpp
    src/BindlessResources.cpp
    src/FrameLoop.cpp
    src/TimestampQueryPool.cpp
    src/Reflection.cpp
    src/Swapchain.cpp
    src/FrameSync.cpp
    src/Pipeline.cpp
    src/RenderGraph.cpp
    src/VmaImpl.cpp
)
add_library(vkw::vkwrap ALIAS vkwrap)
target_compile_features(vkwrap PUBLIC cxx_std_23)
target_include_directories(vkwrap PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(vkwrap SYSTEM PUBLIC "${VKWRAP_VMA_INCLUDE_DIR}")
target_include_directories(vkwrap SYSTEM PRIVATE "${VKWRAP_SPIRV_REFLECT_DIR}")
target_link_libraries(vkwrap PUBLIC vkwrap_volk PRIVATE vkwrap_spirv_reflect)
vkwrap_apply_options(vkwrap)

if(VKWRAP_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(VKWRAP_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

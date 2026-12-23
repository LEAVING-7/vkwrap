cmake_minimum_required(VERSION 3.31)
project(vkwrap_consumer LANGUAGES CXX)

if(NOT DEFINED VKWRAP_SOURCE_DIR)
    message(FATAL_ERROR "VKWRAP_SOURCE_DIR must point at the vkwrap repository")
endif()

# Deliberately do not set VKWRAP_BUILD_TESTS / VKWRAP_BUILD_EXAMPLES: a
# subproject must default both to OFF when included via add_subdirectory.
add_subdirectory("${VKWRAP_SOURCE_DIR}" vkwrap)

if(TARGET vkw_tests OR TARGET vkw_queue_coop OR TARGET vkw_gltf_renderer)
    message(FATAL_ERROR "vkwrap built tests or examples while included as a subproject")
endif()

add_executable(vkwrap_consumer main.cpp)
target_link_libraries(vkwrap_consumer PRIVATE vkw::vkwrap)

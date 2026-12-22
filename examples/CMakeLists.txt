if(NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/cgltf/cgltf.h"
   OR NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/stb/stb_image.h"
   OR NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/glm/glm/glm.hpp")
    message(FATAL_ERROR
        "Example dependencies are not initialized. Run:\n"
        "  git submodule update --init --recursive --checkout "
        "third_party/cgltf third_party/stb third_party/glm")
endif()

add_library(vkw_examples_glm INTERFACE)
add_library(vkw::examples_glm ALIAS vkw_examples_glm)
target_include_directories(vkw_examples_glm SYSTEM INTERFACE
    "${CMAKE_SOURCE_DIR}/third_party/glm")
target_compile_definitions(vkw_examples_glm INTERFACE
    GLM_FORCE_DEPTH_ZERO_TO_ONE)

add_library(vkw_examples_common STATIC
    common/ArcballCamera.cpp
    common/Scene.cpp
    common/Screenshot.cpp)
add_library(vkw::examples_common ALIAS vkw_examples_common)
target_include_directories(vkw_examples_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(vkw_examples_common SYSTEM PRIVATE
    "${CMAKE_SOURCE_DIR}/third_party/cgltf"
    "${CMAKE_SOURCE_DIR}/third_party/stb")
target_link_libraries(vkw_examples_common PUBLIC vkw::vkwrap vkw::examples_glm)
if(WIN32)
    target_sources(vkw_examples_common PRIVATE
        common/Win32Window.cpp
        common/Win32Surface.cpp)
    target_link_libraries(vkw_examples_common PUBLIC user32 gdi32)
endif()
vkwrap_apply_options(vkw_examples_common)

add_executable(vkw_queue_coop queue_coop/main.cpp)
target_link_libraries(vkw_queue_coop PRIVATE vkw::vkwrap)
vkwrap_apply_options(vkw_queue_coop)
vkwrap_embed_spirv(vkw_queue_coop "${CMAKE_CURRENT_BINARY_DIR}/generated"
    queue_coop/shaders/queue_coop.comp)

if(VKWRAP_BUILD_TESTS)
    add_test(NAME vkw_queue_coop COMMAND vkw_queue_coop)
endif()

if(WIN32)
    add_executable(vkw_triangle triangle_win32/main.cpp)
    target_link_libraries(vkw_triangle PRIVATE vkw::vkwrap vkw::examples_common)
    vkwrap_apply_options(vkw_triangle)
    vkwrap_embed_spirv(vkw_triangle "${CMAKE_CURRENT_BINARY_DIR}/generated"
        triangle_win32/shaders/triangle.vert
        triangle_win32/shaders/triangle.frag)

    add_executable(vkw_vintage_car vintage_car/main.cpp)
    target_link_libraries(vkw_vintage_car PRIVATE vkw::vkwrap vkw::examples_common)
    vkwrap_apply_options(vkw_vintage_car)
    vkwrap_embed_spirv(vkw_vintage_car "${CMAKE_CURRENT_BINARY_DIR}/generated"
        vintage_car/shaders/gbuffer.vert
        vintage_car/shaders/gbuffer.frag
        vintage_car/shaders/shadow.vert
        vintage_car/shaders/shadow.frag
        vintage_car/shaders/lighting.vert
        vintage_car/shaders/lighting.frag)
    file(TO_CMAKE_PATH
        "${CMAKE_CURRENT_SOURCE_DIR}/vintage_car/models/vintage_car_extended.gltf"
        vkw_vintage_car_model)
    file(TO_CMAKE_PATH
        "${CMAKE_CURRENT_SOURCE_DIR}/vintage_car/models/classroom_extended.gltf"
        vkw_classroom_model)
    target_compile_definitions(vkw_vintage_car PRIVATE
        VKW_VINTAGE_CAR_MODEL="${vkw_vintage_car_model}"
        VKW_CLASSROOM_MODEL="${vkw_classroom_model}")
endif()

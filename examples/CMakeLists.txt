# Headless example that only needs Vulkan / vkw (no glTF or window assets).
add_executable(vkw_render_graph render_graph/main.cpp)
target_link_libraries(vkw_render_graph PRIVATE vkw::vkwrap)
vkwrap_apply_options(vkw_render_graph)
if(VKWRAP_BUILD_TESTS)
    add_test(NAME vkw_render_graph COMMAND vkw_render_graph)
endif()

if(NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/cgltf/cgltf.h"
   OR NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/stb/stb_image.h"
   OR NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/glm/glm/glm.hpp")
    message(WARNING
        "Example dependencies are not initialized; skipping window/glTF examples. Run:\n"
        "  git submodule update --init --recursive --checkout "
        "third_party/cgltf third_party/stb third_party/glm")
    return()
endif()

add_library(vkw_examples_glm INTERFACE)
add_library(vkw::examples_glm ALIAS vkw_examples_glm)
target_include_directories(vkw_examples_glm SYSTEM INTERFACE
    "${CMAKE_SOURCE_DIR}/third_party/glm")
target_compile_definitions(vkw_examples_glm INTERFACE
    GLM_FORCE_DEPTH_ZERO_TO_ONE)

add_library(vkw_examples_common STATIC
    common/ArcballCamera.cpp
    common/FpsCamera.cpp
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

    add_executable(vkw_gltf_renderer gltf_renderer/main.cpp)
    target_link_libraries(vkw_gltf_renderer PRIVATE vkw::vkwrap vkw::examples_common)
    vkwrap_apply_options(vkw_gltf_renderer)
    vkwrap_embed_spirv(vkw_gltf_renderer "${CMAKE_CURRENT_BINARY_DIR}/generated"
        gltf_renderer/shaders/forward.vert
        gltf_renderer/shaders/forward.frag
        gltf_renderer/shaders/draw_cull.comp
        gltf_renderer/shaders/light_cull.comp
        gltf_renderer/shaders/shadow.vert
        gltf_renderer/shaders/shadow.frag
        gltf_renderer/shaders/sky.vert
        gltf_renderer/shaders/sky.frag)

    # glTF research scenes are not vendored in this repository. At configure
    # time, download only the selected scenes' extended gltf + bin +
    # optional environment HDR from ErfanMo77/gltf-research-scenes into the
    # build tree, mirroring the upstream scenes/ layout so relative
    # references (bin, shared environment maps) resolve unchanged. Binary
    # assets are stored in Git LFS upstream, so they are fetched through the
    # media endpoint (raw URLs would return the LFS pointer text).
    set(VKW_GLTF_SCENES "vintage-car" CACHE STRING
        "Semicolon-separated glTF research scene ids to download (upstream scenes/<id>/ directories)")
    set(VKW_GLTF_RESEARCH_REF "v1.3.0" CACHE STRING
        "Upstream glTF research scenes ref (tag/branch/commit) to download from")
    option(VKW_DOWNLOAD_GLTF_SCENES "Download glTF research scenes at configure time when missing" ON)
    set(VKW_GLTF_MODELS_DIR "${CMAKE_CURRENT_BINARY_DIR}/gltf-scenes" CACHE PATH
        "Directory holding downloaded glTF research scenes (mirrors upstream scenes/ layout)")

    function(vkw_download_gltf_file relative_path destination optional)
        if(EXISTS "${destination}")
            return()
        endif()
        set(url "https://raw.githubusercontent.com/ErfanMo77/gltf-research-scenes/${VKW_GLTF_RESEARCH_REF}/${relative_path}")
        if(relative_path MATCHES "\\.(bin|hdr|png|jpg|jpeg|ktx2|exr|glb|tga)$")
            set(url "https://media.githubusercontent.com/media/ErfanMo77/gltf-research-scenes/${VKW_GLTF_RESEARCH_REF}/${relative_path}")
        endif()
        if(NOT VKW_DOWNLOAD_GLTF_SCENES)
            if(optional)
                return()
            endif()
            message(FATAL_ERROR
                "Missing glTF model file: ${destination}\n"
                "Download it manually from ${url} or re-run with -DVKW_DOWNLOAD_GLTF_SCENES=ON.")
        endif()
        get_filename_component(destination_dir "${destination}" DIRECTORY)
        file(MAKE_DIRECTORY "${destination_dir}")
        file(DOWNLOAD "${url}" "${destination}" STATUS download_status TLS_VERIFY ON)
        list(GET download_status 0 download_code)
        if(NOT download_code EQUAL 0)
            file(REMOVE "${destination}")
            if(optional)
                return()
            endif()
            message(FATAL_ERROR "Failed to download ${url}: ${download_status}")
        endif()
        if(relative_path MATCHES "\\.(bin|hdr|png)$")
            file(READ "${destination}" download_head LIMIT 64)
            string(FIND "${download_head}" "version https://git-lfs" lfs_pos)
            if(lfs_pos EQUAL 0)
                file(REMOVE "${destination}")
                message(FATAL_ERROR
                    "Downloaded LFS pointer instead of asset data for ${relative_path}; refusing to continue.")
            endif()
        endif()
    endfunction()

    function(vkw_download_gltf_scene scene_id)
        string(REPLACE "-" "_" file_stem "${scene_id}")
        set(base "scenes/${scene_id}/gltf")
        set(dir "${VKW_GLTF_MODELS_DIR}/${base}")
        vkw_download_gltf_file("${base}/${file_stem}_extended.gltf"
                               "${dir}/${file_stem}_extended.gltf" FALSE)
        vkw_download_gltf_file("${base}/${file_stem}.bin" "${dir}/${file_stem}.bin" FALSE)
        vkw_download_gltf_file("${base}/${file_stem}_environment.hdr"
                               "${dir}/${file_stem}_environment.hdr" TRUE)
        vkw_download_gltf_file("${base}/${file_stem}_environment_LICENSE.txt"
                               "${dir}/${file_stem}_environment_LICENSE.txt" TRUE)
        string(TOUPPER "${scene_id}" macro_suffix)
        string(REPLACE "-" "_" macro_suffix "${macro_suffix}")
        set("VKW_GLTF_MODEL_${macro_suffix}" "${dir}/${file_stem}_extended.gltf" PARENT_SCOPE)
    endfunction()

    foreach(scene IN LISTS VKW_GLTF_SCENES)
        vkw_download_gltf_scene("${scene}")
        string(TOUPPER "${scene}" scene_upper)
        string(REPLACE "-" "_" scene_upper "${scene_upper}")
        set(model_var "VKW_GLTF_MODEL_${scene_upper}")
        target_compile_definitions(vkw_gltf_renderer PRIVATE "${model_var}=\"${${model_var}}\"")
    endforeach()
    if("vintage-car" IN_LIST VKW_GLTF_SCENES)
        vkw_download_gltf_file("scenes/common/sunflowers_environment.hdr"
                               "${VKW_GLTF_MODELS_DIR}/scenes/common/sunflowers_environment.hdr" FALSE)
    endif()
endif()

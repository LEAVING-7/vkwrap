# Offline GLSL -> SPIR-V helpers built on the Vulkan SDK's glslangValidator.

# vkwrap_compile_spirv(<target> <output_dir> <shader>...)
# Compiles each GLSL source next to this CMakeLists into <output_dir>/<name>.spv.
function(vkwrap_compile_spirv target output_dir)
    file(MAKE_DIRECTORY "${output_dir}")
    set(outputs)
    foreach(shader IN LISTS ARGN)
        get_filename_component(shader_name "${shader}" NAME)
        set(out "${output_dir}/${shader_name}.spv")
        add_custom_command(
            OUTPUT "${out}"
            COMMAND "${VKWRAP_GLSLANG_VALIDATOR}" -V --target-env vulkan1.4
                    "-I${CMAKE_CURRENT_SOURCE_DIR}"
                    -o "${out}" "${CMAKE_CURRENT_SOURCE_DIR}/${shader}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" "${VKWRAP_GLSLANG_VALIDATOR}"
            COMMENT "SPIR-V ${shader_name}"
            VERBATIM)
        list(APPEND outputs "${out}")
    endforeach()
    target_sources(${target} PRIVATE ${outputs})
endfunction()

# vkwrap_embed_spirv(<target> <generated_dir> <shader>...)
# Compiles each GLSL source into a C header containing the SPIR-V words
# (glslangValidator --vn <symbol>_spv) and adds it to the target's sources.
function(vkwrap_embed_spirv target generated_dir)
    file(MAKE_DIRECTORY "${generated_dir}")
    set(outputs)
    foreach(shader IN LISTS ARGN)
        get_filename_component(shader_name "${shader}" NAME)
        string(REPLACE "." "_" symbol "${shader_name}")
        set(out "${generated_dir}/${symbol}_spv.h")
        set(dep "${out}.d")
        add_custom_command(
            OUTPUT "${out}"
            COMMAND "${VKWRAP_GLSLANG_VALIDATOR}" -V --target-env vulkan1.4
                    "-I${CMAKE_CURRENT_SOURCE_DIR}"
                    --depfile "${dep}"
                    --vn "${symbol}_spv"
                    -o "${out}" "${CMAKE_CURRENT_SOURCE_DIR}/${shader}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" "${VKWRAP_GLSLANG_VALIDATOR}"
            DEPFILE "${dep}"
            COMMENT "SPIR-V header ${shader_name}"
            VERBATIM)
        list(APPEND outputs "${out}")
    endforeach()
    target_sources(${target} PRIVATE ${outputs})
    target_include_directories(${target} PRIVATE "${generated_dir}")
endfunction()

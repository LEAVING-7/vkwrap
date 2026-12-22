add_executable(vkw_tests test_vkwrap.cpp)
target_link_libraries(vkw_tests PRIVATE vkw::vkwrap)
vkwrap_apply_options(vkw_tests)

set(vkw_tests_shader_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(TO_CMAKE_PATH "${vkw_tests_shader_dir}" vkw_tests_shader_dir_cmake)
vkwrap_compile_spirv(vkw_tests "${vkw_tests_shader_dir}"
    shaders/compute_bda.comp
    shaders/fullscreen.vert
    shaders/spec_constants.vert
    shaders/textured.frag
    shaders/vertex_color.vert
    shaders/vertex_color.frag)
target_compile_definitions(vkw_tests PRIVATE
    VKW_TEST_SHADER_DIR="${vkw_tests_shader_dir_cmake}")

add_test(NAME vkw_tests COMMAND vkw_tests)

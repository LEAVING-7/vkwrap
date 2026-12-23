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

add_test(NAME vkw_consumer_subproject
    COMMAND "${CMAKE_COMMAND}"
        "-DVKWRAP_SOURCE_DIR=${CMAKE_SOURCE_DIR}"
        "-DCONSUMER_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/consumer"
        "-DCONSUMER_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/consumer-build"
        "-DCMAKE_GENERATOR=${CMAKE_GENERATOR}"
        "-DCMAKE_GENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
        "-DCMAKE_GENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
        "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
        "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/consumer/run.cmake")

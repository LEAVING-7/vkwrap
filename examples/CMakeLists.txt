add_executable(vkw_queue_coop queue_coop.cpp)
target_link_libraries(vkw_queue_coop PRIVATE vkw::vkwrap)
vkwrap_apply_options(vkw_queue_coop)
vkwrap_embed_spirv(vkw_queue_coop "${CMAKE_CURRENT_BINARY_DIR}/generated"
    shaders/queue_coop.comp)

if(VKWRAP_BUILD_TESTS)
    add_test(NAME vkw_queue_coop COMMAND vkw_queue_coop)
endif()

if(WIN32)
    add_executable(vkw_triangle triangle_win32.cpp)
    target_link_libraries(vkw_triangle PRIVATE vkw::vkwrap user32 gdi32)
    vkwrap_apply_options(vkw_triangle)
    vkwrap_embed_spirv(vkw_triangle "${CMAKE_CURRENT_BINARY_DIR}/generated"
        shaders/triangle.vert
        shaders/triangle.frag)
endif()

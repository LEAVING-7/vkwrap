if(WIN32)
    add_executable(vkw_triangle triangle_win32.cpp)
    target_link_libraries(vkw_triangle PRIVATE vkw::vkwrap user32 gdi32)
    vkwrap_apply_options(vkw_triangle)
    vkwrap_embed_spirv(vkw_triangle "${CMAKE_CURRENT_BINARY_DIR}/generated"
        shaders/triangle.vert
        shaders/triangle.frag)
endif()

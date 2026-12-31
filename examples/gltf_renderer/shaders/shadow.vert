#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require

struct DrawData {
    mat4 model;
    vec4 aabb_center;
    vec4 aabb_extent;
    uint first_index;
    uint index_count;
    int base_vertex;
    uint material_index;
};

layout(push_constant) uniform PushData {
    mat4 light_view_proj;
    uint64_t draw_data_address;
} pc;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer DrawDataBuffer {
    DrawData draws[];
};

layout(location = 0) in vec3 in_position;

void main() {
    DrawDataBuffer draw_buffer = DrawDataBuffer(pc.draw_data_address);
    const DrawData draw = draw_buffer.draws[gl_InstanceIndex];
    gl_Position = pc.light_view_proj * draw.model * vec4(in_position, 1.0);
}

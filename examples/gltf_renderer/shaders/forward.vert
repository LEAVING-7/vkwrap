#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require

layout(set = 0, binding = 0) uniform CameraData {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 camera_pos;
} camera;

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
    uint64_t draw_data_address;
} pc;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer DrawDataBuffer {
    DrawData draws[];
};

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) flat out uint v_material_index;

void main() {
    DrawDataBuffer draw_buffer = DrawDataBuffer(pc.draw_data_address);
    const DrawData draw = draw_buffer.draws[gl_InstanceIndex];
    const vec4 world_position = draw.model * vec4(in_position, 1.0);
    v_world_pos = world_position.xyz;
    v_normal = mat3(draw.model) * in_normal;
    v_uv = in_uv;
    v_material_index = draw.material_index;
    gl_Position = camera.view_proj * world_position;
}

#version 450

layout(set = 0, binding = 0) uniform sampler2D tex;

layout(push_constant) uniform PushData {
    vec4 tint;
} pc;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

void main() {
    out_color = texture(tex, uv) * pc.tint;
}

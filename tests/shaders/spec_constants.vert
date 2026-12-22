#version 450

layout(constant_id = 0) const bool kEnabled = true;
layout(constant_id = 7) const int kScale = 2;
layout(constant_id = 5) const uint kFlags = 3u;
layout(constant_id = 9) const float kOffset = 0.25;

void main() {
    gl_Position = vec4(kOffset, float(kScale), float(kFlags), kEnabled ? 1.0 : 0.0);
}

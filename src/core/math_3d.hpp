#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace wt {

struct Float2 {
    float x = 0.0f, y = 0.0f;
};

struct Float3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Float3() = default;
    Float3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Float3 operator+(const Float3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Float3 operator-(const Float3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Float3 operator-() const { return {-x, -y, -z}; }
    Float3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Float3 operator/(float s) const { float inv = 1.0f / s; return {x * inv, y * inv, z * inv}; }
    Float3& operator+=(const Float3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Float3& operator-=(const Float3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Float3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
    float dot(const Float3& o) const { return x * o.x + y * o.y + z * o.z; }
    Float3 cross(const Float3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    float length_sq() const { return x * x + y * y + z * z; }
    float length() const { return std::sqrt(length_sq()); }
    Float3 normalized() const {
        float l = length();
        return l > 1e-6f ? (*this / l) : Float3{0.0f, 1.0f, 0.0f};
    }
};

struct Float4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
};

// Column-major 4x4 matrix (compatible with Metal / Vulkan / OpenGL)
struct Mat4 {
    float m[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    static Mat4 identity() { return {}; }

    static Mat4 translation(float x, float y, float z) {
        Mat4 r;
        r.m[12] = x; r.m[13] = y; r.m[14] = z;
        return r;
    }

    static Mat4 scale(float x, float y, float z) {
        Mat4 r;
        r.m[0] = x; r.m[5] = y; r.m[10] = z;
        return r;
    }

    static Mat4 rotation_y(float rad) {
        Mat4 r;
        float c = std::cos(rad), s = std::sin(rad);
        r.m[0] = c;  r.m[8] = s;
        r.m[2] = -s; r.m[10] = c;
        return r;
    }

    static Mat4 perspective(float fov_y_rad, float aspect, float near_z, float far_z) {
        Mat4 r{};
        for (int i = 0; i < 16; ++i) r.m[i] = 0.0f;
        float f = 1.0f / std::tan(0.5f * fov_y_rad);
        r.m[0] = f / std::max(aspect, 0.01f);
        r.m[5] = f;
        // Metal / Vulkan [0, 1] depth clip space
        r.m[10] = far_z / (near_z - far_z);
        r.m[11] = -1.0f;
        r.m[14] = (near_z * far_z) / (near_z - far_z);
        return r;
    }

    static Mat4 look_at(const Float3& eye, const Float3& target, const Float3& up) {
        Float3 f = (target - eye).normalized();
        Float3 s = f.cross(up).normalized();
        Float3 u = s.cross(f);
        Mat4 r;
        r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -s.dot(eye);
        r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -u.dot(eye);
        r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] = f.dot(eye);
        r.m[3] = 0.0f; r.m[7] = 0.0f; r.m[11] = 0.0f; r.m[15] = 1.0f;
        return r;
    }

    Mat4 operator*(const Mat4& o) const {
        Mat4 r{};
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                r.m[col * 4 + row] =
                    m[0 * 4 + row] * o.m[col * 4 + 0] +
                    m[1 * 4 + row] * o.m[col * 4 + 1] +
                    m[2 * 4 + row] * o.m[col * 4 + 2] +
                    m[3 * 4 + row] * o.m[col * 4 + 3];
            }
        }
        return r;
    }
};

struct OrbitCamera {
    Float3 target{-0.55f, 0.85f, 0.0f};
    float yaw_rad = -0.56f;      // Front-left 3/4 view showing visible smoke rake, car, and wake
    float pitch_rad = 0.16f;
    float distance = 6.45f;
    float fov_deg = 46.0f;

    Float3 eye() const {
        float cp = std::cos(pitch_rad), sp = std::sin(pitch_rad);
        float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
        Float3 offset{
            distance * cp * (-cy),
            distance * sp,
            distance * cp * (-sy)
        };
        Float3 pos = target + offset;
        pos.x = std::clamp(pos.x, -7.8f, 8.2f);
        pos.y = std::clamp(pos.y, 0.18f, 4.68f);
        pos.z = std::clamp(pos.z, -4.35f, 4.35f);
        return pos;
    }

    Float3 forward() const { return (target - eye()).normalized(); }

    Float3 right() const {
        return forward().cross({0.0f, 1.0f, 0.0f}).normalized();
    }

    Float3 up() const {
        return right().cross(forward()).normalized();
    }

    Mat4 view_matrix() const {
        return Mat4::look_at(eye(), target, {0.0f, 1.0f, 0.0f});
    }

    Mat4 proj_matrix(float aspect) const {
        return Mat4::perspective(fov_deg * (3.14159265f / 180.0f), aspect, 0.05f, 80.0f);
    }

    void orbit(float d_yaw, float d_pitch) {
        yaw_rad += d_yaw;
        pitch_rad = std::clamp(pitch_rad + d_pitch, -0.02f, 1.45f);
    }

    void pan(float dx, float dy) {
        Float3 r = right();
        Float3 u = up();
        float scale = distance * 0.0014f;
        target = target - r * (dx * scale) + u * (dy * scale);
        target.x = std::clamp(target.x, -6.5f, 6.5f);
        target.y = std::clamp(target.y, 0.1f, 3.8f);
        target.z = std::clamp(target.z, -3.0f, 3.0f);
    }

    void zoom(float wheel_delta) {
        distance = std::clamp(distance * std::exp(-wheel_delta * 0.12f), 1.6f, 8.2f);
    }

    void set_preset(int idx) {
        // 0: 3/4 Hero, 1: Side Profile, 2: Top Plan, 3: Front Intake
        if (idx == 0) {
            target = {-0.65f, 0.82f, 0.0f}; yaw_rad = -0.60f; pitch_rad = 0.17f; distance = 7.25f;
        } else if (idx == 1) {
            target = {-0.35f, 0.85f, 0.0f}; yaw_rad = -1.5708f; pitch_rad = 0.06f; distance = 4.45f;
        } else if (idx == 2) {
            target = {-0.30f, 0.50f, 0.0f}; yaw_rad = -1.5708f; pitch_rad = 1.42f; distance = 4.65f;
        } else if (idx == 3) {
            target = {0.0f, 0.78f, 0.0f}; yaw_rad = 0.0f; pitch_rad = 0.12f; distance = 5.65f;
        }
    }
};

} // namespace wt

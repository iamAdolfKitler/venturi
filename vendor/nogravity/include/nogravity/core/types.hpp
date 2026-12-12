#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace nogravity {

using Real = double;
using FluidReal = float;

constexpr Real kPi = 3.14159265358979323846;
constexpr Real kTwoPi = 2.0 * kPi;
constexpr Real kHalfPi = 0.5 * kPi;
constexpr Real kEps = 1e-12;

struct Vec2 {
    Real x = 0.0, y = 0.0;

    constexpr Vec2() = default;
    constexpr Vec2(Real x_, Real y_) : x(x_), y(y_) {}

    constexpr Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator-() const { return {-x, -y}; }
    constexpr Vec2 operator*(Real s) const { return {x * s, y * s}; }
    constexpr Vec2 operator/(Real s) const { Real inv = 1.0 / s; return {x * inv, y * inv}; }

    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator-=(const Vec2& o) { x -= o.x; y -= o.y; return *this; }
    Vec2& operator*=(Real s) { x *= s; y *= s; return *this; }
    Vec2& operator/=(Real s) { Real inv = 1.0 / s; x *= inv; y *= inv; return *this; }

    constexpr Real dot(const Vec2& o) const { return x * o.x + y * o.y; }
    constexpr Real cross(const Vec2& o) const { return x * o.y - y * o.x; }
    constexpr Real length_sq() const { return x * x + y * y; }
    Real length() const { return std::sqrt(length_sq()); }
    Vec2 normalized(Real eps = 1e-12) const {
        Real len = length();
        return len > eps ? (*this / len) : Vec2{0.0, 0.0};
    }
    constexpr Vec2 perp() const { return {-y, x}; }
};

inline constexpr Vec2 operator*(Real s, const Vec2& v) { return {s * v.x, s * v.y}; }

struct Vec3 {
    Real x = 0.0, y = 0.0, z = 0.0;

    constexpr Vec3() = default;
    constexpr Vec3(Real x_, Real y_, Real z_) : x(x_), y(y_), z(z_) {}
    explicit constexpr Vec3(Real s) : x(s), y(s), z(s) {}

    constexpr Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator*(Real s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(Real s) const { Real inv = 1.0 / s; return {x * inv, y * inv, z * inv}; }

    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(Real s) { x *= s; y *= s; z *= s; return *this; }
    Vec3& operator/=(Real s) { Real inv = 1.0 / s; x *= inv; y *= inv; z *= inv; return *this; }

    Real& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    Real operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }

    constexpr Real dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    constexpr Vec3 cross(const Vec3& o) const {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x
        };
    }
    constexpr Vec3 hadamard(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    constexpr Real length_sq() const { return x * x + y * y + z * z; }
    Real length() const { return std::sqrt(length_sq()); }
    Vec3 normalized(Real eps = 1e-12) const {
        Real len = length();
        return len > eps ? (*this / len) : Vec3{0.0, 0.0, 0.0};
    }
};

inline constexpr Vec3 operator*(Real s, const Vec3& v) { return {s * v.x, s * v.y, s * v.z}; }

struct Mat3 {
    // Row-major 3x3 matrix
    Real m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    static constexpr Mat3 identity() {
        return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    }
    static constexpr Mat3 zero() {
        return {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};
    }
    static constexpr Mat3 diagonal(Real a, Real b, Real c) {
        return {{{a, 0, 0}, {0, b, 0}, {0, 0, c}}};
    }
    static constexpr Mat3 skew(const Vec3& v) {
        return {{{0, -v.z, v.y}, {v.z, 0, -v.x}, {-v.y, v.x, 0}}};
    }

    constexpr Vec3 row(int r) const { return {m[r][0], m[r][1], m[r][2]}; }
    constexpr Vec3 col(int c) const { return {m[0][c], m[1][c], m[2][c]}; }

    constexpr Vec3 operator*(const Vec3& v) const {
        return {
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z
        };
    }

    constexpr Mat3 operator*(const Mat3& o) const {
        Mat3 r = zero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][0] * o.m[0][j] + m[i][1] * o.m[1][j] + m[i][2] * o.m[2][j];
        return r;
    }

    constexpr Mat3 operator+(const Mat3& o) const {
        Mat3 r = zero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] + o.m[i][j];
        return r;
    }

    constexpr Mat3 operator-(const Mat3& o) const {
        Mat3 r = zero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] - o.m[i][j];
        return r;
    }

    constexpr Mat3 operator*(Real s) const {
        Mat3 r = zero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] * s;
        return r;
    }

    constexpr Mat3 transposed() const {
        return {{
            {m[0][0], m[1][0], m[2][0]},
            {m[0][1], m[1][1], m[2][1]},
            {m[0][2], m[1][2], m[2][2]}
        }};
    }

    Real determinant() const {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
             - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
             + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }

    Mat3 inverse() const {
        Real det = determinant();
        if (std::abs(det) < 1e-18) return identity();
        Real inv = 1.0 / det;
        Mat3 r;
        r.m[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv;
        r.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv;
        r.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv;
        r.m[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv;
        r.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv;
        r.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv;
        r.m[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv;
        r.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv;
        r.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv;
        return r;
    }

    // Solve M * x = b using Gaussian elimination with partial pivoting
    Vec3 solve(const Vec3& b) const {
        Real a[3][4] = {
            {m[0][0], m[0][1], m[0][2], b.x},
            {m[1][0], m[1][1], m[1][2], b.y},
            {m[2][0], m[2][1], m[2][2], b.z}
        };
        for (int col = 0; col < 3; ++col) {
            int pivot = col;
            for (int r = col + 1; r < 3; ++r) {
                if (std::abs(a[r][col]) > std::abs(a[pivot][col])) pivot = r;
            }
            if (pivot != col) {
                for (int c = col; c < 4; ++c) std::swap(a[col][c], a[pivot][c]);
            }
            if (std::abs(a[col][col]) < 1e-18) continue;
            for (int r = col + 1; r < 3; ++r) {
                Real f = a[r][col] / a[col][col];
                for (int c = col; c < 4; ++c) a[r][c] -= f * a[col][c];
            }
        }
        Vec3 x;
        x.z = (std::abs(a[2][2]) > 1e-18) ? (a[2][3] / a[2][2]) : 0.0;
        x.y = (std::abs(a[1][1]) > 1e-18) ? ((a[1][3] - a[1][2] * x.z) / a[1][1]) : 0.0;
        x.x = (std::abs(a[0][0]) > 1e-18) ? ((a[0][3] - a[0][1] * x.y - a[0][2] * x.z) / a[0][0]) : 0.0;
        return x;
    }
};

struct Quat {
    Real w = 1.0, x = 0.0, y = 0.0, z = 0.0;

    constexpr Quat() = default;
    constexpr Quat(Real w_, Real x_, Real y_, Real z_) : w(w_), x(x_), y(y_), z(z_) {}

    static constexpr Quat identity() { return {1.0, 0.0, 0.0, 0.0}; }

    static Quat from_axis_angle(const Vec3& axis, Real angle) {
        Vec3 n = axis.normalized();
        Real half = 0.5 * angle;
        Real s = std::sin(half);
        return {std::cos(half), n.x * s, n.y * s, n.z * s};
    }

    static Quat from_euler_xyz(Real rx, Real ry, Real rz) {
        return from_axis_angle({0, 0, 1}, rz)
             * from_axis_angle({0, 1, 0}, ry)
             * from_axis_angle({1, 0, 0}, rx);
    }

    constexpr Quat conjugate() const { return {w, -x, -y, -z}; }

    constexpr Quat operator*(const Quat& q) const {
        return {
            w * q.w - x * q.x - y * q.y - z * q.z,
            w * q.x + x * q.w + y * q.z - z * q.y,
            w * q.y - x * q.z + y * q.w + z * q.x,
            w * q.z + x * q.y - y * q.x + z * q.w
        };
    }

    Vec3 rotate(const Vec3& v) const {
        Vec3 u{x, y, z};
        Real s = w;
        return 2.0 * u.dot(v) * u + (s * s - u.dot(u)) * v + 2.0 * s * u.cross(v);
    }

    Vec3 unrotate(const Vec3& v) const {
        return conjugate().rotate(v);
    }

    Quat normalized() const {
        Real n = std::sqrt(w * w + x * x + y * y + z * z);
        if (n < 1e-15) return identity();
        Real inv = 1.0 / n;
        return {w * inv, x * inv, y * inv, z * inv};
    }

    Mat3 to_mat3() const {
        Real xx = x * x, yy = y * y, zz = z * z;
        Real xy = x * y, xz = x * z, yz = y * z;
        Real wx = w * x, wy = w * y, wz = w * z;
        return {{
            {1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)},
            {2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)},
            {2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)}
        }};
    }

    void integrate(const Vec3& omega, Real dt) {
        Quat dq(0.0, omega.x * 0.5 * dt, omega.y * 0.5 * dt, omega.z * 0.5 * dt);
        Quat q = dq * (*this);
        w += q.w;
        x += q.x;
        y += q.y;
        z += q.z;
        *this = normalized();
    }
};

struct AABB {
    Vec3 min{0, 0, 0};
    Vec3 max{0, 0, 0};

    bool overlaps(const AABB& o) const {
        return (min.x <= o.max.x && max.x >= o.min.x) &&
               (min.y <= o.max.y && max.y >= o.min.y) &&
               (min.z <= o.max.z && max.z >= o.min.z);
    }

    void expand(Real margin) {
        min.x -= margin; min.y -= margin; min.z -= margin;
        max.x += margin; max.y += margin; max.z += margin;
    }

    Vec3 center() const { return 0.5 * (min + max); }
    Vec3 extents() const { return 0.5 * (max - min); }
};

} // namespace nogravity

#pragma once

#include "nogravity/core/types.hpp"
#include <algorithm>
#include <cmath>

namespace nogravity {
namespace math {

template <typename T>
inline constexpr T clamp(T v, T lo, T hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

template <typename T>
inline constexpr T lerp(T a, T b, Real t) {
    return a + (b - a) * t;
}

inline Real deg_to_rad(Real deg) { return deg * (kPi / 180.0); }
inline Real rad_to_deg(Real rad) { return rad * (180.0 / kPi); }

inline Real wrap_angle_2pi(Real a) {
    a = std::fmod(a, kTwoPi);
    return a < 0.0 ? a + kTwoPi : a;
}

inline Real wrap_angle_pi(Real a) {
    a = std::fmod(a + kPi, kTwoPi);
    if (a < 0.0) a += kTwoPi;
    return a - kPi;
}

inline void build_orthonormal_basis(const Vec3& n, Vec3& t1, Vec3& t2) {
    if (std::abs(n.x) >= 0.57735027) {
        t1 = Vec3(n.y, -n.x, 0.0).normalized();
    } else {
        t1 = Vec3(0.0, n.z, -n.y).normalized();
    }
    t2 = n.cross(t1);
}

// Rigid body inertia tensors (local frame, centered at COM)
inline Mat3 inertia_box(Real mass, const Vec3& half_extents) {
    Real wx = 2.0 * half_extents.x;
    Real wy = 2.0 * half_extents.y;
    Real wz = 2.0 * half_extents.z;
    Real c = mass / 12.0;
    return Mat3::diagonal(c * (wy * wy + wz * wz),
                          c * (wx * wx + wz * wz),
                          c * (wx * wx + wy * wy));
}

inline Mat3 inertia_sphere(Real mass, Real radius) {
    Real i = 0.4 * mass * radius * radius;
    return Mat3::diagonal(i, i, i);
}

// Cylinder aligned along local Y axis
inline Mat3 inertia_cylinder_y(Real mass, Real radius, Real height) {
    Real r2 = radius * radius;
    Real h2 = height * height;
    Real ix_z = mass * (3.0 * r2 + h2) / 12.0;
    Real iy = 0.5 * mass * r2;
    return Mat3::diagonal(ix_z, iy, ix_z);
}

// Capsule aligned along local Y axis (total cylinder segment length = height)
inline Mat3 inertia_capsule_y(Real mass, Real radius, Real height) {
    // Approximate as cylinder + two hemispheres
    Real cyl_vol = kPi * radius * radius * height;
    Real sph_vol = (4.0 / 3.0) * kPi * radius * radius * radius;
    Real tot_vol = std::max(cyl_vol + sph_vol, 1e-12);
    Real m_cyl = mass * (cyl_vol / tot_vol);
    Real m_sph = mass - m_cyl;

    Real iy = 0.5 * m_cyl * radius * radius + 0.4 * m_sph * radius * radius;
    Real ix_z = m_cyl * (3.0 * radius * radius + height * height) / 12.0
              + m_sph * (0.4 * radius * radius + 0.25 * height * height + 0.375 * radius * height);
    return Mat3::diagonal(ix_z, iy, ix_z);
}

// Exact slider-crank kinematics (offset crank/piston along +Y)
// Crank radius r, connecting rod length L, crank angle theta (0 = TDC, rad),
// crank angular velocity omega (rad/s), angular acceleration alpha (rad/s^2).
struct SliderCrankState {
    Real piston_pos;    // distance from crank center along cylinder axis
    Real piston_vel;    // m/s
    Real piston_accel;  // m/s^2
    Real rod_angle;     // beta (rad), angle between rod and cylinder axis
    Real rod_omega;     // d(beta)/dt (rad/s)
    Real torque_arm;    // d(piston_pos)/d(theta) (m/rad), negative during expansion -> F_gas * (-torque_arm) = crank torque
};

inline SliderCrankState solve_slider_crank(
    Real r, Real L, Real theta, Real omega, Real alpha = 0.0, Real pin_offset = 0.0)
{
    SliderCrankState s{};
    Real sin_t = std::sin(theta);
    Real cos_t = std::cos(theta);
    Real offset_term = (r * sin_t - pin_offset);
    Real sin_b = clamp(offset_term / L, -0.9999, 0.9999);
    Real cos_b = std::sqrt(std::max(1.0 - sin_b * sin_b, 1e-12));

    s.rod_angle = std::asin(sin_b);
    s.piston_pos = r * cos_t + L * cos_b;

    // dx/dtheta = -r*sin(theta) - L * sin_b * d(sin_b)/dtheta / cos_b
    // d(sin_b)/dtheta = (r/L)*cos_t
    Real dsinb_dtheta = (r / L) * cos_t;
    Real dx_dtheta = -r * sin_t - r * cos_t * (sin_b / cos_b);

    // d^2x/dtheta^2
    Real db_dtheta = dsinb_dtheta / cos_b;
    Real d2x_dtheta2 = -r * cos_t
        + r * sin_t * (sin_b / cos_b)
        - r * cos_t * (db_dtheta / (cos_b * cos_b));

    s.torque_arm = dx_dtheta;
    s.piston_vel = dx_dtheta * omega;
    s.piston_accel = d2x_dtheta2 * (omega * omega) + dx_dtheta * alpha;
    s.rod_omega = db_dtheta * omega;
    return s;
}

// Point-to-segment closest point
inline Vec3 closest_point_segment(const Vec3& p, const Vec3& a, const Vec3& b, Real& t_out) {
    Vec3 ab = b - a;
    Real len_sq = ab.length_sq();
    if (len_sq < 1e-18) {
        t_out = 0.0;
        return a;
    }
    t_out = clamp((p - a).dot(ab) / len_sq, 0.0, 1.0);
    return a + ab * t_out;
}

// Closest points between two line segments [p1,q1] and [p2,q2]
inline void closest_points_segments(
    const Vec3& p1, const Vec3& q1,
    const Vec3& p2, const Vec3& q2,
    Real& s, Real& t, Vec3& c1, Vec3& c2)
{
    Vec3 d1 = q1 - p1;
    Vec3 d2 = q2 - p2;
    Vec3 r = p1 - p2;
    Real a = d1.dot(d1);
    Real e = d2.dot(d2);
    Real f = d2.dot(r);

    if (a <= 1e-18 && e <= 1e-18) {
        s = t = 0.0;
        c1 = p1; c2 = p2;
        return;
    }
    if (a <= 1e-18) {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else {
        Real c = d1.dot(r);
        if (e <= 1e-18) {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            Real b = d1.dot(d2);
            Real denom = a * e - b * b;
            s = (denom != 0.0) ? clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

} // namespace math
} // namespace nogravity

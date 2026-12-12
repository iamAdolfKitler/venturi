#pragma once

#include "nogravity/core/types.hpp"
#include "nogravity/fluids/lbm.hpp"
#include <functional>
#include <string>
#include <vector>

namespace nogravity {

enum class CarBodyStyle : std::uint8_t {
    Sedan = 0,
    Fastback = 1,
    SportsGT = 2,
    AhmedBody = 3
};

struct WindTunnelConfig2D {
    double length_m = 18.0;
    double height_m = 7.5;
    int nx = 360;
    int ny = 150;
    double wind_speed_ms = 30.0;     // 108 km/h
    double air_density = 1.225;      // kg/m^3
    double nu_physical = 1.48e-5;    // m^2/s
    double u_lattice = 0.09;         // <= 0.12 for low-Mach accuracy
    double smagorinsky_cs = 0.16;
    bool moving_ground = true;
};

struct AeroTelemetry2D {
    double physical_time_s = 0.0;
    double reynolds_number = 0.0;
    double dynamic_pressure_pa = 0.0;
    double drag_n_per_m = 0.0;       // 2D force per unit span (N/m)
    double lift_n_per_m = 0.0;
    double cd = 0.0;                 // Time-averaged drag coefficient
    double cl = 0.0;                 // Time-averaged lift coefficient
    double cd_instant = 0.0;         // Instantaneous drag coefficient
    double cl_instant = 0.0;         // Instantaneous lift coefficient
    double max_speed_ms = 0.0;
};

class AeroTunnel2D {
public:
    explicit AeroTunnel2D(const WindTunnelConfig2D& cfg = {});

    void clear_body();
    void add_car_profile(CarBodyStyle style, double x_front_m = 3.5, double length_m = 4.5,
                         double height_m = 1.35, double ground_clearance_m = 0.16,
                         double ahmed_slant_deg = 25.0);
    void add_naca_airfoil(const std::string& naca4, double x_le_m, double y_m,
                          double chord_m, double aoa_deg);
    void add_polygon_m(const std::vector<Vec2>& pts_m, double ref_height_m = 1.0);
    void finalize_geometry(); // Resets fluid field around solids

    void step_seconds(double physical_dt);
    void step_lattice(int steps);

    AeroTelemetry2D telemetry() const;
    Vec2 velocity_ms(double x_m, double y_m) const;
    double pressure_coeff(double x_m, double y_m) const;
    double vorticity_s_inv(double x_m, double y_m) const;
    bool is_solid(double x_m, double y_m) const;

    // RK4 streamlines in meters
    std::vector<std::vector<Vec2>> compute_streamlines(
        const std::vector<Vec2>& seeds_m, int max_steps = 400, double ds_m = 0.05) const;

    // Export for visualizers
    bool export_vtk(const std::string& path) const;
    bool export_ppm(const std::string& path, int mode = 0) const; // 0=speed, 1=vorticity, 2=Cp

    const LBM2D& solver() const { return lbm_; }
    LBM2D& solver() { return lbm_; }
    const WindTunnelConfig2D& config() const { return cfg_; }
    double dx_m() const { return dx_m_; }
    double dt_s() const { return dt_s_; }

private:
    WindTunnelConfig2D cfg_;
    double dx_m_ = 0.0;
    double dt_s_ = 0.0;
    LBM2D lbm_;
    double ref_height_m_ = 1.35;
    double ref_length_m_ = 4.5;
    double body_cx_cells_ = 0.0;
    double body_cy_cells_ = 0.0;
    double cd_avg_ = 0.0;
    double cl_avg_ = 0.0;
    bool avg_init_ = false;
    std::uint64_t total_steps_ = 0;
};

// -----------------------------------------------------------------------------
// 3D Wind Tunnel & STL Mesh Voxelizer
// -----------------------------------------------------------------------------
struct TriangleMesh {
    std::vector<Vec3> vertices;
    std::vector<std::uint32_t> indices; // 3 indices per triangle

    bool load_stl(const std::string& path);
    AABB compute_aabb() const;
    void translate(const Vec3& offset);
    void scale(double factor);
};

struct WindTunnelConfig3D {
    double length_m = 13.0;
    double height_m = 4.2;
    double width_m = 5.2;
    int nx = 130;
    int ny = 42;
    int nz = 52;
    double wind_speed_ms = 30.0;
    double air_density = 1.225;
    double nu_physical = 1.48e-5;
    double u_lattice = 0.085;
    double smagorinsky_cs = 0.16;
    bool moving_ground = true;
};

struct AeroTelemetry3D {
    double physical_time_s = 0.0;
    double reynolds_number = 0.0;
    double dynamic_pressure_pa = 0.0;
    Vec3 force_n{0, 0, 0};     // Drag, Lift, Side in Newtons
    Vec3 moment_nm{0, 0, 0};
    double cd = 0.0;
    double cl = 0.0;
    double cs = 0.0;
    double frontal_area_m2 = 0.0;
};

class AeroTunnel3D {
public:
    explicit AeroTunnel3D(const WindTunnelConfig3D& cfg = {});

    void clear_body();
    void add_car_sdf(CarBodyStyle style, double x_front_m = 3.0, double length_m = 4.4,
                     double width_m = 1.85, double height_m = 1.32, double ground_clearance_m = 0.15);
    void voxelize_mesh(const TriangleMesh& mesh);
    void finalize_geometry();

    void step_seconds(double physical_dt);
    void step_lattice(int steps);

    AeroTelemetry3D telemetry() const;
    Vec3 velocity_ms(double x_m, double y_m, double z_m) const;
    double pressure_coeff(double x_m, double y_m, double z_m) const;
    double q_criterion(int x, int y, int z) const;

    std::vector<std::vector<Vec3>> compute_streamlines(
        const std::vector<Vec3>& seeds_m, int max_steps = 300, double ds_m = 0.06) const;

    bool export_vtk(const std::string& path) const;
    bool export_midplane_ppm(const std::string& path) const;

    const LBM3D& solver() const { return lbm_; }
    const WindTunnelConfig3D& config() const { return cfg_; }
    double dx_m() const { return dx_m_; }
    double dt_s() const { return dt_s_; }

private:
    double compute_frontal_area_m2() const;

    WindTunnelConfig3D cfg_;
    double dx_m_ = 0.0;
    double dt_s_ = 0.0;
    LBM3D lbm_;
    double ref_length_m_ = 4.4;
    double frontal_area_m2_ = 2.0;
    Vec3 body_center_cells_{0, 0, 0};
    double cd_avg_ = 0.0;
    double cl_avg_ = 0.0;
    double cs_avg_ = 0.0;
    bool avg_init_ = false;
    std::uint64_t total_steps_ = 0;
};

} // namespace nogravity

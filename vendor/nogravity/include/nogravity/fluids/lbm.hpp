#pragma once

#include "nogravity/core/field.hpp"
#include "nogravity/core/types.hpp"
#include <cstdint>
#include <vector>

namespace nogravity {

struct LBMConfig2D {
    int nx = 320;
    int ny = 128;
    double nu_lattice = 0.015;       // Lattice kinematic viscosity (> 0.002)
    double u_inlet = 0.08;           // Lattice inlet velocity (keep <= 0.15 for low Mach)
    double smagorinsky_cs = 0.16;    // LES turbulence constant (0 disables LES)
    bool moving_ground = true;       // Bottom wall moves at u_inlet (rolling road)
    bool free_slip_top = true;       // Top tunnel boundary free-slip vs no-slip
};

struct AeroMetrics2D {
    double force_x = 0.0;       // Lattice drag force
    double force_y = 0.0;       // Lattice lift force
    double moment_z = 0.0;      // Lattice pitching moment around ref center
    double cd = 0.0;            // Drag coefficient
    double cl = 0.0;            // Lift coefficient
    double max_speed = 0.0;
    std::size_t solid_cells = 0;
};

class LBM2D {
public:
    explicit LBM2D(const LBMConfig2D& cfg = {});

    void reset();
    void step(int num_steps = 1);

    // Geometry setup
    void clear_solids();
    void set_solid(int x, int y, bool is_solid);
    bool is_solid(int x, int y) const;
    void set_solid_circle(double cx, double cy, double r);
    void set_solid_rect(double x0, double y0, double x1, double y1);
    void set_solid_polygon(const std::vector<Vec2>& pts); // Grid-space polygon

    // Compute aerodynamic forces via Momentum Exchange Method
    AeroMetrics2D compute_aero_metrics(double ref_length_cells, double cx = 0.0, double cy = 0.0) const;

    // Field queries (lattice units)
    int nx() const { return cfg_.nx; }
    int ny() const { return cfg_.ny; }
    const LBMConfig2D& config() const { return cfg_; }
    void set_inlet_velocity(double u_lat) { cfg_.u_inlet = u_lat; }

    double ux(int x, int y) const { return ux_(x, y); }
    double uy(int x, int y) const { return uy_(x, y); }
    double rho(int x, int y) const { return rho_(x, y); }
    double pressure_coeff(int x, int y) const;
    double speed(int x, int y) const;
    double vorticity(int x, int y) const;

    const Grid2D<FluidReal>& ux_grid() const { return ux_; }
    const Grid2D<FluidReal>& uy_grid() const { return uy_; }
    const Grid2D<FluidReal>& rho_grid() const { return rho_; }
    const Grid2D<std::uint8_t>& solid_grid() const { return solid_; }

private:
    void collide_and_stream();
    void apply_boundary_conditions();

    LBMConfig2D cfg_;
    double tau0_ = 0.545;
    // SoA distributions: 9 planes of size nx*ny for double-buffering
    std::vector<FluidReal> f_[9];
    std::vector<FluidReal> f_next_[9];
    Grid2D<FluidReal> rho_;
    Grid2D<FluidReal> ux_;
    Grid2D<FluidReal> uy_;
    Grid2D<std::uint8_t> solid_;
};

// -----------------------------------------------------------------------------
// 3D Lattice Boltzmann Method (D3Q19) with Smagorinsky LES
// -----------------------------------------------------------------------------
struct LBMConfig3D {
    int nx = 128;
    int ny = 48;
    int nz = 48;
    double nu_lattice = 0.02;
    double u_inlet = 0.08;
    double smagorinsky_cs = 0.16;
    bool moving_ground = true; // y = 0 ground moves at u_inlet
};

struct AeroMetrics3D {
    Vec3 force{0, 0, 0};     // (Drag, Lift, Side) in lattice units
    Vec3 moment{0, 0, 0};
    double cd = 0.0;
    double cl = 0.0;
    double cs = 0.0;
    double max_speed = 0.0;
    std::size_t solid_cells = 0;
};

class LBM3D {
public:
    explicit LBM3D(const LBMConfig3D& cfg = {});

    void reset();
    void step(int num_steps = 1);

    void clear_solids();
    void set_solid(int x, int y, int z, bool is_solid);
    bool is_solid(int x, int y, int z) const;
    void set_solid_sphere(double cx, double cy, double cz, double r);
    void set_solid_box(double x0, double y0, double z0, double x1, double y1, double z1);

    AeroMetrics3D compute_aero_metrics(double ref_area_cells2, const Vec3& ref_center = {0, 0, 0}) const;

    int nx() const { return cfg_.nx; }
    int ny() const { return cfg_.ny; }
    int nz() const { return cfg_.nz; }
    const LBMConfig3D& config() const { return cfg_; }
    void set_inlet_velocity(double u_lat) { cfg_.u_inlet = u_lat; }

    double ux(int x, int y, int z) const { return ux_(x, y, z); }
    double uy(int x, int y, int z) const { return uy_(x, y, z); }
    double uz(int x, int y, int z) const { return uz_(x, y, z); }
    double rho(int x, int y, int z) const { return rho_(x, y, z); }
    double pressure_coeff(int x, int y, int z) const;
    Vec3 velocity_trilinear(double fx, double fy, double fz) const;

    const Grid3D<FluidReal>& ux_grid() const { return ux_; }
    const Grid3D<FluidReal>& uy_grid() const { return uy_; }
    const Grid3D<FluidReal>& uz_grid() const { return uz_; }
    const Grid3D<FluidReal>& rho_grid() const { return rho_; }
    const Grid3D<std::uint8_t>& solid_grid() const { return solid_; }

private:
    void collide_and_stream();
    void apply_boundary_conditions();

    LBMConfig3D cfg_;
    double tau0_ = 0.56;
    std::vector<FluidReal> f_[19];
    std::vector<FluidReal> f_next_[19];
    Grid3D<FluidReal> rho_;
    Grid3D<FluidReal> ux_;
    Grid3D<FluidReal> uy_;
    Grid3D<FluidReal> uz_;
    Grid3D<std::uint8_t> solid_;
};

} // namespace nogravity

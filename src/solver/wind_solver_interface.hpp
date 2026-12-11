#pragma once

#include "solver/boundary_rep.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace wt {

enum class SolverQuality : int {
    Draft = 0,
    Standard = 1,
    High = 2,
    Ultra = 3
};

struct WindSolverConfig {
    int nx = 112;
    int ny = 36;
    int nz = 44;
    Float3 domain_origin{-6.5f, 0.0f, -2.5f};
    Float3 domain_size{13.0f, 4.2f, 5.0f};
    double wind_speed_ms = 33.33; // 120 km/h
    double air_density = 1.225;
    double nu_physical = 1.48e-5;
    SolverQuality quality = SolverQuality::High;
    int steps_per_tick = 2;
    bool moving_ground = true;
};

struct WindSolverTelemetry {
    double sim_time_s = 0.0;
    double reynolds_number = 0.0;
    double dynamic_pressure_pa = 0.0;
    double drag_n = 0.0;
    double lift_n = 0.0;
    double side_n = 0.0;
    double cd = 0.0;
    double cl = 0.0;
    double cs = 0.0;
    double frontal_area_m2 = 0.0;
    double max_speed_ms = 0.0;
    double steps_per_sec = 0.0;
    std::uint64_t total_steps = 0;
};

// Thread-safe snapshot of the 3D fluid velocity, pressure, and vorticity fields.
// External custom multiphysics solvers simply populate this struct.
struct FlowFieldSnapshot {
    int nx = 0, ny = 0, nz = 0;
    Float3 origin_m{-6.5f, 0.0f, -2.5f};
    Float3 size_m{13.0f, 4.2f, 5.0f};
    float dx_m = 0.1f;
    float wind_speed_ms = 33.33f;

    std::vector<float> ux;         // m/s
    std::vector<float> uy;         // m/s
    std::vector<float> uz;         // m/s
    std::vector<float> pressure_cp;// Cp = (p - p_inf) / q_inf
    std::vector<float> q_criterion;// vortex core strength (s^-2)
    std::vector<std::uint8_t> solid;

    void sample_trilinear(const Float3& world_p, Float3& out_vel, float& out_cp, float& out_q) const;
};

// Pure abstract solver interface so users can replace NoGravity with any
// external multiphysics CFD solver without touching the UI or GPU renderer.
class IWindTunnelSolver {
public:
    virtual ~IWindTunnelSolver() = default;

    virtual void configure(const WindSolverConfig& cfg) = 0;
    virtual void set_boundary(const BoundaryVolume& boundary) = 0;
    virtual void set_wind_speed(double wind_speed_ms) = 0;
    virtual void reset() = 0;
    virtual void step(int substeps) = 0;

    virtual void copy_snapshot(FlowFieldSnapshot& dst) const = 0;
    virtual WindSolverTelemetry telemetry() const = 0;
    virtual bool export_vtk(const std::string& path) const = 0;
    virtual bool export_csv_summary(const std::string& path) const = 0;
};

} // namespace wt

#pragma once

#include "nogravity/fluids/aerodynamics.hpp"
#include "solver/wind_solver_interface.hpp"
#include <memory>
#include <mutex>

namespace wt {

// Production adapter plugging NoGravity (D3Q19 Lattice Boltzmann + Smagorinsky LES)
// into the decoupled IWindTunnelSolver data pipeline.
class NoGravitySolverAdapter final : public IWindTunnelSolver {
public:
    explicit NoGravitySolverAdapter(const WindSolverConfig& cfg = {});

    void configure(const WindSolverConfig& cfg) override;
    void set_boundary(const BoundaryVolume& boundary) override;
    void set_wind_speed(double wind_speed_ms) override;
    void reset() override;
    void step(int substeps) override;

    void copy_snapshot(FlowFieldSnapshot& dst) const override;
    WindSolverTelemetry telemetry() const override;
    bool export_vtk(const std::string& path) const override;
    bool export_csv_summary(const std::string& path) const override;

private:
    void rebuild_tunnel();
    void apply_boundary_to_lbm();
    void set_wind_speed_locked(double wind_speed_ms);

    mutable std::mutex mutex_;
    WindSolverConfig cfg_;
    BoundaryVolume boundary_;
    bool has_boundary_ = false;
    std::unique_ptr<nogravity::AeroTunnel3D> tunnel_;
    std::uint64_t total_steps_ = 0;
    double steps_per_sec_ = 0.0;
};

} // namespace wt

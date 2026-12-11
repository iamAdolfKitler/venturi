#include "solver/nogravity_solver_adapter.hpp"
#include "nogravity/core/math.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>

namespace wt {

void FlowFieldSnapshot::sample_trilinear(const Float3& world_p, Float3& out_vel, float& out_cp, float& out_q) const {
    const std::size_t expected = static_cast<std::size_t>(nx) * ny * nz;
    if (nx < 2 || ny < 2 || nz < 2 || expected == 0 ||
        ux.size() != expected || uy.size() != expected || uz.size() != expected ||
        pressure_cp.size() != expected || q_criterion.size() != expected ||
        !std::isfinite(world_p.x) || !std::isfinite(world_p.y) || !std::isfinite(world_p.z)) {
        out_vel = {wind_speed_ms, 0.0f, 0.0f};
        out_cp = 0.0f;
        out_q = 0.0f;
        return;
    }

    float gx = std::clamp((world_p.x - origin_m.x) / dx_m - 0.5f, 0.0f, static_cast<float>(nx - 1) - 1e-4f);
    float gy = std::clamp((world_p.y - origin_m.y) / dx_m - 0.5f, 0.0f, static_cast<float>(ny - 1) - 1e-4f);
    float gz = std::clamp((world_p.z - origin_m.z) / dx_m - 0.5f, 0.0f, static_cast<float>(nz - 1) - 1e-4f);

    int x0 = static_cast<int>(gx), y0 = static_cast<int>(gy), z0 = static_cast<int>(gz);
    int x1 = std::min(x0 + 1, nx - 1), y1 = std::min(y0 + 1, ny - 1), z1 = std::min(z0 + 1, nz - 1);
    float tx = gx - x0, ty = gy - y0, tz = gz - z0;

    auto idx = [&](int x, int y, int z) -> std::size_t {
        return (static_cast<std::size_t>(z) * ny + y) * nx + x;
    };

    auto trilerp = [&](const std::vector<float>& arr) -> float {
        float c00 = arr[idx(x0, y0, z0)] * (1.0f - tx) + arr[idx(x1, y0, z0)] * tx;
        float c10 = arr[idx(x0, y1, z0)] * (1.0f - tx) + arr[idx(x1, y1, z0)] * tx;
        float c01 = arr[idx(x0, y0, z1)] * (1.0f - tx) + arr[idx(x1, y0, z1)] * tx;
        float c11 = arr[idx(x0, y1, z1)] * (1.0f - tx) + arr[idx(x1, y1, z1)] * tx;
        float c0 = c00 * (1.0f - ty) + c10 * ty;
        float c1 = c01 * (1.0f - ty) + c11 * ty;
        return c0 * (1.0f - tz) + c1 * tz;
    };

    out_vel = {trilerp(ux), trilerp(uy), trilerp(uz)};
    out_cp = trilerp(pressure_cp);
    out_q = trilerp(q_criterion);
}

NoGravitySolverAdapter::NoGravitySolverAdapter(const WindSolverConfig& cfg) : cfg_(cfg) {
    rebuild_tunnel();
}

void NoGravitySolverAdapter::rebuild_tunnel() {
    nogravity::WindTunnelConfig3D acfg;
    acfg.length_m = cfg_.domain_size.x;
    acfg.height_m = cfg_.domain_size.y;
    acfg.width_m = cfg_.domain_size.z;
    acfg.nx = cfg_.nx;
    acfg.ny = cfg_.ny;
    acfg.nz = cfg_.nz;
    acfg.wind_speed_ms = cfg_.wind_speed_ms;
    acfg.air_density = cfg_.air_density;
    acfg.nu_physical = cfg_.nu_physical;
    acfg.moving_ground = cfg_.moving_ground;

    // Tune Smagorinsky & lattice Mach by quality setting
    switch (cfg_.quality) {
        case SolverQuality::Draft:    acfg.u_lattice = 0.095; acfg.smagorinsky_cs = 0.18; break;
        case SolverQuality::Standard: acfg.u_lattice = 0.088; acfg.smagorinsky_cs = 0.16; break;
        case SolverQuality::High:     acfg.u_lattice = 0.082; acfg.smagorinsky_cs = 0.14; break;
        case SolverQuality::Ultra:    acfg.u_lattice = 0.075; acfg.smagorinsky_cs = 0.12; break;
    }

    tunnel_ = std::make_unique<nogravity::AeroTunnel3D>(acfg);
    total_steps_ = 0;
    if (has_boundary_) {
        apply_boundary_to_lbm();
    }
}

void NoGravitySolverAdapter::apply_boundary_to_lbm() {
    if (!tunnel_) return;
    // Direct access to LBM3D solid mask via solver
    auto& lbm = const_cast<nogravity::LBM3D&>(tunnel_->solver());
    lbm.clear_solids();
    int nx = std::min(lbm.nx(), boundary_.nx);
    int ny = std::min(lbm.ny(), boundary_.ny);
    int nz = std::min(lbm.nz(), boundary_.nz);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                if (boundary_.solid_mask(x, y, z) != 0) {
                    lbm.set_solid(x, y, z, true);
                }
            }
        }
    }
    tunnel_->finalize_geometry();
    total_steps_ = 0;
}

void NoGravitySolverAdapter::configure(const WindSolverConfig& cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    bool grid_changed = (cfg.nx != cfg_.nx || cfg.ny != cfg_.ny || cfg.nz != cfg_.nz ||
                         cfg.quality != cfg_.quality);
    cfg_ = cfg;
    if (grid_changed || !tunnel_) {
        rebuild_tunnel();
    } else {
        set_wind_speed_locked(cfg.wind_speed_ms);
    }
}

void NoGravitySolverAdapter::set_boundary(const BoundaryVolume& boundary) {
    std::lock_guard<std::mutex> lock(mutex_);
    boundary_ = boundary;
    has_boundary_ = true;
    if (boundary_.nx != cfg_.nx || boundary_.ny != cfg_.ny || boundary_.nz != cfg_.nz) {
        cfg_.nx = boundary_.nx;
        cfg_.ny = boundary_.ny;
        cfg_.nz = boundary_.nz;
        cfg_.domain_origin = boundary_.origin_m;
        cfg_.domain_size = boundary_.size_m;
        rebuild_tunnel();
    } else {
        apply_boundary_to_lbm();
    }
}

void NoGravitySolverAdapter::set_wind_speed_locked(double wind_speed_ms) {
    cfg_.wind_speed_ms = std::max(1.0, wind_speed_ms);
    // Keep LBM lattice speed constant for stability; physical scaling changes proportionally
    if (tunnel_) {
        // Re-scale only when configured speed diverges significantly
        double ratio = cfg_.wind_speed_ms / std::max(tunnel_->config().wind_speed_ms, 1.0);
        if (ratio < 0.25 || ratio > 4.0) {
            rebuild_tunnel();
        }
    }
}

void NoGravitySolverAdapter::set_wind_speed(double wind_speed_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    set_wind_speed_locked(wind_speed_ms);
}

void NoGravitySolverAdapter::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (tunnel_) {
        tunnel_->finalize_geometry();
        total_steps_ = 0;
    }
}

void NoGravitySolverAdapter::step(int substeps) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!tunnel_ || substeps <= 0) return;
    auto t0 = std::chrono::steady_clock::now();
    tunnel_->step_lattice(substeps);
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    total_steps_ += static_cast<std::uint64_t>(substeps);
    if (sec > 1e-6) {
        double inst = static_cast<double>(substeps) / sec;
        steps_per_sec_ = (steps_per_sec_ == 0.0) ? inst : (0.8 * steps_per_sec_ + 0.2 * inst);
    }
}

void NoGravitySolverAdapter::copy_snapshot(FlowFieldSnapshot& dst) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!tunnel_) return;
    const auto& lbm = tunnel_->solver();
    const int nx = lbm.nx(), ny = lbm.ny(), nz = lbm.nz();
    const std::size_t total = static_cast<std::size_t>(nx) * ny * nz;

    dst.nx = nx; dst.ny = ny; dst.nz = nz;
    dst.origin_m = cfg_.domain_origin;
    dst.size_m = cfg_.domain_size;
    dst.dx_m = static_cast<float>(tunnel_->dx_m());
    dst.wind_speed_ms = static_cast<float>(cfg_.wind_speed_ms);

    dst.ux.resize(total);
    dst.uy.resize(total);
    dst.uz.resize(total);
    dst.pressure_cp.resize(total);
    dst.q_criterion.resize(total);
    dst.solid.resize(total);

    const float vel_scale = static_cast<float>(cfg_.wind_speed_ms / tunnel_->config().u_lattice);
    const auto& ux_g = lbm.ux_grid().vec();
    const auto& uy_g = lbm.uy_grid().vec();
    const auto& uz_g = lbm.uz_grid().vec();
    const auto& sol_g = lbm.solid_grid().vec();

    for (std::size_t i = 0; i < total; ++i) {
        dst.ux[i] = ux_g[i] * vel_scale;
        dst.uy[i] = uy_g[i] * vel_scale;
        dst.uz[i] = uz_g[i] * vel_scale;
        dst.solid[i] = sol_g[i];
    }

    const float q_inv = 1.0f / static_cast<float>(std::max(0.5 * tunnel_->config().u_lattice * tunnel_->config().u_lattice, 1e-8));
    const auto& rho_g = lbm.rho_grid().vec();
    for (std::size_t i = 0; i < total; ++i) {
        dst.pressure_cp[i] = ((rho_g[i] - 1.0f) / 3.0f) * q_inv;
    }

    // Approximate Q-criterion / vorticity magnitude for turbulence boost
    const float inv_2dx = 0.5f / dst.dx_m;
    for (int z = 1; z < nz - 1; ++z) {
        for (int y = 1; y < ny - 1; ++y) {
            for (int x = 1; x < nx - 1; ++x) {
                std::size_t id = (static_cast<std::size_t>(z) * ny + y) * nx + x;
                if (dst.solid[id]) { dst.q_criterion[id] = 0.0f; continue; }
                auto g = [&](int dx, int dy, int dz, const std::vector<float>& f) {
                    return f[(static_cast<std::size_t>(z + dz) * ny + (y + dy)) * nx + (x + dx)];
                };
                float dudx = (g(1,0,0,dst.ux) - g(-1,0,0,dst.ux)) * inv_2dx;
                float dudy = (g(0,1,0,dst.ux) - g(0,-1,0,dst.ux)) * inv_2dx;
                float dudz = (g(0,0,1,dst.ux) - g(0,0,-1,dst.ux)) * inv_2dx;
                float dvdx = (g(1,0,0,dst.uy) - g(-1,0,0,dst.uy)) * inv_2dx;
                float dvdy = (g(0,1,0,dst.uy) - g(0,-1,0,dst.uy)) * inv_2dx;
                float dvdz = (g(0,0,1,dst.uy) - g(0,0,-1,dst.uy)) * inv_2dx;
                float dwdx = (g(1,0,0,dst.uz) - g(-1,0,0,dst.uz)) * inv_2dx;
                float dwdy = (g(0,1,0,dst.uz) - g(0,-1,0,dst.uz)) * inv_2dx;
                float dwdz = (g(0,0,1,dst.uz) - g(0,0,-1,dst.uz)) * inv_2dx;
                float q_val = -0.5f * (dudx*dudx + dvdy*dvdy + dwdz*dwdz + 2.0f*(dudy*dvdx + dudz*dwdx + dvdz*dwdy));
                dst.q_criterion[id] = std::max(0.0f, q_val);
            }
        }
    }
}

WindSolverTelemetry NoGravitySolverAdapter::telemetry() const {
    std::lock_guard<std::mutex> lock(mutex_);
    WindSolverTelemetry out;
    if (!tunnel_) return out;
    auto t = tunnel_->telemetry();
    double q_ratio = std::pow(cfg_.wind_speed_ms / std::max(tunnel_->config().wind_speed_ms, 0.1), 2.0);
    double v_ratio = cfg_.wind_speed_ms / std::max(tunnel_->config().wind_speed_ms, 0.1);
    out.sim_time_s = t.physical_time_s / std::max(v_ratio, 0.05);
    out.reynolds_number = t.reynolds_number * v_ratio;
    out.dynamic_pressure_pa = 0.5 * cfg_.air_density * cfg_.wind_speed_ms * cfg_.wind_speed_ms;
    out.cd = t.cd;
    out.cl = t.cl;
    out.cs = t.cs;
    out.drag_n = t.force_n.x * q_ratio;
    out.lift_n = t.force_n.y * q_ratio;
    out.side_n = t.force_n.z * q_ratio;
    out.frontal_area_m2 = t.frontal_area_m2;
    out.steps_per_sec = steps_per_sec_;
    out.total_steps = total_steps_;

    // Compute peak velocity in m/s
    const auto& lbm = tunnel_->solver();
    double max_lat = 0.0;
    const auto& ux_g = lbm.ux_grid().vec();
    const auto& uy_g = lbm.uy_grid().vec();
    const auto& uz_g = lbm.uz_grid().vec();
    for (std::size_t i = 0; i < ux_g.size(); ++i) {
        double s2 = ux_g[i]*ux_g[i] + uy_g[i]*uy_g[i] + uz_g[i]*uz_g[i];
        if (s2 > max_lat) max_lat = s2;
    }
    out.max_speed_ms = std::sqrt(max_lat) * (cfg_.wind_speed_ms / tunnel_->config().u_lattice);
    return out;
}

bool NoGravitySolverAdapter::export_vtk(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tunnel_ ? tunnel_->export_vtk(path) : false;
}

bool NoGravitySolverAdapter::export_csv_summary(const std::string& path) const {
    auto tel = telemetry();
    std::ofstream out(path);
    if (!out) return false;
    out << "metric,value,unit\n"
        << "wind_speed," << cfg_.wind_speed_ms << ",m/s\n"
        << "drag_coefficient_cd," << tel.cd << ",-\n"
        << "lift_coefficient_cl," << tel.cl << ",-\n"
        << "side_coefficient_cs," << tel.cs << ",-\n"
        << "drag_force," << tel.drag_n << ",N\n"
        << "lift_force," << tel.lift_n << ",N\n"
        << "frontal_area," << tel.frontal_area_m2 << ",m^2\n"
        << "reynolds_number," << tel.reynolds_number << ",-\n"
        << "dynamic_pressure," << tel.dynamic_pressure_pa << ",Pa\n"
        << "max_local_velocity," << tel.max_speed_ms << ",m/s\n"
        << "solver_steps," << tel.total_steps << ",steps\n";
    return true;
}

} // namespace wt

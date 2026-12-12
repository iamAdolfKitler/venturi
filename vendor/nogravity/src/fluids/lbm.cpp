#include "nogravity/fluids/lbm.hpp"
#include "nogravity/core/thread_pool.hpp"
#include <algorithm>
#include <cmath>

namespace nogravity {

namespace {

// D2Q9 constants
constexpr int kCx2[9]  = {0, 1, 0, -1, 0, 1, -1, -1, 1};
constexpr int kCy2[9]  = {0, 0, 1, 0, -1, 1, 1, -1, -1};
constexpr int kOpp2[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
constexpr double kW2[9] = {
    4.0 / 9.0,
    1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
};

inline double feq2(int q, double rho, double ux, double uy) {
    double cu = kCx2[q] * ux + kCy2[q] * uy;
    double uu = ux * ux + uy * uy;
    return kW2[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
}

// D3Q19 constants
constexpr int kCx3[19]  = {0,  1,-1, 0, 0, 0, 0,  1,-1, 1,-1,  1,-1, 1,-1,  0, 0, 0, 0};
constexpr int kCy3[19]  = {0,  0, 0, 1,-1, 0, 0,  1, 1,-1,-1,  0, 0, 0, 0,  1,-1, 1,-1};
constexpr int kCz3[19]  = {0,  0, 0, 0, 0, 1,-1,  0, 0, 0, 0,  1, 1,-1,-1,  1, 1,-1,-1};
constexpr int kOpp3[19] = {0,  2, 1, 4, 3, 6, 5, 10, 9, 8, 7, 14,13,12,11, 18,17,16,15};
constexpr double kW3[19] = {
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
};

inline double feq3(int q, double rho, double ux, double uy, double uz) {
    double cu = kCx3[q] * ux + kCy3[q] * uy + kCz3[q] * uz;
    double uu = ux * ux + uy * uy + uz * uz;
    return kW3[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
}

} // namespace

// =============================================================================
// LBM2D Implementation
// =============================================================================

LBM2D::LBM2D(const LBMConfig2D& cfg) : cfg_(cfg) {
    tau0_ = 3.0 * cfg_.nu_lattice + 0.5;
    std::size_t n = static_cast<std::size_t>(cfg_.nx) * cfg_.ny;
    for (int q = 0; q < 9; ++q) {
        f_[q].resize(n);
        f_next_[q].resize(n);
    }
    rho_.resize(cfg_.nx, cfg_.ny, 1.0f);
    ux_.resize(cfg_.nx, cfg_.ny, 0.0f);
    uy_.resize(cfg_.nx, cfg_.ny, 0.0f);
    solid_.resize(cfg_.nx, cfg_.ny, 0);
    reset();
}

void LBM2D::reset() {
    const int nx = cfg_.nx, ny = cfg_.ny;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            std::size_t idx = static_cast<std::size_t>(y) * nx + x;
            bool sol = solid_(x, y) != 0;
            double ux0 = sol ? 0.0 : cfg_.u_inlet;
            double uy0 = 0.0;
            rho_(x, y) = 1.0f;
            ux_(x, y) = static_cast<FluidReal>(ux0);
            uy_(x, y) = 0.0f;
            for (int q = 0; q < 9; ++q) {
                FluidReal feq = static_cast<FluidReal>(feq2(q, 1.0, ux0, uy0));
                f_[q][idx] = feq;
                f_next_[q][idx] = feq;
            }
        }
    }
}

void LBM2D::clear_solids() { solid_.fill(0); }

void LBM2D::set_solid(int x, int y, bool is_solid) {
    if (x >= 0 && x < cfg_.nx && y >= 0 && y < cfg_.ny) {
        solid_(x, y) = is_solid ? 1 : 0;
    }
}

bool LBM2D::is_solid(int x, int y) const {
    if (x < 0 || x >= cfg_.nx || y < 0 || y >= cfg_.ny) return false;
    return solid_(x, y) != 0;
}

void LBM2D::set_solid_circle(double cx, double cy, double r) {
    double r2 = r * r;
    int x0 = std::max(1, static_cast<int>(std::floor(cx - r)));
    int x1 = std::min(cfg_.nx - 2, static_cast<int>(std::ceil(cx + r)));
    int y0 = std::max(1, static_cast<int>(std::floor(cy - r)));
    int y1 = std::min(cfg_.ny - 2, static_cast<int>(std::ceil(cy + r)));
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            double dx = x - cx, dy = y - cy;
            if (dx * dx + dy * dy <= r2) solid_(x, y) = 1;
        }
    }
}

void LBM2D::set_solid_rect(double x0, double y0, double x1, double y1) {
    int ix0 = std::max(1, static_cast<int>(std::ceil(x0)));
    int ix1 = std::min(cfg_.nx - 2, static_cast<int>(std::floor(x1)));
    int iy0 = std::max(1, static_cast<int>(std::ceil(y0)));
    int iy1 = std::min(cfg_.ny - 2, static_cast<int>(std::floor(y1)));
    for (int y = iy0; y <= iy1; ++y) {
        for (int x = ix0; x <= ix1; ++x) solid_(x, y) = 1;
    }
}

void LBM2D::set_solid_polygon(const std::vector<Vec2>& pts) {
    if (pts.size() < 3) return;
    double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
    for (const auto& p : pts) {
        minx = std::min(minx, p.x); miny = std::min(miny, p.y);
        maxx = std::max(maxx, p.x); maxy = std::max(maxy, p.y);
    }
    int ix0 = std::max(1, static_cast<int>(std::floor(minx)));
    int ix1 = std::min(cfg_.nx - 2, static_cast<int>(std::ceil(maxx)));
    int iy0 = std::max(1, static_cast<int>(std::floor(miny)));
    int iy1 = std::min(cfg_.ny - 2, static_cast<int>(std::ceil(maxy)));

    for (int y = iy0; y <= iy1; ++y) {
        for (int x = ix0; x <= ix1; ++x) {
            bool inside = false;
            double px = x + 0.5, py = y + 0.5;
            for (std::size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++) {
                bool yi = pts[i].y > py;
                bool yj = pts[j].y > py;
                if (yi != yj) {
                    double x_int = (pts[j].x - pts[i].x) * (py - pts[i].y) / (pts[j].y - pts[i].y) + pts[i].x;
                    if (px < x_int) inside = !inside;
                }
            }
            if (inside) solid_(x, y) = 1;
        }
    }
}

void LBM2D::step(int num_steps) {
    tau0_ = 3.0 * cfg_.nu_lattice + 0.5;
    for (int s = 0; s < num_steps; ++s) {
        collide_and_stream();
        apply_boundary_conditions();
    }
}

void LBM2D::collide_and_stream() {
    const int nx = cfg_.nx;
    const int ny = cfg_.ny;
    const double tau0 = tau0_;
    const double cs = cfg_.smagorinsky_cs;
    const double cs_factor = 18.0 * std::sqrt(2.0) * cs * cs;

    // 1. Collision step (in parallel)
    ThreadPool::global().parallel_for(0, static_cast<std::size_t>(ny), [&](std::size_t yb, std::size_t ye) {
        for (int y = static_cast<int>(yb); y < static_cast<int>(ye); ++y) {
            for (int x = 0; x < nx; ++x) {
                std::size_t idx = static_cast<std::size_t>(y) * nx + x;
                if (solid_(x, y) != 0) {
                    rho_(x, y) = 1.0f;
                    ux_(x, y) = 0.0f;
                    uy_(x, y) = 0.0f;
                    continue;
                }

                double f0 = f_[0][idx], f1 = f_[1][idx], f2 = f_[2][idx];
                double f3 = f_[3][idx], f4 = f_[4][idx], f5 = f_[5][idx];
                double f6 = f_[6][idx], f7 = f_[7][idx], f8 = f_[8][idx];

                double r = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
                if (r < 1e-6) r = 1.0;
                double inv_r = 1.0 / r;
                double u = ((f1 + f5 + f8) - (f3 + f6 + f7)) * inv_r;
                double v = ((f2 + f5 + f6) - (f4 + f7 + f8)) * inv_r;

                rho_(x, y) = static_cast<FluidReal>(r);
                ux_(x, y) = static_cast<FluidReal>(u);
                uy_(x, y) = static_cast<FluidReal>(v);

                double fe[9];
                double uu = u * u + v * v;
                for (int q = 0; q < 9; ++q) {
                    double cu = kCx2[q] * u + kCy2[q] * v;
                    fe[q] = kW2[q] * r * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
                }

                double tau = tau0;
                if (cs > 0.0) {
                    // Non-equilibrium momentum flux tensor Pi_ab = sum c_ia c_ib (f_i - fe_i)
                    double pxx = 0.0, pyy = 0.0, pxy = 0.0;
                    double fvals[9] = {f0, f1, f2, f3, f4, f5, f6, f7, f8};
                    for (int q = 1; q < 9; ++q) {
                        double neq = fvals[q] - fe[q];
                        pxx += kCx2[q] * kCx2[q] * neq;
                        pyy += kCy2[q] * kCy2[q] * neq;
                        pxy += kCx2[q] * kCy2[q] * neq;
                    }
                    double pi_mag = std::sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy);
                    tau = 0.5 * (tau0 + std::sqrt(tau0 * tau0 + cs_factor * pi_mag * inv_r));
                }
                // Outlet acoustic sponge layer (last 10 cells) to absorb exiting vortices & pressure waves
                if (x >= nx - 10) {
                    double t_sp = static_cast<double>(x - (nx - 10)) / 10.0;
                    tau = std::max(tau, tau0 + 0.35 * t_sp * t_sp);
                }
                double omega = 1.0 / tau;

                double fvals[9] = {f0, f1, f2, f3, f4, f5, f6, f7, f8};
                for (int q = 0; q < 9; ++q) {
                    f_next_[q][idx] = static_cast<FluidReal>(fvals[q] - omega * (fvals[q] - fe[q]));
                }
            }
        }
    }, 8);

    // 2. Pull-scheme streaming + half-way bounce-back on solids
    ThreadPool::global().parallel_for(0, static_cast<std::size_t>(ny), [&](std::size_t yb, std::size_t ye) {
        for (int y = static_cast<int>(yb); y < static_cast<int>(ye); ++y) {
            for (int x = 0; x < nx; ++x) {
                std::size_t idx = static_cast<std::size_t>(y) * nx + x;
                if (solid_(x, y) != 0) continue;
                f_[0][idx] = f_next_[0][idx];
                for (int q = 1; q < 9; ++q) {
                    int sx = x - kCx2[q];
                    int sy = y - kCy2[q];
                    if (sx >= 0 && sx < nx && sy >= 0 && sy < ny) {
                        if (solid_(sx, sy) != 0) {
                            // Half-way bounce back
                            f_[q][idx] = f_next_[kOpp2[q]][idx];
                        } else {
                            f_[q][idx] = f_next_[q][static_cast<std::size_t>(sy) * nx + sx];
                        }
                    }
                }
            }
        }
    }, 8);
}

void LBM2D::apply_boundary_conditions() {
    const int nx = cfg_.nx;
    const int ny = cfg_.ny;
    const double u_in = cfg_.u_inlet;

    // Bottom wall (y = 0) and Top wall (y = ny - 1)
    for (int x = 1; x < nx - 1; ++x) {
        if (solid_(x, 0) == 0) {
            std::size_t idx = static_cast<std::size_t>(x);
            if (cfg_.moving_ground) {
                // Moving wall at u = (u_in, 0) using bounce-back with wall momentum
                double r = rho_(x, 0);
                f_[2][idx] = f_next_[4][idx];
                f_[5][idx] = f_next_[7][idx] + static_cast<FluidReal>(6.0 * kW2[5] * r * u_in);
                f_[6][idx] = f_next_[8][idx] - static_cast<FluidReal>(6.0 * kW2[6] * r * u_in);
            } else {
                // Stationary no-slip
                f_[2][idx] = f_next_[4][idx];
                f_[5][idx] = f_next_[7][idx];
                f_[6][idx] = f_next_[8][idx];
            }
        }

        if (solid_(x, ny - 1) == 0) {
            std::size_t idx = static_cast<std::size_t>(ny - 1) * nx + x;
            if (cfg_.free_slip_top) {
                // Specular reflection (zero normal velocity, zero tangential shear)
                f_[4][idx] = f_next_[2][idx];
                f_[7][idx] = f_next_[6][idx];
                f_[8][idx] = f_next_[5][idx];
            } else {
                f_[4][idx] = f_next_[2][idx];
                f_[7][idx] = f_next_[5][idx];
                f_[8][idx] = f_next_[6][idx];
            }
        }
    }

    // Left inlet (x = 0): Zou-He velocity inlet (u = u_in, v = 0)
    for (int y = 1; y < ny - 1; ++y) {
        if (solid_(0, y) != 0) continue;
        std::size_t idx = static_cast<std::size_t>(y) * nx;
        double f0 = f_[0][idx], f2 = f_[2][idx], f4 = f_[4][idx];
        double f3 = f_[3][idx], f6 = f_[6][idx], f7 = f_[7][idx];
        double rho_in = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - u_in);
        f_[1][idx] = static_cast<FluidReal>(f3 + (2.0 / 3.0) * rho_in * u_in);
        f_[5][idx] = static_cast<FluidReal>(f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * rho_in * u_in);
        f_[8][idx] = static_cast<FluidReal>(f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * rho_in * u_in);
    }

    // Right outlet (x = nx - 1): Zou-He fixed pressure outlet (rho_out = 1.0)
    for (int y = 1; y < ny - 1; ++y) {
        if (solid_(nx - 1, y) != 0) continue;
        std::size_t idx = static_cast<std::size_t>(y) * nx + (nx - 1);
        double f0 = f_[0][idx], f2 = f_[2][idx], f4 = f_[4][idx];
        double f1 = f_[1][idx], f5 = f_[5][idx], f8 = f_[8][idx];
        double ux_out = std::max(0.0, (f0 + f2 + f4 + 2.0 * (f1 + f5 + f8)) - 1.0);
        f_[3][idx] = static_cast<FluidReal>(f1 - (2.0 / 3.0) * ux_out);
        f_[7][idx] = static_cast<FluidReal>(f5 + 0.5 * (f2 - f4) - (1.0 / 6.0) * ux_out);
        f_[6][idx] = static_cast<FluidReal>(f8 - 0.5 * (f2 - f4) - (1.0 / 6.0) * ux_out);
    }

    // Corners (simple equilibrium / extrapolation)
    auto copy_cell = [&](int dst_x, int dst_y, int src_x, int src_y) {
        std::size_t dst = static_cast<std::size_t>(dst_y) * nx + dst_x;
        std::size_t src = static_cast<std::size_t>(src_y) * nx + src_x;
        for (int q = 0; q < 9; ++q) f_[q][dst] = f_[q][src];
    };
    copy_cell(0, 0, 1, 1);
    copy_cell(0, ny - 1, 1, ny - 2);
    copy_cell(nx - 1, 0, nx - 2, 1);
    copy_cell(nx - 1, ny - 1, nx - 2, ny - 2);
}

AeroMetrics2D LBM2D::compute_aero_metrics(double ref_length_cells, double cx, double cy) const {
    AeroMetrics2D m;
    const int nx = cfg_.nx;
    const int ny = cfg_.ny;
    double fx = 0.0, fy = 0.0, mz = 0.0;
    double max_spd = 0.0;
    std::size_t solid_cnt = 0;

    for (int y = 0; y < ny; ++y) {
        for (int x = 1; x < nx - 1; ++x) {
            if (solid_(x, y) != 0) {
                ++solid_cnt;
                continue;
            }
            double s = speed(x, y);
            if (s > max_spd) max_spd = s;
            std::size_t idx = static_cast<std::size_t>(y) * nx + x;
            for (int q = 1; q < 9; ++q) {
                // Link from fluid (x,y) to neighbor (x + cx, y + cy)
                int nx_p = x + kCx2[q];
                int ny_p = y + kCy2[q];
                if (nx_p >= 1 && nx_p < nx - 1 && ny_p >= 1 && ny_p < ny - 1 && solid_(nx_p, ny_p) != 0) {
                    // Gauge momentum exchange (subtract resting equilibrium w_q so ground-contact patches don't bias p_inf)
                    double f_star = f_next_[q][idx] - kW2[q];
                    double dfx = 2.0 * kCx2[q] * f_star;
                    double dfy = 2.0 * kCy2[q] * f_star;
                    fx += dfx;
                    fy += dfy;
                    double lx = (x + 0.5 * kCx2[q]) - cx;
                    double ly = (y + 0.5 * kCy2[q]) - cy;
                    mz += lx * dfy - ly * dfx;
                }
            }
        }
    }

    m.force_x = fx;
    m.force_y = fy;
    m.moment_z = mz;
    m.max_speed = max_spd;
    m.solid_cells = solid_cnt;

    double q_dyn = 0.5 * 1.0 * cfg_.u_inlet * cfg_.u_inlet * std::max(ref_length_cells, 1.0);
    if (q_dyn > 1e-12) {
        m.cd = fx / q_dyn;
        m.cl = fy / q_dyn;
    }
    return m;
}

double LBM2D::pressure_coeff(int x, int y) const {
    // In LBM, p = c_s^2 * rho = rho / 3.0, p_inf = 1/3
    double dp = (rho_(x, y) - 1.0) / 3.0;
    double q = 0.5 * cfg_.u_inlet * cfg_.u_inlet;
    return q > 1e-12 ? dp / q : 0.0;
}

double LBM2D::speed(int x, int y) const {
    double u = ux_(x, y), v = uy_(x, y);
    return std::sqrt(u * u + v * v);
}

double LBM2D::vorticity(int x, int y) const {
    if (x <= 0 || x >= cfg_.nx - 1 || y <= 0 || y >= cfg_.ny - 1) return 0.0;
    double dvdx = 0.5 * (uy_(x + 1, y) - uy_(x - 1, y));
    double dudy = 0.5 * (ux_(x, y + 1) - ux_(x, y - 1));
    return dvdx - dudy;
}

// =============================================================================
// LBM3D Implementation (D3Q19)
// =============================================================================

LBM3D::LBM3D(const LBMConfig3D& cfg) : cfg_(cfg) {
    tau0_ = 3.0 * cfg_.nu_lattice + 0.5;
    std::size_t n = static_cast<std::size_t>(cfg_.nx) * cfg_.ny * cfg_.nz;
    for (int q = 0; q < 19; ++q) {
        f_[q].resize(n);
        f_next_[q].resize(n);
    }
    rho_.resize(cfg_.nx, cfg_.ny, cfg_.nz, 1.0f);
    ux_.resize(cfg_.nx, cfg_.ny, cfg_.nz, 0.0f);
    uy_.resize(cfg_.nx, cfg_.ny, cfg_.nz, 0.0f);
    uz_.resize(cfg_.nx, cfg_.ny, cfg_.nz, 0.0f);
    solid_.resize(cfg_.nx, cfg_.ny, cfg_.nz, 0);
    reset();
}

void LBM3D::reset() {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    ThreadPool::global().parallel_for(0, static_cast<std::size_t>(nz), [&](std::size_t zb, std::size_t ze) {
        for (int z = static_cast<int>(zb); z < static_cast<int>(ze); ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    std::size_t idx = rho_.idx(x, y, z);
                    bool sol = solid_(x, y, z) != 0;
                    double ux0 = sol ? 0.0 : cfg_.u_inlet;
                    rho_(x, y, z) = 1.0f;
                    ux_(x, y, z) = static_cast<FluidReal>(ux0);
                    uy_(x, y, z) = 0.0f;
                    uz_(x, y, z) = 0.0f;
                    for (int q = 0; q < 19; ++q) {
                        FluidReal fe = static_cast<FluidReal>(feq3(q, 1.0, ux0, 0.0, 0.0));
                        f_[q][idx] = fe;
                        f_next_[q][idx] = fe;
                    }
                }
            }
        }
    }, 2);
}

void LBM3D::clear_solids() { solid_.fill(0); }

void LBM3D::set_solid(int x, int y, int z, bool is_solid) {
    if (x >= 0 && x < cfg_.nx && y >= 0 && y < cfg_.ny && z >= 0 && z < cfg_.nz) {
        solid_(x, y, z) = is_solid ? 1 : 0;
    }
}

bool LBM3D::is_solid(int x, int y, int z) const {
    if (x < 0 || x >= cfg_.nx || y < 0 || y >= cfg_.ny || z < 0 || z >= cfg_.nz) return false;
    return solid_(x, y, z) != 0;
}

void LBM3D::set_solid_sphere(double cx, double cy, double cz, double r) {
    double r2 = r * r;
    int x0 = std::max(1, static_cast<int>(std::floor(cx - r)));
    int x1 = std::min(cfg_.nx - 2, static_cast<int>(std::ceil(cx + r)));
    int y0 = std::max(1, static_cast<int>(std::floor(cy - r)));
    int y1 = std::min(cfg_.ny - 2, static_cast<int>(std::ceil(cy + r)));
    int z0 = std::max(1, static_cast<int>(std::floor(cz - r)));
    int z1 = std::min(cfg_.nz - 2, static_cast<int>(std::ceil(cz + r)));
    for (int z = z0; z <= z1; ++z)
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                double dx = x - cx, dy = y - cy, dz = z - cz;
                if (dx * dx + dy * dy + dz * dz <= r2) solid_(x, y, z) = 1;
            }
}

void LBM3D::set_solid_box(double x0, double y0, double z0, double x1, double y1, double z1) {
    int ix0 = std::max(1, static_cast<int>(std::ceil(x0)));
    int ix1 = std::min(cfg_.nx - 2, static_cast<int>(std::floor(x1)));
    int iy0 = std::max(1, static_cast<int>(std::ceil(y0)));
    int iy1 = std::min(cfg_.ny - 2, static_cast<int>(std::floor(y1)));
    int iz0 = std::max(1, static_cast<int>(std::ceil(z0)));
    int iz1 = std::min(cfg_.nz - 2, static_cast<int>(std::floor(z1)));
    for (int z = iz0; z <= iz1; ++z)
        for (int y = iy0; y <= iy1; ++y)
            for (int x = ix0; x <= ix1; ++x) solid_(x, y, z) = 1;
}

void LBM3D::step(int num_steps) {
    tau0_ = 3.0 * cfg_.nu_lattice + 0.5;
    for (int s = 0; s < num_steps; ++s) {
        collide_and_stream();
        apply_boundary_conditions();
    }
}

void LBM3D::collide_and_stream() {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const double tau0 = tau0_;
    const double cs = cfg_.smagorinsky_cs;
    const double cs_factor = 18.0 * std::sqrt(2.0) * cs * cs;

    // 1. Collision
    ThreadPool::global().parallel_for(0, static_cast<std::size_t>(nz), [&](std::size_t zb, std::size_t ze) {
        for (int z = static_cast<int>(zb); z < static_cast<int>(ze); ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    std::size_t idx = rho_.idx(x, y, z);
                    if (solid_(x, y, z) != 0) {
                        rho_(x, y, z) = 1.0f;
                        ux_(x, y, z) = 0.0f;
                        uy_(x, y, z) = 0.0f;
                        uz_(x, y, z) = 0.0f;
                        continue;
                    }

                    double fv[19];
                    double r = 0.0;
                    for (int q = 0; q < 19; ++q) {
                        fv[q] = f_[q][idx];
                        r += fv[q];
                    }
                    if (r < 1e-6) r = 1.0;
                    double inv_r = 1.0 / r;
                    double u = (fv[1] - fv[2] + fv[7] - fv[8] + fv[9] - fv[10] + fv[11] - fv[12] + fv[13] - fv[14]) * inv_r;
                    double v = (fv[3] - fv[4] + fv[7] + fv[8] - fv[9] - fv[10] + fv[15] - fv[16] + fv[17] - fv[18]) * inv_r;
                    double w = (fv[5] - fv[6] + fv[11] + fv[12] - fv[13] - fv[14] + fv[15] + fv[16] - fv[17] - fv[18]) * inv_r;

                    rho_(x, y, z) = static_cast<FluidReal>(r);
                    ux_(x, y, z) = static_cast<FluidReal>(u);
                    uy_(x, y, z) = static_cast<FluidReal>(v);
                    uz_(x, y, z) = static_cast<FluidReal>(w);

                    double fe[19];
                    double uu = u * u + v * v + w * w;
                    for (int q = 0; q < 19; ++q) {
                        double cu = kCx3[q] * u + kCy3[q] * v + kCz3[q] * w;
                        fe[q] = kW3[q] * r * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
                    }

                    double tau = tau0;
                    if (cs > 0.0) {
                        double pxx = 0, pyy = 0, pzz = 0, pxy = 0, pxz = 0, pyz = 0;
                        for (int q = 1; q < 19; ++q) {
                            double neq = fv[q] - fe[q];
                            pxx += kCx3[q] * kCx3[q] * neq;
                            pyy += kCy3[q] * kCy3[q] * neq;
                            pzz += kCz3[q] * kCz3[q] * neq;
                            pxy += kCx3[q] * kCy3[q] * neq;
                            pxz += kCx3[q] * kCz3[q] * neq;
                            pyz += kCy3[q] * kCz3[q] * neq;
                        }
                        double pi_mag = std::sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz));
                        tau = 0.5 * (tau0 + std::sqrt(tau0 * tau0 + cs_factor * pi_mag * inv_r));
                    }
                    if (x >= nx - 8) {
                        double t_sp = static_cast<double>(x - (nx - 8)) / 8.0;
                        tau = std::max(tau, tau0 + 0.35 * t_sp * t_sp);
                    }
                    double omega = 1.0 / tau;
                    for (int q = 0; q < 19; ++q) {
                        f_next_[q][idx] = static_cast<FluidReal>(fv[q] - omega * (fv[q] - fe[q]));
                    }
                }
            }
        }
    }, 2);

    // 2. Pull-scheme streaming + half-way bounce-back
    ThreadPool::global().parallel_for(0, static_cast<std::size_t>(nz), [&](std::size_t zb, std::size_t ze) {
        for (int z = static_cast<int>(zb); z < static_cast<int>(ze); ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    if (solid_(x, y, z) != 0) continue;
                    std::size_t idx = rho_.idx(x, y, z);
                    f_[0][idx] = f_next_[0][idx];
                    for (int q = 1; q < 19; ++q) {
                        int sx = x - kCx3[q];
                        int sy = y - kCy3[q];
                        int sz = z - kCz3[q];
                        if (sx >= 0 && sx < nx && sy >= 0 && sy < ny && sz >= 0 && sz < nz) {
                            if (solid_(sx, sy, sz) != 0) {
                                f_[q][idx] = f_next_[kOpp3[q]][idx];
                            } else {
                                f_[q][idx] = f_next_[q][rho_.idx(sx, sy, sz)];
                            }
                        }
                    }
                }
            }
        }
    }, 2);
}

void LBM3D::apply_boundary_conditions() {
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const double u_in = cfg_.u_inlet;

    // Ground (y = 0) & Top (y = ny - 1) + Side walls (z = 0, z = nz - 1)
    ThreadPool::global().parallel_for(0, static_cast<std::size_t>(nz), [&](std::size_t zb, std::size_t ze) {
        for (int z = static_cast<int>(zb); z < static_cast<int>(ze); ++z) {
            for (int x = 1; x < nx - 1; ++x) {
                // Bottom y = 0
                if (solid_(x, 0, z) == 0) {
                    std::size_t idx = rho_.idx(x, 0, z);
                    double r = rho_(x, 0, z);
                    double uw = cfg_.moving_ground ? u_in : 0.0;
                    for (int q = 1; q < 19; ++q) {
                        if (kCy3[q] == 1) {
                            f_[q][idx] = static_cast<FluidReal>(f_next_[kOpp3[q]][idx] + 6.0 * kW3[q] * r * (kCx3[q] * uw));
                        }
                    }
                }
                // Top y = ny - 1: free-slip (reflect y component)
                if (solid_(x, ny - 1, z) == 0) {
                    std::size_t idx = rho_.idx(x, ny - 1, z);
                    f_[4][idx] = f_next_[3][idx];
                    f_[9][idx] = f_next_[7][idx];
                    f_[10][idx] = f_next_[8][idx];
                    f_[16][idx] = f_next_[15][idx];
                    f_[18][idx] = f_next_[17][idx];
                }
            }
        }
    }, 2);

    // Side walls z = 0 and z = nz - 1: free-slip
    for (int y = 1; y < ny - 1; ++y) {
        for (int x = 1; x < nx - 1; ++x) {
            std::size_t idx0 = rho_.idx(x, y, 0);
            f_[5][idx0] = f_next_[6][idx0];
            f_[11][idx0] = f_next_[13][idx0];
            f_[12][idx0] = f_next_[14][idx0];
            f_[15][idx0] = f_next_[17][idx0];
            f_[16][idx0] = f_next_[18][idx0];

            std::size_t idx1 = rho_.idx(x, y, nz - 1);
            f_[6][idx1] = f_next_[5][idx1];
            f_[13][idx1] = f_next_[11][idx1];
            f_[14][idx1] = f_next_[12][idx1];
            f_[17][idx1] = f_next_[15][idx1];
            f_[18][idx1] = f_next_[16][idx1];
        }
    }

    // Inlet x = 0 (regularized mass-conserving Zou-He inlet at u = u_in) & Outlet x = nx - 1
    ThreadPool::global().parallel_for(0, static_cast<std::size_t>(nz), [&](std::size_t zb, std::size_t ze) {
        for (int z = static_cast<int>(zb); z < static_cast<int>(ze); ++z) {
            for (int y = 0; y < ny; ++y) {
                if (solid_(0, y, z) == 0) {
                    std::size_t idx = rho_.idx(0, y, z);
                    double s0 = 0.0, s_neg = 0.0;
                    for (int q = 0; q < 19; ++q) {
                        if (kCx3[q] == 0) s0 += f_[q][idx];
                        else if (kCx3[q] == -1) s_neg += f_[q][idx];
                    }
                    double rho_in = (s0 + 2.0 * s_neg) / (1.0 - u_in);
                    for (int q = 0; q < 19; ++q) {
                        if (kCx3[q] == 1) {
                            double fe_q = feq3(q, rho_in, u_in, 0.0, 0.0);
                            double fe_opp = feq3(kOpp3[q], rho_in, u_in, 0.0, 0.0);
                            f_[q][idx] = static_cast<FluidReal>(fe_q + (f_[kOpp3[q]][idx] - fe_opp));
                        }
                    }
                }
                if (solid_(nx - 1, y, z) == 0) {
                    std::size_t idx = rho_.idx(nx - 1, y, z);
                    double s0 = 0.0, s_pos = 0.0;
                    for (int q = 0; q < 19; ++q) {
                        if (kCx3[q] == 0) s0 += f_[q][idx];
                        else if (kCx3[q] == 1) s_pos += f_[q][idx];
                    }
                    double ux_out = std::max(0.0, (s0 + 2.0 * s_pos) - 1.0);
                    for (int q = 0; q < 19; ++q) {
                        if (kCx3[q] == -1) {
                            double fe_q = feq3(q, 1.0, ux_out, 0.0, 0.0);
                            double fe_opp = feq3(kOpp3[q], 1.0, ux_out, 0.0, 0.0);
                            f_[q][idx] = static_cast<FluidReal>(fe_q + (f_[kOpp3[q]][idx] - fe_opp));
                        }
                    }
                }
            }
        }
    }, 2);
}

AeroMetrics3D LBM3D::compute_aero_metrics(double ref_area_cells2, const Vec3& ref_center) const {
    AeroMetrics3D m;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    double fx = 0, fy = 0, fz = 0, mx = 0, my = 0, mz = 0;
    double max_spd = 0;
    std::size_t solid_cnt = 0;

    for (int z = 1; z < nz - 1; ++z) {
        for (int y = 0; y < ny - 1; ++y) {
            for (int x = 1; x < nx - 1; ++x) {
                if (solid_(x, y, z) != 0) {
                    ++solid_cnt;
                    continue;
                }
                double u = ux_(x, y, z), v = uy_(x, y, z), w = uz_(x, y, z);
                double spd = std::sqrt(u * u + v * v + w * w);
                if (spd > max_spd) max_spd = spd;
                std::size_t idx = rho_.idx(x, y, z);
                for (int q = 1; q < 19; ++q) {
                    int nx_p = x + kCx3[q];
                    int ny_p = y + kCy3[q];
                    int nz_p = z + kCz3[q];
                    if (nx_p >= 1 && nx_p < nx - 1 && ny_p >= 1 && ny_p < ny - 1 && nz_p >= 1 && nz_p < nz - 1) {
                        if (solid_(nx_p, ny_p, nz_p) != 0) {
                            double fs = f_next_[q][idx] - kW3[q];
                            double dfx = 2.0 * kCx3[q] * fs;
                            double dfy = 2.0 * kCy3[q] * fs;
                            double dfz = 2.0 * kCz3[q] * fs;
                            fx += dfx; fy += dfy; fz += dfz;
                            double rx = (x + 0.5 * kCx3[q]) - ref_center.x;
                            double ry = (y + 0.5 * kCy3[q]) - ref_center.y;
                            double rz = (z + 0.5 * kCz3[q]) - ref_center.z;
                            mx += ry * dfz - rz * dfy;
                            my += rz * dfx - rx * dfz;
                            mz += rx * dfy - ry * dfx;
                        }
                    }
                }
            }
        }
    }

    m.force = {fx, fy, fz};
    m.moment = {mx, my, mz};
    m.max_speed = max_spd;
    m.solid_cells = solid_cnt;
    double q_dyn = 0.5 * 1.0 * cfg_.u_inlet * cfg_.u_inlet * std::max(ref_area_cells2, 1.0);
    if (q_dyn > 1e-12) {
        m.cd = fx / q_dyn;
        m.cl = fy / q_dyn;
        m.cs = fz / q_dyn;
    }
    return m;
}

double LBM3D::pressure_coeff(int x, int y, int z) const {
    double dp = (rho_(x, y, z) - 1.0) / 3.0;
    double q = 0.5 * cfg_.u_inlet * cfg_.u_inlet;
    return q > 1e-12 ? dp / q : 0.0;
}

Vec3 LBM3D::velocity_trilinear(double fx, double fy, double fz) const {
    return {
        static_cast<Real>(ux_.sample_trilinear(fx, fy, fz)),
        static_cast<Real>(uy_.sample_trilinear(fx, fy, fz)),
        static_cast<Real>(uz_.sample_trilinear(fx, fy, fz))
    };
}

} // namespace nogravity

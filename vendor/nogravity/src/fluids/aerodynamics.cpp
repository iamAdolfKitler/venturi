#include "nogravity/fluids/aerodynamics.hpp"
#include "nogravity/core/math.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>

namespace nogravity {

namespace {

LBMConfig2D make_lbm2_cfg(const WindTunnelConfig2D& cfg, double& dx_out, double& dt_out) {
    dx_out = cfg.length_m / static_cast<double>(cfg.nx);
    dt_out = dx_out * (cfg.u_lattice / std::max(cfg.wind_speed_ms, 0.1));
    // Physical nu -> lattice nu = nu_phys * dt / dx^2; clamp >= 0.008 with LES handling subgrid turbulence
    double nu_lat = std::max(0.015, cfg.nu_physical * dt_out / (dx_out * dx_out));
    LBMConfig2D lcfg;
    lcfg.nx = cfg.nx;
    lcfg.ny = cfg.ny;
    lcfg.nu_lattice = nu_lat;
    lcfg.u_inlet = cfg.u_lattice;
    lcfg.smagorinsky_cs = cfg.smagorinsky_cs;
    lcfg.moving_ground = cfg.moving_ground;
    lcfg.free_slip_top = true;
    return lcfg;
}

LBMConfig3D make_lbm3_cfg(const WindTunnelConfig3D& cfg, double& dx_out, double& dt_out) {
    dx_out = cfg.length_m / static_cast<double>(cfg.nx);
    dt_out = dx_out * (cfg.u_lattice / std::max(cfg.wind_speed_ms, 0.1));
    double nu_lat = std::max(0.015, cfg.nu_physical * dt_out / (dx_out * dx_out));
    LBMConfig3D lcfg;
    lcfg.nx = cfg.nx;
    lcfg.ny = cfg.ny;
    lcfg.nz = cfg.nz;
    lcfg.nu_lattice = nu_lat;
    lcfg.u_inlet = cfg.u_lattice;
    lcfg.smagorinsky_cs = cfg.smagorinsky_cs;
    lcfg.moving_ground = cfg.moving_ground;
    return lcfg;
}

void jet_colormap(double t, std::uint8_t& r, std::uint8_t& g, std::uint8_t& b) {
    t = math::clamp(t, 0.0, 1.0);
    // Smooth turbo-like colormap
    double rv = math::clamp(1.5 - std::abs(4.0 * t - 3.0), 0.0, 1.0);
    double gv = math::clamp(1.5 - std::abs(4.0 * t - 2.0), 0.0, 1.0);
    double bv = math::clamp(1.5 - std::abs(4.0 * t - 1.0), 0.0, 1.0);
    r = static_cast<std::uint8_t>(rv * 255.0);
    g = static_cast<std::uint8_t>(gv * 255.0);
    b = static_cast<std::uint8_t>(bv * 255.0);
}

} // namespace

// =============================================================================
// AeroTunnel2D
// =============================================================================

AeroTunnel2D::AeroTunnel2D(const WindTunnelConfig2D& cfg)
    : cfg_(cfg),
      dx_m_(cfg.length_m / static_cast<double>(cfg.nx)),
      dt_s_(dx_m_ * (cfg.u_lattice / std::max(cfg.wind_speed_ms, 0.1))),
      lbm_(make_lbm2_cfg(cfg, dx_m_, dt_s_)) {}

void AeroTunnel2D::clear_body() {
    lbm_.clear_solids();
    total_steps_ = 0;
    cd_avg_ = 0.0;
    cl_avg_ = 0.0;
    avg_init_ = false;
}

void AeroTunnel2D::add_car_profile(CarBodyStyle style, double x_front_m, double length_m,
                                   double height_m, double ground_clearance_m,
                                   double ahmed_slant_deg)
{
    ref_length_m_ = length_m;
    ref_height_m_ = height_m;
    double inv_dx = 1.0 / dx_m_;
    double x0 = x_front_m;
    double y0 = ground_clearance_m;
    double L = length_m;
    double H = height_m;

    std::vector<Vec2> poly;
    if (style == CarBodyStyle::AhmedBody) {
        // Classic Ahmed bluff body with front rounding & angled rear slant
        double slant_rad = math::deg_to_rad(math::clamp(ahmed_slant_deg, 5.0, 60.0));
        double slant_dx = std::min(0.28 * L, (0.55 * H) / std::tan(slant_rad));
        double front_r = 0.22 * H;
        poly = {
            {x0 + front_r, y0},
            {x0 + L, y0},
            {x0 + L, y0 + H - slant_dx * std::tan(slant_rad)},
            {x0 + L - slant_dx, y0 + H},
            {x0 + front_r, y0 + H},
            {x0 + 0.04 * L, y0 + 0.85 * H},
            {x0, y0 + 0.50 * H},
            {x0 + 0.04 * L, y0 + 0.15 * H}
        };
    } else if (style == CarBodyStyle::Sedan) {
        poly = {
            {x0 + 0.04 * L, y0},
            {x0 + 0.96 * L, y0},
            {x0 + L,        y0 + 0.22 * H},
            {x0 + 0.98 * L, y0 + 0.56 * H},
            {x0 + 0.84 * L, y0 + 0.62 * H},
            {x0 + 0.68 * L, y0 + 0.98 * H},
            {x0 + 0.42 * L, y0 + H},
            {x0 + 0.26 * L, y0 + 0.60 * H},
            {x0 + 0.04 * L, y0 + 0.46 * H},
            {x0,            y0 + 0.24 * H}
        };
    } else if (style == CarBodyStyle::Fastback) {
        poly = {
            {x0 + 0.03 * L, y0},
            {x0 + 0.94 * L, y0},
            {x0 + L,        y0 + 0.14 * H}, // rear diffuser kick
            {x0 + L,        y0 + 0.52 * H},
            {x0 + 0.92 * L, y0 + 0.64 * H},
            {x0 + 0.58 * L, y0 + 0.98 * H},
            {x0 + 0.40 * L, y0 + H},
            {x0 + 0.24 * L, y0 + 0.54 * H},
            {x0 + 0.03 * L, y0 + 0.36 * H},
            {x0,            y0 + 0.12 * H}
        };
    } else { // SportsGT (low nose, front splitter, rear diffuser, rear wing)
        poly = {
            {x0,            y0},
            {x0 + 0.86 * L, y0},
            {x0 + L,        y0 + 0.16 * H}, // Venturi diffuser
            {x0 + 0.98 * L, y0 + 0.50 * H},
            {x0 + 0.60 * L, y0 + 0.95 * H},
            {x0 + 0.42 * L, y0 + H},
            {x0 + 0.24 * L, y0 + 0.52 * H},
            {x0 + 0.03 * L, y0 + 0.32 * H},
            {x0,            y0 + 0.10 * H}
        };
    }

    std::vector<Vec2> grid_poly;
    grid_poly.reserve(poly.size());
    for (const auto& p : poly) {
        grid_poly.push_back({p.x * inv_dx, p.y * inv_dx});
    }
    lbm_.set_solid_polygon(grid_poly);

    if (style == CarBodyStyle::SportsGT) {
        // Add rear wing element above tail
        add_naca_airfoil("4412", x0 + 0.90 * L, y0 + 0.88 * H, 0.14 * L, -12.0);
    }

    body_cx_cells_ = (x0 + 0.5 * L) * inv_dx;
    body_cy_cells_ = (y0 + 0.5 * H) * inv_dx;
}

void AeroTunnel2D::add_naca_airfoil(const std::string& naca4, double x_le_m, double y_m,
                                    double chord_m, double aoa_deg)
{
    double m = (naca4.size() >= 1 && naca4[0] >= '0' && naca4[0] <= '9') ? (naca4[0] - '0') * 0.01 : 0.02;
    double p = (naca4.size() >= 2 && naca4[1] >= '0' && naca4[1] <= '9') ? (naca4[1] - '0') * 0.1 : 0.4;
    double t = (naca4.size() >= 4) ? std::stoi(naca4.substr(2, 2)) * 0.01 : 0.12;

    double aoa = math::deg_to_rad(aoa_deg);
    double ca = std::cos(-aoa), sa = std::sin(-aoa);
    constexpr int N = 40;
    std::vector<Vec2> upper, lower;
    for (int i = 0; i <= N; ++i) {
        double beta = kPi * i / N;
        double xc = 0.5 * (1.0 - std::cos(beta));
        double yt = 5.0 * t * (0.2969 * std::sqrt(xc) - 0.1260 * xc - 0.3516 * xc * xc
                             + 0.2843 * xc * xc * xc - 0.1015 * xc * xc * xc * xc);
        double yc = 0.0, dyc = 0.0;
        if (m > 0.0 && p > 0.0 && p < 1.0) {
            if (xc < p) {
                yc = (m / (p * p)) * (2.0 * p * xc - xc * xc);
                dyc = (2.0 * m / (p * p)) * (p - xc);
            } else {
                yc = (m / ((1.0 - p) * (1.0 - p))) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc * xc);
                dyc = (2.0 * m / ((1.0 - p) * (1.0 - p))) * (p - xc);
            }
        }
        double theta = std::atan(dyc);
        double xu = xc - yt * std::sin(theta), yu = yc + yt * std::cos(theta);
        double xl = xc + yt * std::sin(theta), yl = yc - yt * std::cos(theta);

        auto to_grid = [&](double lx, double ly) -> Vec2 {
            double px = x_le_m + chord_m * (lx * ca - ly * sa);
            double py = y_m + chord_m * (lx * sa + ly * ca);
            return {px / dx_m_, py / dx_m_};
        };
        upper.push_back(to_grid(xu, yu));
        lower.push_back(to_grid(xl, yl));
    }
    std::vector<Vec2> poly = upper;
    for (int i = N - 1; i >= 1; --i) poly.push_back(lower[i]);
    lbm_.set_solid_polygon(poly);
    ref_length_m_ = chord_m;
    body_cx_cells_ = (x_le_m + 0.5 * chord_m) / dx_m_;
    body_cy_cells_ = y_m / dx_m_;
}

void AeroTunnel2D::add_polygon_m(const std::vector<Vec2>& pts_m, double ref_height_m) {
    std::vector<Vec2> grid_pts;
    grid_pts.reserve(pts_m.size());
    double cx = 0, cy = 0;
    for (const auto& p : pts_m) {
        grid_pts.push_back({p.x / dx_m_, p.y / dx_m_});
        cx += p.x / dx_m_;
        cy += p.y / dx_m_;
    }
    lbm_.set_solid_polygon(grid_pts);
    ref_height_m_ = ref_height_m;
    if (!pts_m.empty()) {
        body_cx_cells_ = cx / pts_m.size();
        body_cy_cells_ = cy / pts_m.size();
    }
}

void AeroTunnel2D::finalize_geometry() {
    lbm_.reset();
    total_steps_ = 0;
    cd_avg_ = 0.0;
    cl_avg_ = 0.0;
    avg_init_ = false;
}

void AeroTunnel2D::step_lattice(int steps) {
    int remaining = steps;
    while (remaining > 0) {
        int chunk = std::min(remaining, 25);
        lbm_.step(chunk);
        total_steps_ += static_cast<std::uint64_t>(chunk);
        remaining -= chunk;

        double ref_h_cells = ref_height_m_ / dx_m_;
        AeroMetrics2D lm = lbm_.compute_aero_metrics(ref_h_cells, body_cx_cells_, body_cy_cells_);
        if (!avg_init_ || total_steps_ <= 200) {
            cd_avg_ = lm.cd;
            cl_avg_ = lm.cl;
            avg_init_ = true;
        } else {
            cd_avg_ = 0.92 * cd_avg_ + 0.08 * lm.cd;
            cl_avg_ = 0.92 * cl_avg_ + 0.08 * lm.cl;
        }
    }
}

void AeroTunnel2D::step_seconds(double physical_dt) {
    int n = std::max(1, static_cast<int>(std::llround(physical_dt / dt_s_)));
    step_lattice(n);
}

AeroTelemetry2D AeroTunnel2D::telemetry() const {
    AeroTelemetry2D t;
    t.physical_time_s = total_steps_ * dt_s_;
    t.reynolds_number = cfg_.wind_speed_ms * ref_length_m_ / cfg_.nu_physical;
    t.dynamic_pressure_pa = 0.5 * cfg_.air_density * cfg_.wind_speed_ms * cfg_.wind_speed_ms;
    double ref_h_cells = ref_height_m_ / dx_m_;
    AeroMetrics2D lm = lbm_.compute_aero_metrics(ref_h_cells, body_cx_cells_, body_cy_cells_);
    t.cd_instant = lm.cd;
    t.cl_instant = lm.cl;
    t.cd = avg_init_ ? cd_avg_ : lm.cd;
    t.cl = avg_init_ ? cl_avg_ : lm.cl;
    t.drag_n_per_m = t.cd * t.dynamic_pressure_pa * ref_height_m_;
    t.lift_n_per_m = t.cl * t.dynamic_pressure_pa * ref_height_m_;
    t.max_speed_ms = lm.max_speed * (cfg_.wind_speed_ms / cfg_.u_lattice);
    return t;
}

Vec2 AeroTunnel2D::velocity_ms(double x_m, double y_m) const {
    double gx = x_m / dx_m_;
    double gy = y_m / dx_m_;
    double scale = cfg_.wind_speed_ms / cfg_.u_lattice;
    return {
        lbm_.ux_grid().sample_bilinear(gx, gy) * scale,
        lbm_.uy_grid().sample_bilinear(gx, gy) * scale
    };
}

double AeroTunnel2D::pressure_coeff(double x_m, double y_m) const {
    int gx = math::clamp(static_cast<int>(x_m / dx_m_), 0, lbm_.nx() - 1);
    int gy = math::clamp(static_cast<int>(y_m / dx_m_), 0, lbm_.ny() - 1);
    return lbm_.pressure_coeff(gx, gy);
}

double AeroTunnel2D::vorticity_s_inv(double x_m, double y_m) const {
    int gx = math::clamp(static_cast<int>(x_m / dx_m_), 1, lbm_.nx() - 2);
    int gy = math::clamp(static_cast<int>(y_m / dx_m_), 1, lbm_.ny() - 2);
    return lbm_.vorticity(gx, gy) / dt_s_;
}

bool AeroTunnel2D::is_solid(double x_m, double y_m) const {
    int gx = static_cast<int>(x_m / dx_m_);
    int gy = static_cast<int>(y_m / dx_m_);
    return lbm_.is_solid(gx, gy);
}

std::vector<std::vector<Vec2>> AeroTunnel2D::compute_streamlines(
    const std::vector<Vec2>& seeds_m, int max_steps, double ds_m) const
{
    std::vector<std::vector<Vec2>> lines;
    lines.reserve(seeds_m.size());
    const double max_x = cfg_.nx * dx_m_;
    const double max_y = cfg_.ny * dx_m_;

    for (const auto& seed : seeds_m) {
        std::vector<Vec2> line;
        Vec2 p = seed;
        for (int s = 0; s < max_steps; ++s) {
            if (p.x < 0.0 || p.x >= max_x || p.y < 0.0 || p.y >= max_y) break;
            if (is_solid(p.x, p.y)) break;
            line.push_back(p);

            auto dir = [&](const Vec2& q) -> Vec2 {
                Vec2 v = velocity_ms(q.x, q.y);
                double len = v.length();
                return len > 1e-6 ? (v / len) : Vec2{0, 0};
            };
            Vec2 k1 = dir(p);
            if (k1.length_sq() < 1e-12) break;
            Vec2 k2 = dir(p + 0.5 * ds_m * k1);
            Vec2 k3 = dir(p + 0.5 * ds_m * k2);
            Vec2 k4 = dir(p + ds_m * k3);
            p += (ds_m / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

bool AeroTunnel2D::export_vtk(const std::string& path) const {
    std::ofstream out(path);
    if (!out) return false;
    const int nx = lbm_.nx(), ny = lbm_.ny();
    const double scale = cfg_.wind_speed_ms / cfg_.u_lattice;

    out << "# vtk DataFile Version 3.0\nNoGravity 2D Aero Field\nASCII\n"
        << "DATASET STRUCTURED_POINTS\n"
        << "DIMENSIONS " << nx << " " << ny << " 1\n"
        << "ORIGIN 0 0 0\n"
        << "SPACING " << dx_m_ << " " << dx_m_ << " " << dx_m_ << "\n"
        << "POINT_DATA " << (nx * ny) << "\n";

    out << "VECTORS velocity float\n";
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x)
            out << (lbm_.ux(x, y) * scale) << " " << (lbm_.uy(x, y) * scale) << " 0\n";

    out << "SCALARS pressure_coeff float 1\nLOOKUP_TABLE default\n";
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x)
            out << lbm_.pressure_coeff(x, y) << "\n";

    out << "SCALARS vorticity float 1\nLOOKUP_TABLE default\n";
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x)
            out << (lbm_.vorticity(x, y) / dt_s_) << "\n";

    out << "SCALARS solid int 1\nLOOKUP_TABLE default\n";
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x)
            out << (lbm_.is_solid(x, y) ? 1 : 0) << "\n";

    return true;
}

bool AeroTunnel2D::export_ppm(const std::string& path, int mode) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const int nx = lbm_.nx(), ny = lbm_.ny();
    out << "P6\n" << nx << " " << ny << "\n255\n";
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(nx) * ny * 3);

    for (int y = 0; y < ny; ++y) {
        int img_y = ny - 1 - y; // Top-down image
        for (int x = 0; x < nx; ++x) {
            std::size_t p = (static_cast<std::size_t>(img_y) * nx + x) * 3;
            if (lbm_.is_solid(x, y)) {
                rgb[p] = 35; rgb[p + 1] = 38; rgb[p + 2] = 44;
                continue;
            }
            double val = 0.0;
            if (mode == 0) {
                val = lbm_.speed(x, y) / (1.6 * cfg_.u_lattice);
            } else if (mode == 1) {
                val = 0.5 + lbm_.vorticity(x, y) / (0.04 * cfg_.u_lattice);
            } else {
                val = 0.5 + 0.35 * lbm_.pressure_coeff(x, y);
            }
            jet_colormap(val, rgb[p], rgb[p + 1], rgb[p + 2]);
        }
    }
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return true;
}

// =============================================================================
// TriangleMesh & AeroTunnel3D
// =============================================================================

bool TriangleMesh::load_stl(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;

    in.seekg(0, std::ios::end);
    std::streamsize fsize = in.tellg();
    in.seekg(0, std::ios::beg);
    if (fsize < 84) return false;

    char header[80]{};
    in.read(header, 80);
    std::uint32_t tri_count = 0;
    in.read(reinterpret_cast<char*>(&tri_count), 4);

    vertices.clear();
    indices.clear();

    // Check if binary STL size matches 84 + 50 * tri_count
    if (static_cast<std::streamsize>(84 + static_cast<std::uint64_t>(tri_count) * 50) == fsize) {
        vertices.reserve(tri_count * 3);
        indices.reserve(tri_count * 3);
        for (std::uint32_t i = 0; i < tri_count; ++i) {
            float buf[12];
            std::uint16_t attr = 0;
            in.read(reinterpret_cast<char*>(buf), 48);
            in.read(reinterpret_cast<char*>(&attr), 2);
            std::uint32_t base = static_cast<std::uint32_t>(vertices.size());
            vertices.push_back({buf[3], buf[4], buf[5]});
            vertices.push_back({buf[6], buf[7], buf[8]});
            vertices.push_back({buf[9], buf[10], buf[11]});
            indices.push_back(base);
            indices.push_back(base + 1);
            indices.push_back(base + 2);
        }
        return true;
    }

    // Fallback: ASCII STL
    in.seekg(0, std::ios::beg);
    std::string line, tok;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        iss >> tok;
        if (tok == "vertex") {
            double x, y, z;
            if (iss >> x >> y >> z) {
                indices.push_back(static_cast<std::uint32_t>(vertices.size()));
                vertices.push_back({x, y, z});
            }
        }
    }
    return indices.size() >= 3;
}

AABB TriangleMesh::compute_aabb() const {
    if (vertices.empty()) return {};
    AABB box{vertices[0], vertices[0]};
    for (const auto& v : vertices) {
        box.min.x = std::min(box.min.x, v.x);
        box.min.y = std::min(box.min.y, v.y);
        box.min.z = std::min(box.min.z, v.z);
        box.max.x = std::max(box.max.x, v.x);
        box.max.y = std::max(box.max.y, v.y);
        box.max.z = std::max(box.max.z, v.z);
    }
    return box;
}

void TriangleMesh::translate(const Vec3& offset) {
    for (auto& v : vertices) v += offset;
}

void TriangleMesh::scale(double factor) {
    for (auto& v : vertices) v *= factor;
}

AeroTunnel3D::AeroTunnel3D(const WindTunnelConfig3D& cfg)
    : cfg_(cfg),
      dx_m_(cfg.length_m / static_cast<double>(cfg.nx)),
      dt_s_(dx_m_ * (cfg.u_lattice / std::max(cfg.wind_speed_ms, 0.1))),
      lbm_(make_lbm3_cfg(cfg, dx_m_, dt_s_)) {}

void AeroTunnel3D::clear_body() {
    lbm_.clear_solids();
    total_steps_ = 0;
    cd_avg_ = 0.0;
    cl_avg_ = 0.0;
    cs_avg_ = 0.0;
    avg_init_ = false;
}

void AeroTunnel3D::add_car_sdf(CarBodyStyle style, double x_front_m, double length_m,
                               double width_m, double height_m, double ground_clearance_m)
{
    ref_length_m_ = length_m;
    const double inv_dx = 1.0 / dx_m_;
    const double z_mid = 0.5 * cfg_.width_m;
    const double hw = 0.5 * width_m;

    for (int z = 1; z < cfg_.nz - 1; ++z) {
        double wz = (z + 0.5) * dx_m_;
        double dz_rel = std::abs(wz - z_mid) / hw;
        if (dz_rel > 1.0) continue;

        for (int x = 1; x < cfg_.nx - 1; ++x) {
            double wx = (x + 0.5) * dx_m_;
            double u = (wx - x_front_m) / length_m;
            if (u < 0.0 || u > 1.0) continue;

            // Side taper near nose & tail (planform rounding)
            double side_limit = 1.0;
            if (style != CarBodyStyle::AhmedBody) {
                if (u < 0.15) side_limit = 0.72 + 0.28 * std::sin((u / 0.15) * kHalfPi);
                else if (u > 0.88) side_limit = 0.82 + 0.18 * std::cos(((u - 0.88) / 0.12) * kHalfPi);
            }
            if (dz_rel > side_limit) continue;

            // Upper roofline curve h_top(u) normalized [0, 1]
            double h_top = 1.0;
            double h_bot = 0.0;
            if (style == CarBodyStyle::AhmedBody) {
                if (u < 0.08) h_top = 0.65 + 0.35 * std::sin((u / 0.08) * kHalfPi);
                else if (u > 0.75) h_top = 1.0 - 0.45 * ((u - 0.75) / 0.25);
            } else if (style == CarBodyStyle::Sedan) {
                if (u < 0.05) h_top = 0.42;
                else if (u < 0.26) h_top = 0.44 + 0.12 * ((u - 0.05) / 0.21);
                else if (u < 0.42) h_top = 0.56 + 0.44 * ((u - 0.26) / 0.16);
                else if (u < 0.68) h_top = 1.0;
                else if (u < 0.84) h_top = 1.0 - 0.38 * ((u - 0.68) / 0.16);
                else h_top = 0.62 - 0.06 * ((u - 0.84) / 0.16);
            } else { // Fastback / SportsGT
                if (u < 0.04) h_top = 0.30;
                else if (u < 0.24) h_top = 0.32 + 0.18 * ((u - 0.04) / 0.20);
                else if (u < 0.44) h_top = 0.50 + 0.50 * std::sin(((u - 0.24) / 0.20) * kHalfPi);
                else if (u < 0.56) h_top = 1.0;
                else h_top = 1.0 - 0.52 * ((u - 0.56) / 0.44);
                // Rear diffuser kickup
                if (u > 0.85) h_bot = 0.16 * ((u - 0.85) / 0.15);
            }

            // Greenhouse tumblehome (cabin narrower at top)
            if (style != CarBodyStyle::AhmedBody && h_top > 0.55) {
                double cabin_limit = 0.80;
                if (dz_rel > cabin_limit) h_top = std::min(h_top, 0.55);
            }

            double y_bot_m = ground_clearance_m + h_bot * height_m;
            double y_top_m = ground_clearance_m + h_top * height_m;
            int y0 = std::max(1, static_cast<int>(std::ceil(y_bot_m * inv_dx)));
            int y1 = std::min(cfg_.ny - 2, static_cast<int>(std::floor(y_top_m * inv_dx)));
            for (int y = y0; y <= y1; ++y) {
                lbm_.set_solid(x, y, z, true);
            }
        }
    }

    body_center_cells_ = {
        (x_front_m + 0.5 * length_m) * inv_dx,
        (ground_clearance_m + 0.5 * height_m) * inv_dx,
        z_mid * inv_dx
    };
    frontal_area_m2_ = compute_frontal_area_m2();
}

void AeroTunnel3D::voxelize_mesh(const TriangleMesh& mesh) {
    if (mesh.indices.size() < 3) return;
    AABB box = mesh.compute_aabb();
    ref_length_m_ = std::max(0.1, box.max.x - box.min.x);
    double inv_dx = 1.0 / dx_m_;

    int y0 = std::max(1, static_cast<int>(std::floor(box.min.y * inv_dx)));
    int y1 = std::min(cfg_.ny - 2, static_cast<int>(std::ceil(box.max.y * inv_dx)));
    int z0 = std::max(1, static_cast<int>(std::floor(box.min.z * inv_dx)));
    int z1 = std::min(cfg_.nz - 2, static_cast<int>(std::ceil(box.max.z * inv_dx)));

    std::vector<double> x_hits;
    const std::size_t n_tris = mesh.indices.size() / 3;

    // 2D ray-parity voxelizer along +X for each (y, z) column
    for (int z = z0; z <= z1; ++z) {
        double wz = (z + 0.5) * dx_m_;
        for (int y = y0; y <= y1; ++y) {
            double wy = (y + 0.5) * dx_m_;
            x_hits.clear();
            for (std::size_t t = 0; t < n_tris; ++t) {
                const Vec3& a = mesh.vertices[mesh.indices[3 * t + 0]];
                const Vec3& b = mesh.vertices[mesh.indices[3 * t + 1]];
                const Vec3& c = mesh.vertices[mesh.indices[3 * t + 2]];

                // 2D barycentric test in YZ plane
                double y1_t = b.y - a.y, z1_t = b.z - a.z;
                double y2_t = c.y - a.y, z2_t = c.z - a.z;
                double det = y1_t * z2_t - z1_t * y2_t;
                if (std::abs(det) < 1e-14) continue;
                double py = wy - a.y, pz = wz - a.z;
                double u = (py * z2_t - pz * y2_t) / det;
                double v = (y1_t * pz - z1_t * py) / det;
                if (u >= 0.0 && v >= 0.0 && (u + v) <= 1.0) {
                    double hx = a.x + u * (b.x - a.x) + v * (c.x - a.x);
                    x_hits.push_back(hx);
                }
            }
            if (x_hits.size() >= 2) {
                std::sort(x_hits.begin(), x_hits.end());
                for (std::size_t k = 0; k + 1 < x_hits.size(); k += 2) {
                    int x_start = std::max(1, static_cast<int>(std::ceil(x_hits[k] * inv_dx)));
                    int x_end = std::min(cfg_.nx - 2, static_cast<int>(std::floor(x_hits[k + 1] * inv_dx)));
                    for (int x = x_start; x <= x_end; ++x) {
                        lbm_.set_solid(x, y, z, true);
                    }
                }
            }
        }
    }

    Vec3 c = box.center();
    body_center_cells_ = {c.x * inv_dx, c.y * inv_dx, c.z * inv_dx};
    frontal_area_m2_ = compute_frontal_area_m2();
}

double AeroTunnel3D::compute_frontal_area_m2() const {
    std::size_t projected_cells = 0;
    for (int z = 1; z < cfg_.nz - 1; ++z) {
        for (int y = 1; y < cfg_.ny - 1; ++y) {
            bool hit = false;
            for (int x = 1; x < cfg_.nx - 1; ++x) {
                if (lbm_.is_solid(x, y, z)) { hit = true; break; }
            }
            if (hit) ++projected_cells;
        }
    }
    return std::max(dx_m_ * dx_m_, static_cast<double>(projected_cells) * dx_m_ * dx_m_);
}

void AeroTunnel3D::finalize_geometry() {
    frontal_area_m2_ = compute_frontal_area_m2();
    lbm_.reset();
    total_steps_ = 0;
    cd_avg_ = 0.0;
    cl_avg_ = 0.0;
    cs_avg_ = 0.0;
    avg_init_ = false;
}

void AeroTunnel3D::step_lattice(int steps) {
    int remaining = steps;
    while (remaining > 0) {
        int chunk = std::min(remaining, 25);
        lbm_.step(chunk);
        total_steps_ += static_cast<std::uint64_t>(chunk);
        remaining -= chunk;

        double ref_area_cells = frontal_area_m2_ / (dx_m_ * dx_m_);
        AeroMetrics3D lm = lbm_.compute_aero_metrics(ref_area_cells, body_center_cells_);
        if (!avg_init_ || total_steps_ <= 100) {
            cd_avg_ = lm.cd;
            cl_avg_ = lm.cl;
            cs_avg_ = lm.cs;
            avg_init_ = true;
        } else {
            cd_avg_ = 0.88 * cd_avg_ + 0.12 * lm.cd;
            cl_avg_ = 0.88 * cl_avg_ + 0.12 * lm.cl;
            cs_avg_ = 0.88 * cs_avg_ + 0.12 * lm.cs;
        }
    }
}

void AeroTunnel3D::step_seconds(double physical_dt) {
    int n = std::max(1, static_cast<int>(std::llround(physical_dt / dt_s_)));
    step_lattice(n);
}

AeroTelemetry3D AeroTunnel3D::telemetry() const {
    AeroTelemetry3D t;
    t.physical_time_s = total_steps_ * dt_s_;
    t.reynolds_number = cfg_.wind_speed_ms * ref_length_m_ / cfg_.nu_physical;
    t.dynamic_pressure_pa = 0.5 * cfg_.air_density * cfg_.wind_speed_ms * cfg_.wind_speed_ms;
    t.frontal_area_m2 = frontal_area_m2_;

    double ref_area_cells = frontal_area_m2_ / (dx_m_ * dx_m_);
    AeroMetrics3D lm = lbm_.compute_aero_metrics(ref_area_cells, body_center_cells_);
    t.cd = avg_init_ ? cd_avg_ : lm.cd;
    t.cl = avg_init_ ? cl_avg_ : lm.cl;
    t.cs = avg_init_ ? cs_avg_ : lm.cs;
    double qA = t.dynamic_pressure_pa * frontal_area_m2_;
    t.force_n = {t.cd * qA, t.cl * qA, t.cs * qA};
    t.moment_nm = {lm.moment.x * qA * ref_length_m_ / std::max(ref_area_cells, 1.0),
                   lm.moment.y * qA * ref_length_m_ / std::max(ref_area_cells, 1.0),
                   lm.moment.z * qA * ref_length_m_ / std::max(ref_area_cells, 1.0)};
    return t;
}

Vec3 AeroTunnel3D::velocity_ms(double x_m, double y_m, double z_m) const {
    double scale = cfg_.wind_speed_ms / cfg_.u_lattice;
    return lbm_.velocity_trilinear(x_m / dx_m_, y_m / dx_m_, z_m / dx_m_) * scale;
}

double AeroTunnel3D::pressure_coeff(double x_m, double y_m, double z_m) const {
    int x = math::clamp(static_cast<int>(x_m / dx_m_), 0, lbm_.nx() - 1);
    int y = math::clamp(static_cast<int>(y_m / dx_m_), 0, lbm_.ny() - 1);
    int z = math::clamp(static_cast<int>(z_m / dx_m_), 0, lbm_.nz() - 1);
    return lbm_.pressure_coeff(x, y, z);
}

double AeroTunnel3D::q_criterion(int x, int y, int z) const {
    if (x <= 0 || x >= lbm_.nx() - 1 || y <= 0 || y >= lbm_.ny() - 1 || z <= 0 || z >= lbm_.nz() - 1)
        return 0.0;
    if (lbm_.is_solid(x, y, z)) return 0.0;
    double scale = (cfg_.wind_speed_ms / cfg_.u_lattice) / (2.0 * dx_m_);
    double dudx = (lbm_.ux(x + 1, y, z) - lbm_.ux(x - 1, y, z)) * scale;
    double dudy = (lbm_.ux(x, y + 1, z) - lbm_.ux(x, y - 1, z)) * scale;
    double dudz = (lbm_.ux(x, y, z + 1) - lbm_.ux(x, y, z - 1)) * scale;
    double dvdx = (lbm_.uy(x + 1, y, z) - lbm_.uy(x - 1, y, z)) * scale;
    double dvdy = (lbm_.uy(x, y + 1, z) - lbm_.uy(x, y - 1, z)) * scale;
    double dvdz = (lbm_.uy(x, y, z + 1) - lbm_.uy(x, y, z - 1)) * scale;
    double dwdx = (lbm_.uz(x + 1, y, z) - lbm_.uz(x - 1, y, z)) * scale;
    double dwdy = (lbm_.uz(x, y + 1, z) - lbm_.uz(x, y - 1, z)) * scale;
    double dwdz = (lbm_.uz(x, y, z + 1) - lbm_.uz(x, y, z - 1)) * scale;

    // Q = 0.5 * (||Omega||^2 - ||S||^2) = -0.5 * tr(grad(u)^2)
    double tr_grad2 = dudx * dudx + dvdy * dvdy + dwdz * dwdz
                    + 2.0 * (dudy * dvdx + dudz * dwdx + dvdz * dwdy);
    return -0.5 * tr_grad2;
}

std::vector<std::vector<Vec3>> AeroTunnel3D::compute_streamlines(
    const std::vector<Vec3>& seeds_m, int max_steps, double ds_m) const
{
    std::vector<std::vector<Vec3>> lines;
    lines.reserve(seeds_m.size());
    const double mx = cfg_.nx * dx_m_, my = cfg_.ny * dx_m_, mz = cfg_.nz * dx_m_;
    for (const auto& seed : seeds_m) {
        std::vector<Vec3> line;
        Vec3 p = seed;
        for (int s = 0; s < max_steps; ++s) {
            if (p.x < 0 || p.x >= mx || p.y < 0 || p.y >= my || p.z < 0 || p.z >= mz) break;
            if (lbm_.is_solid(static_cast<int>(p.x / dx_m_), static_cast<int>(p.y / dx_m_), static_cast<int>(p.z / dx_m_)))
                break;
            line.push_back(p);
            auto dir = [&](const Vec3& q) -> Vec3 {
                Vec3 v = velocity_ms(q.x, q.y, q.z);
                double len = v.length();
                return len > 1e-6 ? (v / len) : Vec3{0, 0, 0};
            };
            Vec3 k1 = dir(p);
            if (k1.length_sq() < 1e-12) break;
            Vec3 k2 = dir(p + 0.5 * ds_m * k1);
            Vec3 k3 = dir(p + 0.5 * ds_m * k2);
            Vec3 k4 = dir(p + ds_m * k3);
            p += (ds_m / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

bool AeroTunnel3D::export_vtk(const std::string& path) const {
    std::ofstream out(path);
    if (!out) return false;
    const int nx = lbm_.nx(), ny = lbm_.ny(), nz = lbm_.nz();
    const double scale = cfg_.wind_speed_ms / cfg_.u_lattice;

    out << "# vtk DataFile Version 3.0\nNoGravity 3D Aero Field\nASCII\n"
        << "DATASET STRUCTURED_POINTS\n"
        << "DIMENSIONS " << nx << " " << ny << " " << nz << "\n"
        << "ORIGIN 0 0 0\n"
        << "SPACING " << dx_m_ << " " << dx_m_ << " " << dx_m_ << "\n"
        << "POINT_DATA " << (nx * ny * nz) << "\n";

    out << "VECTORS velocity float\n";
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                out << (lbm_.ux(x, y, z) * scale) << " "
                    << (lbm_.uy(x, y, z) * scale) << " "
                    << (lbm_.uz(x, y, z) * scale) << "\n";

    out << "SCALARS pressure_coeff float 1\nLOOKUP_TABLE default\n";
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                out << lbm_.pressure_coeff(x, y, z) << "\n";

    out << "SCALARS q_criterion float 1\nLOOKUP_TABLE default\n";
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                out << q_criterion(x, y, z) << "\n";

    out << "SCALARS solid int 1\nLOOKUP_TABLE default\n";
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                out << (lbm_.is_solid(x, y, z) ? 1 : 0) << "\n";

    return true;
}

bool AeroTunnel3D::export_midplane_ppm(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const int nx = lbm_.nx(), ny = lbm_.ny(), z = lbm_.nz() / 2;
    out << "P6\n" << nx << " " << ny << "\n255\n";
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(nx) * ny * 3);
    for (int y = 0; y < ny; ++y) {
        int img_y = ny - 1 - y;
        for (int x = 0; x < nx; ++x) {
            std::size_t p = (static_cast<std::size_t>(img_y) * nx + x) * 3;
            if (lbm_.is_solid(x, y, z)) {
                rgb[p] = 35; rgb[p + 1] = 38; rgb[p + 2] = 44;
                continue;
            }
            double u = lbm_.ux(x, y, z), v = lbm_.uy(x, y, z), w = lbm_.uz(x, y, z);
            double spd = std::sqrt(u * u + v * v + w * w);
            jet_colormap(spd / (1.5 * cfg_.u_lattice), rgb[p], rgb[p + 1], rgb[p + 2]);
        }
    }
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return true;
}

} // namespace nogravity

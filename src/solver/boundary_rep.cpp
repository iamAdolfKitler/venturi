#include "solver/boundary_rep.hpp"
#include "nogravity/core/thread_pool.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace wt {

namespace {

// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012)
void edt_1d(const float* f, float* d, int n, int* v, float* z) {
    constexpr float kInf = 1e18f;
    int k = 0;
    v[0] = 0;
    z[0] = -kInf;
    z[1] = kInf;
    for (int q = 1; q < n; ++q) {
        float s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k])))
                / (2.0f * static_cast<float>(q - v[k]));
        while (s <= z[k]) {
            --k;
            s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k])))
              / (2.0f * static_cast<float>(q - v[k]));
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = kInf;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < static_cast<float>(q)) ++k;
        float diff = static_cast<float>(q - v[k]);
        d[q] = diff * diff + f[v[k]];
    }
}

void compute_edt_3d(nogravity::Grid3D<float>& grid) {
    const int nx = grid.nx(), ny = grid.ny(), nz = grid.nz();
    const int max_dim = std::max({nx, ny, nz});

    // Pass 1: along X
    nogravity::ThreadPool::global().parallel_for(0, static_cast<std::size_t>(nz), [&](std::size_t zb, std::size_t ze) {
        std::vector<float> f(max_dim), d(max_dim), z(max_dim + 1);
        std::vector<int> v(max_dim);
        for (int zz = static_cast<int>(zb); zz < static_cast<int>(ze); ++zz) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) f[x] = grid(x, y, zz);
                edt_1d(f.data(), d.data(), nx, v.data(), z.data());
                for (int x = 0; x < nx; ++x) grid(x, y, zz) = d[x];
            }
        }
    }, 2);

    // Pass 2: along Y
    nogravity::ThreadPool::global().parallel_for(0, static_cast<std::size_t>(nz), [&](std::size_t zb, std::size_t ze) {
        std::vector<float> f(max_dim), d(max_dim), z(max_dim + 1);
        std::vector<int> v(max_dim);
        for (int zz = static_cast<int>(zb); zz < static_cast<int>(ze); ++zz) {
            for (int x = 0; x < nx; ++x) {
                for (int y = 0; y < ny; ++y) f[y] = grid(x, y, zz);
                edt_1d(f.data(), d.data(), ny, v.data(), z.data());
                for (int y = 0; y < ny; ++y) grid(x, y, zz) = d[y];
            }
        }
    }, 2);

    // Pass 3: along Z
    nogravity::ThreadPool::global().parallel_for(0, static_cast<std::size_t>(ny), [&](std::size_t yb, std::size_t ye) {
        std::vector<float> f(max_dim), d(max_dim), z(max_dim + 1);
        std::vector<int> v(max_dim);
        for (int y = static_cast<int>(yb); y < static_cast<int>(ye); ++y) {
            for (int x = 0; x < nx; ++x) {
                for (int zz = 0; zz < nz; ++zz) f[zz] = grid(x, y, zz);
                edt_1d(f.data(), d.data(), nz, v.data(), z.data());
                for (int zz = 0; zz < nz; ++zz) grid(x, y, zz) = d[zz];
            }
        }
    }, 2);
}

} // namespace

float BoundaryVolume::sample_sdf(const Float3& world_p) const {
    if (nx <= 1 || ny <= 1 || nz <= 1) return 10.0f;
    float gx = (world_p.x - origin_m.x) / dx_m - 0.5f;
    float gy = (world_p.y - origin_m.y) / dx_m - 0.5f;
    float gz = (world_p.z - origin_m.z) / dx_m - 0.5f;
    return sdf_m.sample_trilinear(gx, gy, gz);
}

Float3 BoundaryVolume::sample_sdf_gradient(const Float3& world_p) const {
    float eps = dx_m * 0.6f;
    float dx = sample_sdf({world_p.x + eps, world_p.y, world_p.z})
             - sample_sdf({world_p.x - eps, world_p.y, world_p.z});
    float dy = sample_sdf({world_p.x, world_p.y + eps, world_p.z})
             - sample_sdf({world_p.x, world_p.y - eps, world_p.z});
    float dz = sample_sdf({world_p.x, world_p.y, world_p.z + eps})
             - sample_sdf({world_p.x, world_p.y, world_p.z - eps});
    return Float3{dx, dy, dz}.normalized();
}

BoundaryVolume build_boundary_volume(
    const MeshData& mesh,
    float mesh_scale,
    float yaw_rad,
    int nx, int ny, int nz,
    const Float3& domain_origin,
    const Float3& domain_size)
{
    BoundaryVolume vol;
    vol.nx = nx;
    vol.ny = ny;
    vol.nz = nz;
    vol.origin_m = domain_origin;
    vol.size_m = domain_size;
    vol.dx_m = domain_size.x / static_cast<float>(nx);
    vol.solid_mask.resize(nx, ny, nz, 0);
    vol.sdf_m.resize(nx, ny, nz, 10.0f);

    if (mesh.positions.empty() || mesh.indices.size() < 3) return vol;

    float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
    std::vector<Float3> xform_pos(mesh.positions.size());
    Float3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
        Float3 p = mesh.positions[i] * mesh_scale;
        Float3 tp{p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy};
        xform_pos[i] = tp;
        bmin.x = std::min(bmin.x, tp.x); bmin.y = std::min(bmin.y, tp.y); bmin.z = std::min(bmin.z, tp.z);
        bmax.x = std::max(bmax.x, tp.x); bmax.y = std::max(bmax.y, tp.y); bmax.z = std::max(bmax.z, tp.z);
    }

    const float inv_dx = 1.0f / vol.dx_m;
    const std::size_t n_tris = mesh.indices.size() / 3;

    // 1. Conservative surface triangle shell voxelization (captures thin wings, splitters, planes)
    for (std::size_t t = 0; t < n_tris; ++t) {
        const Float3& a = xform_pos[mesh.indices[3 * t + 0]];
        const Float3& b = xform_pos[mesh.indices[3 * t + 1]];
        const Float3& c = xform_pos[mesh.indices[3 * t + 2]];

        Float3 tmin{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
        Float3 tmax{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};

        int x0 = std::max(1, static_cast<int>(std::floor((tmin.x - domain_origin.x) * inv_dx)));
        int x1 = std::min(nx - 2, static_cast<int>(std::ceil((tmax.x - domain_origin.x) * inv_dx)));
        int y0 = std::max(1, static_cast<int>(std::floor((tmin.y - domain_origin.y) * inv_dx)));
        int y1 = std::min(ny - 2, static_cast<int>(std::ceil((tmax.y - domain_origin.y) * inv_dx)));
        int z0 = std::max(1, static_cast<int>(std::floor((tmin.z - domain_origin.z) * inv_dx)));
        int z1 = std::min(nz - 2, static_cast<int>(std::ceil((tmax.z - domain_origin.z) * inv_dx)));

        Float3 ab = b - a, ac = c - a;
        Float3 n = ab.cross(ac);
        float area2 = n.length();
        if (area2 < 1e-10f) continue;
        Float3 nu = n / area2;

        for (int z = z0; z <= z1; ++z) {
            float wz = domain_origin.z + (z + 0.5f) * vol.dx_m;
            for (int y = y0; y <= y1; ++y) {
                float wy = domain_origin.y + (y + 0.5f) * vol.dx_m;
                for (int x = x0; x <= x1; ++x) {
                    float wx = domain_origin.x + (x + 0.5f) * vol.dx_m;
                    Float3 p{wx, wy, wz};
                    float dist_plane = std::abs((p - a).dot(nu));
                    if (dist_plane <= 0.44f * vol.dx_m) {
                        // Project p onto triangle plane and check barycentric proximity
                        Float3 pp = p - nu * ((p - a).dot(nu));
                        Float3 v0 = b - a, v1 = c - a, v2 = pp - a;
                        float d00 = v0.dot(v0), d01 = v0.dot(v1), d11 = v1.dot(v1);
                        float d20 = v2.dot(v0), d21 = v2.dot(v1);
                        float denom = d00 * d11 - d01 * d01;
                        if (std::abs(denom) > 1e-12f) {
                            float v = (d11 * d20 - d01 * d21) / denom;
                            float w = (d00 * d21 - d01 * d20) / denom;
                            float u = 1.0f - v - w;
                            if (u >= -0.02f && v >= -0.02f && w >= -0.02f) {
                                vol.solid_mask(x, y, z) = 1;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Interior ray-parity fill along +X (using 2D YZ triangle binning for O(N) speed on huge meshes)
    int iy0 = std::max(1, static_cast<int>(std::floor((bmin.y - domain_origin.y) * inv_dx)));
    int iy1 = std::min(ny - 2, static_cast<int>(std::ceil((bmax.y - domain_origin.y) * inv_dx)));
    int iz0 = std::max(1, static_cast<int>(std::floor((bmin.z - domain_origin.z) * inv_dx)));
    int iz1 = std::min(nz - 2, static_cast<int>(std::ceil((bmax.z - domain_origin.z) * inv_dx)));

    if (iy1 >= iy0 && iz1 >= iz0) {
        const int span_y = iy1 - iy0 + 1;
        const int span_z = iz1 - iz0 + 1;
        std::vector<std::vector<std::uint32_t>> yz_bins(static_cast<std::size_t>(span_y) * span_z);
        for (std::size_t t = 0; t < n_tris; ++t) {
            const Float3& a = xform_pos[mesh.indices[3 * t + 0]];
            const Float3& b = xform_pos[mesh.indices[3 * t + 1]];
            const Float3& c = xform_pos[mesh.indices[3 * t + 2]];
            float mn_y = std::min({a.y, b.y, c.y}), mx_y = std::max({a.y, b.y, c.y});
            float mn_z = std::min({a.z, b.z, c.z}), mx_z = std::max({a.z, b.z, c.z});
            int ty0 = std::max(iy0, static_cast<int>(std::floor((mn_y - domain_origin.y) * inv_dx - 0.5f)));
            int ty1 = std::min(iy1, static_cast<int>(std::ceil((mx_y - domain_origin.y) * inv_dx - 0.5f)));
            int tz0 = std::max(iz0, static_cast<int>(std::floor((mn_z - domain_origin.z) * inv_dx - 0.5f)));
            int tz1 = std::min(iz1, static_cast<int>(std::ceil((mx_z - domain_origin.z) * inv_dx - 0.5f)));
            for (int zz = tz0; zz <= tz1; ++zz) {
                for (int yy = ty0; yy <= ty1; ++yy) {
                    yz_bins[static_cast<std::size_t>(zz - iz0) * span_y + (yy - iy0)].push_back(static_cast<std::uint32_t>(t));
                }
            }
        }

        nogravity::ThreadPool::global().parallel_for(static_cast<std::size_t>(iz0), static_cast<std::size_t>(iz1 + 1),
            [&](std::size_t zb, std::size_t ze) {
                std::vector<float> x_hits;
                for (int z = static_cast<int>(zb); z < static_cast<int>(ze); ++z) {
                    float wz = domain_origin.z + (z + 0.5f) * vol.dx_m;
                    for (int y = iy0; y <= iy1; ++y) {
                        const auto& bin = yz_bins[static_cast<std::size_t>(z - iz0) * span_y + (y - iy0)];
                        if (bin.size() < 2) continue;
                        float wy = domain_origin.y + (y + 0.5f) * vol.dx_m;
                        x_hits.clear();
                        for (std::uint32_t t : bin) {
                            const Float3& a = xform_pos[mesh.indices[3 * t + 0]];
                            const Float3& b = xform_pos[mesh.indices[3 * t + 1]];
                            const Float3& c = xform_pos[mesh.indices[3 * t + 2]];
                            float y1_t = b.y - a.y, z1_t = b.z - a.z;
                            float y2_t = c.y - a.y, z2_t = c.z - a.z;
                            float det = y1_t * z2_t - z1_t * y2_t;
                            if (std::abs(det) < 1e-12f) continue;
                            float py = wy - a.y, pz = wz - a.z;
                            float u = (py * z2_t - pz * y2_t) / det;
                            float v = (y1_t * pz - z1_t * py) / det;
                            if (u >= 0.0f && v >= 0.0f && (u + v) <= 1.0f) {
                                x_hits.push_back(a.x + u * (b.x - a.x) + v * (c.x - a.x));
                            }
                        }
                        if (x_hits.size() >= 2) {
                            std::sort(x_hits.begin(), x_hits.end());
                            for (std::size_t k = 0; k + 1 < x_hits.size(); k += 2) {
                                int xs = std::max(1, static_cast<int>(std::ceil((x_hits[k] - domain_origin.x) * inv_dx)));
                                int xe = std::min(nx - 2, static_cast<int>(std::floor((x_hits[k + 1] - domain_origin.x) * inv_dx)));
                                for (int x = xs; x <= xe; ++x) vol.solid_mask(x, y, z) = 1;
                            }
                        }
                    }
                }
            }, 2);
    }

    // 3. Exact 3D Euclidean Signed Distance Field (d_out - d_in)
    nogravity::Grid3D<float> d_out(nx, ny, nz, 1e14f);
    nogravity::Grid3D<float> d_in(nx, ny, nz, 1e14f);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                if (vol.solid_mask(x, y, z) != 0) d_out(x, y, z) = 0.0f;
                else d_in(x, y, z) = 0.0f;
            }
        }
    }
    compute_edt_3d(d_out);
    compute_edt_3d(d_in);

    for (std::size_t i = 0; i < vol.sdf_m.size(); ++i) {
        float out_m = std::sqrt(std::max(0.0f, d_out.data()[i])) * vol.dx_m;
        float in_m = std::sqrt(std::max(0.0f, d_in.data()[i])) * vol.dx_m;
        vol.sdf_m.data()[i] = (out_m > 0.0f) ? out_m : -in_m;
    }

    return vol;
}

} // namespace wt

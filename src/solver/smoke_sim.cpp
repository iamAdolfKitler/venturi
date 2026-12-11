#include "solver/smoke_sim.hpp"
#include <algorithm>
#include <cmath>

namespace wt {

namespace {

inline float hash_f(float x, float y, float z) {
    float p = std::sin(x * 127.1f + y * 311.7f + z * 74.7f) * 43758.5453f;
    return p - std::floor(p);
}

// Smooth 3D value noise + gradient for divergence-free curl turbulence
float noise3(const Float3& p) {
    Float3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    Float3 f{p.x - i.x, p.y - i.y, p.z - i.z};
    Float3 u{f.x * f.x * (3.0f - 2.0f * f.x),
             f.y * f.y * (3.0f - 2.0f * f.y),
             f.z * f.z * (3.0f - 2.0f * f.z)};

    auto lrp = [](float a, float b, float t) { return a + (b - a) * t; };
    float n000 = hash_f(i.x, i.y, i.z);
    float n100 = hash_f(i.x + 1, i.y, i.z);
    float n010 = hash_f(i.x, i.y + 1, i.z);
    float n110 = hash_f(i.x + 1, i.y + 1, i.z);
    float n001 = hash_f(i.x, i.y, i.z + 1);
    float n101 = hash_f(i.x + 1, i.y, i.z + 1);
    float n011 = hash_f(i.x, i.y + 1, i.z + 1);
    float n111 = hash_f(i.x + 1, i.y + 1, i.z + 1);

    float nx00 = lrp(n000, n100, u.x);
    float nx10 = lrp(n010, n110, u.x);
    float nx01 = lrp(n001, n101, u.x);
    float nx11 = lrp(n011, n111, u.x);
    return lrp(lrp(nx00, nx10, u.y), lrp(nx01, nx11, u.y), u.z);
}

Float3 curl_noise_3d(const Float3& p) {
    const float e = 0.15f;
    // Use 3 offset scalar fields for approximate divergence-free curl
    auto n1 = [&](Float3 q) { return noise3(q); };
    auto n2 = [&](Float3 q) { return noise3({q.x + 31.4f, q.y + 17.2f, q.z + 9.7f}); };
    auto n3 = [&](Float3 q) { return noise3({q.x + 5.1f, q.y + 43.8f, q.z + 23.3f}); };

    float d3dy = (n3({p.x, p.y + e, p.z}) - n3({p.x, p.y - e, p.z})) / (2.0f * e);
    float d2dz = (n2({p.x, p.y, p.z + e}) - n2({p.x, p.y, p.z - e})) / (2.0f * e);
    float d1dz = (n1({p.x, p.y, p.z + e}) - n1({p.x, p.y, p.z - e})) / (2.0f * e);
    float d3dx = (n3({p.x + e, p.y, p.z}) - n3({p.x - e, p.y, p.z})) / (2.0f * e);
    float d2dx = (n2({p.x + e, p.y, p.z}) - n2({p.x - e, p.y, p.z})) / (2.0f * e);
    float d1dy = (n1({p.x, p.y + e, p.z}) - n1({p.x, p.y - e, p.z})) / (2.0f * e);

    return {d3dy - d2dz, d1dz - d3dx, d2dx - d1dy};
}

inline float smoothstep(float a, float b, float x) {
    float t = std::clamp((x - a) / std::max(b - a, 1e-5f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

SmokeSimulation::SmokeSimulation() {
    pool_.resize(85000);
    reset();
}

float SmokeSimulation::rand01() {
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 17;
    rng_state_ ^= rng_state_ << 5;
    return static_cast<float>(rng_state_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

void SmokeSimulation::reset() {
    for (auto& p : pool_) p.alive = false;
    cursor_ = 0;
    active_count_ = 0;
    spawn_accum_ = 0.0f;
}

void SmokeSimulation::spawn_particle(Particle& p, float sub_t, const FlowFieldSnapshot& flow, const SmokeSettings& cfg) {
    // Cohesive multi-ribbon nozzle emission + subtle mist infill so upstream streamlines look seamless
    // Covers [0.018m .. rake_height_m] (supports low downward settings down to 0.20m)
    float h_max = std::clamp(cfg.rake_height_m, 0.18f, 3.2f);
    float w_half = std::clamp(cfg.lateral_spread_m, 0.06f, 1.30f);

    float ny = 0.025f;
    float nz = 0.0f;
    if (rand01() < 0.78f) {
        const int n_rows = (h_max < 0.55f) ? 6 : 11;
        const int n_cols = (w_half < 0.25f) ? 3 : 7;
        int row = static_cast<int>(rand01() * n_rows) % n_rows;
        int col = static_cast<int>(rand01() * n_cols) % n_cols;
        float ty = (n_rows > 1) ? (static_cast<float>(row) / (n_rows - 1)) : 0.5f;
        float tz = (n_cols > 1) ? (2.0f * (static_cast<float>(col) / (n_cols - 1)) - 1.0f) : 0.0f;
        // Slight vertical bias toward lower floor when rake_height allows
        if (rand01() < 0.25f) ty *= 0.35f;
        ny = 0.020f + (h_max - 0.025f) * ty + (rand01() - 0.5f) * 0.018f;
        nz = tz * w_half + (rand01() - 0.5f) * 0.032f;
    } else {
        ny = 0.020f + (h_max - 0.025f) * rand01();
        nz = (rand01() * 2.0f - 1.0f) * w_half;
    }
    ny = std::clamp(ny, 0.018f, 3.6f);
    nz = std::clamp(nz, -1.4f, 1.4f);

    Float3 pos{cfg.rake_x_m + 0.16f + rand01() * 0.06f, ny, nz};
    Float3 v;
    float cp = 0.0f, q = 0.0f;
    flow.sample_trilinear(pos, v, cp, q);

    float spd = std::max(flow.wind_speed_ms, 2.0f);
    pos += v * sub_t;

    p.pos = pos;
    p.vel = v;
    p.age = sub_t;
    p.max_age = std::clamp(16.8f / std::max(spd * 0.35f, 3.5f), 0.9f, 3.0f) * (0.90f + 0.20f * rand01());
    p.base_radius = 0.090f + 0.026f * rand01();
    p.spin = rand01() * 6.28318f;
    p.spin_rate = (rand01() - 0.5f) * 1.4f;
    p.speed_norm = v.length() / spd;
    p.wake_mix = 0.0f;
    p.seed = rand01();
    p.alive = true;
}

void SmokeSimulation::prewarm(const FlowFieldSnapshot& flow, const BoundaryVolume& bnd, const SmokeSettings& cfg, int steps) {
    reset();
    for (int i = 0; i < steps; ++i) {
        step(1.0f / 60.0f, flow, bnd, cfg);
    }
}

void SmokeSimulation::step(float frame_dt, const FlowFieldSnapshot& flow, const BoundaryVolume& bnd, const SmokeSettings& cfg) {
    float dt_raw = std::clamp(frame_dt, 0.001f, 0.04f);
    float wind_spd = std::max(flow.wind_speed_ms, 2.0f);
    // Visual advection pacing: clear readable eddies while scaling naturally with wind_speed_ms
    float advect_scale = (0.34f * (0.35f + 0.65f * (wind_spd / 33.33f)));
    float dt = dt_raw * advect_scale;
    sim_clock_ += dt;

    const std::size_t max_pool = std::min(pool_.size(), static_cast<std::size_t>(std::clamp(cfg.target_particle_count, 2000, 80000)));

    // Continuous emission scaled to fill max_pool smoothly over transit lifetime
    float avg_life = std::clamp(16.8f / std::max(wind_spd * 0.35f, 3.5f), 0.9f, 3.0f);
    float emit_rate = (static_cast<float>(max_pool) / avg_life) * std::clamp(cfg.flow_rate, 0.2f, 2.5f);
    spawn_accum_ += emit_rate * dt;
    int to_spawn = std::min(static_cast<int>(spawn_accum_), 2800);
    spawn_accum_ -= static_cast<float>(to_spawn);

    for (int s = 0; s < to_spawn; ++s) {
        float sub_t = dt * (static_cast<float>(s) / std::max(1, to_spawn));
        std::size_t idx = cursor_;
        cursor_ = (cursor_ + 1) % max_pool;
        spawn_particle(pool_[idx], sub_t, flow, cfg);
    }

    const float x_min = flow.origin_m.x;
    const float x_max = flow.origin_m.x + flow.size_m.x - 0.15f;
    const float y_max = flow.origin_m.y + flow.size_m.y - 0.15f;
    const float z_lim = 0.5f * flow.size_m.z - 0.15f;

    std::size_t alive_cnt = 0;
    for (std::size_t i = 0; i < max_pool; ++i) {
        Particle& p = pool_[i];
        if (!p.alive) continue;

        p.age += dt;
        if (p.age >= p.max_age || p.pos.x > x_max || p.pos.x < x_min || p.pos.y > y_max || std::abs(p.pos.z) > z_lim) {
            p.alive = false;
            continue;
        }

        // 1. RK2 Midpoint Advection through 3D CFD velocity field
        Float3 v1, v2;
        float cp1 = 0.0f, q1 = 0.0f, cp2 = 0.0f, q2 = 0.0f;
        flow.sample_trilinear(p.pos, v1, cp1, q1);
        Float3 mid = p.pos + v1 * (0.5f * dt);
        flow.sample_trilinear(mid, v2, cp2, q2);

        Float3 vel = v2;

        // Near streamlined surfaces (front nose, windshield, canopy, sidepods: nx <= 0.35),
        // counteract stair-stepped LBM bounce-back damping with smooth tangential potential-flow attachment.
        float sdf_pre = bnd.sample_sdf(p.pos);
        Float3 surf_n = bnd.sample_sdf_gradient(p.pos);
        bool in_rear_wake = (p.pos.x > 1.05f && vel.x < 0.55f * wind_spd) || (surf_n.x > 0.38f && p.pos.x > 0.25f);
        if (sdf_pre < 0.22f && !in_rear_wake) {
            float bl_factor = 1.0f - smoothstep(0.015f, 0.22f, sdf_pre);
            Float3 freestream{wind_spd, 0.0f, 0.0f};
            Float3 tan_free = freestream - surf_n * freestream.dot(surf_n);
            float tlen = tan_free.length();
            if (tlen > 1e-3f) {
                Float3 tan_dir = tan_free / tlen;
                float target_spd = std::max(vel.length(), wind_spd * (0.82f + 0.14f * std::max(0.0f, -surf_n.y)));
                Float3 attached_vel = tan_dir * target_spd;
                // Gentle Coanda suction along roof/bodywork so flow follows curves smoothly down the fastback/diffuser
                attached_vel -= surf_n * (0.14f * wind_spd * bl_factor);
                vel = vel * (1.0f - 0.72f * bl_factor) + attached_vel * (0.72f * bl_factor);
            }
        }

        // 2. Vorticity & Curl turbulence: stay laminar over the sleek car and bloom ONLY in genuine separated wake
        if (cfg.enable_turbulence) {
            float rear_region = smoothstep(0.90f, 2.85f, p.pos.x);
            float sep_strength = in_rear_wake ? std::clamp(1.0f - vel.x / std::max(wind_spd, 1.0f), 0.15f, 1.0f) : 0.0f;
            float vort_boost = std::clamp(q2 * 0.0020f, 0.0f, 1.3f) * (0.12f + 0.88f * rear_region);
            float turb_amp = wind_spd * (0.008f + 0.20f * rear_region * (0.35f + 0.65f * sep_strength) + 0.14f * vort_boost);

            Float3 sample_p{p.pos.x * 0.90f - sim_clock_ * 1.4f, p.pos.y * 1.10f, p.pos.z * 1.10f};
            Float3 curl = curl_noise_3d(sample_p);
            vel += curl * turb_amp;

            float mix_rate = 0.70f * rear_region + 0.95f * vort_boost;
            p.wake_mix = std::min(1.0f, p.wake_mix + dt * mix_rate);
            p.spin_rate += (curl.z * (0.4f + 2.0f * rear_region) - p.spin_rate * 0.5f) * dt;
        }

        p.pos += vel * dt;

        // 3. Tight SDF boundary hugging so smoke smoothly passes through underfloor & hugs bodywork
        if (p.pos.y < 0.014f) {
            p.pos.y = 0.014f;
            if (vel.y < 0.0f) vel.y = 0.0f;
        }
        float sdf = bnd.sample_sdf(p.pos);
        const float hug_margin = 0.018f;
        if (sdf < hug_margin) {
            Float3 n = bnd.sample_sdf_gradient(p.pos);
            p.pos += n * (hug_margin - sdf + 0.002f);
            float vn = vel.dot(n);
            if (vn < 0.0f) vel -= n * vn;
        }

        p.vel = vel;
        p.spin += p.spin_rate * dt;
        p.speed_norm = vel.length() / wind_spd;
        ++alive_cnt;
    }
    active_count_ = alive_cnt;
}

void SmokeSimulation::build_sorted_instances(
    const OrbitCamera& cam, const SmokeSettings& cfg, std::vector<SmokeInstanceGPU>& out_instances) const
{
    out_instances.clear();
    const std::size_t max_pool = std::min(pool_.size(), static_cast<std::size_t>(std::clamp(cfg.target_particle_count, 2000, 80000)));
    if (active_count_ == 0) return;

    struct SortItem {
        std::uint32_t idx;
        std::uint16_t key;
    };

    Float3 eye = cam.eye();
    Float3 fwd = cam.forward();

    std::vector<SortItem> items;
    items.reserve(active_count_);

    float max_depth = 24.0f;
    for (std::size_t i = 0; i < max_pool; ++i) {
        const Particle& p = pool_[i];
        if (!p.alive) continue;
        float z = (p.pos - eye).dot(fwd);
        if (z < 0.15f || z > max_depth) continue;
        // Back-to-front: larger depth -> smaller key so ascending sort puts farthest first
        float norm_z = 1.0f - std::clamp(z / max_depth, 0.0f, 1.0f);
        std::uint16_t k = static_cast<std::uint16_t>(norm_z * 65535.0f);
        items.push_back({static_cast<std::uint32_t>(i), k});
    }

    if (items.empty()) return;

    // 2-pass 8-bit radix sort (O(N), ~0.5 ms for 50k particles)
    std::vector<SortItem> tmp(items.size());
    std::uint32_t counts[256];
    for (int pass = 0; pass < 2; ++pass) {
        std::fill(std::begin(counts), std::end(counts), 0u);
        int shift = pass * 8;
        for (const auto& it : items) ++counts[(it.key >> shift) & 0xFFu];
        std::uint32_t sum = 0;
        for (int b = 0; b < 256; ++b) {
            std::uint32_t c = counts[b];
            counts[b] = sum;
            sum += c;
        }
        for (const auto& it : items) {
            std::uint8_t bucket = static_cast<std::uint8_t>((it.key >> shift) & 0xFFu);
            tmp[counts[bucket]++] = it;
        }
        items.swap(tmp);
    }

    out_instances.resize(items.size());
    Float3 cam_r = cam.right();
    Float3 cam_u = cam.up();
    float dens = std::clamp(cfg.fog_density, 0.1f, 2.5f);

    for (std::size_t i = 0; i < items.size(); ++i) {
        const Particle& p = pool_[items[i].idx];
        float life_t = p.age / std::max(p.max_age, 1e-4f);
        float fade_in = smoothstep(0.0f, 0.05f, life_t);
        float fade_out = 1.0f - smoothstep(0.72f, 1.0f, life_t);
        // Smooth overlapping silky ribbons upstream, expanding gently in turbulent rear wake
        float radius = p.base_radius * (1.0f + 1.55f * p.wake_mix + 0.45f * life_t);
        float alpha = (0.092f * dens) * fade_in * fade_out / (1.0f + 0.55f * p.wake_mix);
        alpha = std::clamp(alpha, 0.004f, 0.28f);

        // Project velocity onto camera plane for longitudinal streak continuity
        float vx = p.vel.dot(cam_r);
        float vy = p.vel.dot(cam_u);
        float v2 = std::sqrt(vx * vx + vy * vy);
        float dx = (v2 > 1e-4f) ? (vx / v2) : 1.0f;
        float dy = (v2 > 1e-4f) ? (vy / v2) : 0.0f;

        // Height-based overhead light attenuation (higher puffs catch bright overhead ceiling lamps)
        float light_atten = std::clamp(0.62f + 0.30f * (p.pos.y / 2.2f) - 0.10f * p.wake_mix, 0.38f, 1.0f);

        out_instances[i] = {
            p.pos.x, p.pos.y, p.pos.z,
            radius, alpha, p.spin,
            p.speed_norm, light_atten, p.seed,
            1.75f + 0.95f * std::clamp(p.speed_norm, 0.0f, 1.5f) * (1.0f - 0.65f * p.wake_mix),
            dx, dy
        };
    }
}

} // namespace wt

#pragma once

#include "core/math_3d.hpp"
#include "solver/boundary_rep.hpp"
#include "solver/wind_solver_interface.hpp"
#include <cstdint>
#include <vector>

namespace wt {

// GPU-uploaded per-particle instance (48 bytes, 16-byte aligned)
struct SmokeInstanceGPU {
    float px, py, pz;
    float radius;
    float alpha;
    float spin;
    float speed_norm;  // |v| / wind_speed for velocity heatmap tinting
    float light_atten; // overhead illumination / thickness modulation
    float seed;        // per-puff FBM phase variation
    float stretch;     // subtle elongation along flow
    float dir_x, dir_y;
};

struct SmokeSettings {
    int target_particle_count = 54000; // 4,000 .. 80,000
    float fog_density = 1.25f;         // 0.1 .. 2.5
    float flow_rate = 1.25f;           // 0.2 .. 2.5
    float rake_x_m = -4.85f;           // -6.2 .. -2.9 (well upstream of car nose)
    float rake_height_m = 1.38f;       // 0.20 .. 2.80 (downward low-floor to high wake)
    float lateral_spread_m = 0.90f;    // half-width (0.08 .. 1.20m) adjustable via UI
    bool enable_turbulence = true;
};

class SmokeSimulation {
public:
    SmokeSimulation();

    void reset();
    void prewarm(const FlowFieldSnapshot& flow, const BoundaryVolume& bnd, const SmokeSettings& cfg, int steps = 45);
    void step(float frame_dt, const FlowFieldSnapshot& flow, const BoundaryVolume& bnd, const SmokeSettings& cfg);

    // Builds back-to-front sorted GPU instance list for volumetric rendering
    void build_sorted_instances(const OrbitCamera& cam, const SmokeSettings& cfg, std::vector<SmokeInstanceGPU>& out_instances) const;

    std::size_t active_count() const { return active_count_; }

private:
    struct Particle {
        Float3 pos;
        Float3 vel;
        float age = 0.0f;
        float max_age = 1.0f;
        float base_radius = 0.08f;
        float spin = 0.0f;
        float spin_rate = 0.0f;
        float speed_norm = 1.0f;
        float wake_mix = 0.0f;
        float seed = 0.0f;
        bool alive = false;
    };

    void spawn_particle(Particle& p, float sub_t, const FlowFieldSnapshot& flow, const SmokeSettings& cfg);
    float rand01();

    std::vector<Particle> pool_;
    std::size_t cursor_ = 0;
    std::size_t active_count_ = 0;
    float spawn_accum_ = 0.0f;
    float sim_clock_ = 0.0f;
    std::uint32_t rng_state_ = 0x9E3779B9u;
};

} // namespace wt

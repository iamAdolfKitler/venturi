#pragma once

#include "nogravity/core/types.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace nogravity {

template <typename T>
class Grid2D {
public:
    Grid2D() = default;
    Grid2D(int nx, int ny, T init = T{})
        : nx_(nx), ny_(ny), data_(static_cast<std::size_t>(nx) * ny, init) {}

    void resize(int nx, int ny, T init = T{}) {
        nx_ = nx;
        ny_ = ny;
        data_.assign(static_cast<std::size_t>(nx) * ny, init);
    }

    void fill(T val) { std::fill(data_.begin(), data_.end(), val); }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    std::size_t size() const { return data_.size(); }

    T& operator()(int x, int y) { return data_[static_cast<std::size_t>(y) * nx_ + x]; }
    const T& operator()(int x, int y) const { return data_[static_cast<std::size_t>(y) * nx_ + x]; }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }
    std::vector<T>& vec() { return data_; }
    const std::vector<T>& vec() const { return data_; }

    T sample_bilinear(double fx, double fy) const {
        if (nx_ <= 0 || ny_ <= 0) return T{};
        fx = std::max(0.0, std::min(fx, static_cast<double>(nx_ - 1) - 1e-6));
        fy = std::max(0.0, std::min(fy, static_cast<double>(ny_ - 1) - 1e-6));
        int x0 = static_cast<int>(fx);
        int y0 = static_cast<int>(fy);
        int x1 = std::min(x0 + 1, nx_ - 1);
        int y1 = std::min(y0 + 1, ny_ - 1);
        double tx = fx - x0;
        double ty = fy - y0;
        double a = static_cast<double>((*this)(x0, y0)) * (1.0 - tx) + static_cast<double>((*this)(x1, y0)) * tx;
        double b = static_cast<double>((*this)(x0, y1)) * (1.0 - tx) + static_cast<double>((*this)(x1, y1)) * tx;
        return static_cast<T>(a * (1.0 - ty) + b * ty);
    }

    void swap(Grid2D& o) noexcept {
        std::swap(nx_, o.nx_);
        std::swap(ny_, o.ny_);
        data_.swap(o.data_);
    }

private:
    int nx_ = 0;
    int ny_ = 0;
    std::vector<T> data_;
};

template <typename T>
class Grid3D {
public:
    Grid3D() = default;
    Grid3D(int nx, int ny, int nz, T init = T{})
        : nx_(nx), ny_(ny), nz_(nz), data_(static_cast<std::size_t>(nx) * ny * nz, init) {}

    void resize(int nx, int ny, int nz, T init = T{}) {
        nx_ = nx;
        ny_ = ny;
        nz_ = nz;
        data_.assign(static_cast<std::size_t>(nx) * ny * nz, init);
    }

    void fill(T val) { std::fill(data_.begin(), data_.end(), val); }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int nz() const { return nz_; }
    std::size_t size() const { return data_.size(); }

    std::size_t idx(int x, int y, int z) const {
        return (static_cast<std::size_t>(z) * ny_ + y) * nx_ + x;
    }

    T& operator()(int x, int y, int z) { return data_[idx(x, y, z)]; }
    const T& operator()(int x, int y, int z) const { return data_[idx(x, y, z)]; }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }
    std::vector<T>& vec() { return data_; }
    const std::vector<T>& vec() const { return data_; }

    T sample_trilinear(double fx, double fy, double fz) const {
        if (nx_ <= 0 || ny_ <= 0 || nz_ <= 0) return T{};
        fx = std::max(0.0, std::min(fx, static_cast<double>(nx_ - 1) - 1e-6));
        fy = std::max(0.0, std::min(fy, static_cast<double>(ny_ - 1) - 1e-6));
        fz = std::max(0.0, std::min(fz, static_cast<double>(nz_ - 1) - 1e-6));
        int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy), z0 = static_cast<int>(fz);
        int x1 = std::min(x0 + 1, nx_ - 1);
        int y1 = std::min(y0 + 1, ny_ - 1);
        int z1 = std::min(z0 + 1, nz_ - 1);
        double tx = fx - x0, ty = fy - y0, tz = fz - z0;

        auto lerp_xy = [&](int z) {
            double a = static_cast<double>((*this)(x0, y0, z)) * (1.0 - tx) + static_cast<double>((*this)(x1, y0, z)) * tx;
            double b = static_cast<double>((*this)(x0, y1, z)) * (1.0 - tx) + static_cast<double>((*this)(x1, y1, z)) * tx;
            return a * (1.0 - ty) + b * ty;
        };
        return static_cast<T>(lerp_xy(z0) * (1.0 - tz) + lerp_xy(z1) * tz);
    }

    void swap(Grid3D& o) noexcept {
        std::swap(nx_, o.nx_);
        std::swap(ny_, o.ny_);
        std::swap(nz_, o.nz_);
        data_.swap(o.data_);
    }

private:
    int nx_ = 0, ny_ = 0, nz_ = 0;
    std::vector<T> data_;
};

} // namespace nogravity

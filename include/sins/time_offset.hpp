// Time offset of a camera, measured on line from the still scene while the robot turns (camera_time_offset_auto, default off).
//
// A cloud stamped f but taken at f + tau is laid down with the wrong pose of the robot: at turn rate w it comes out turned by tau * w. Per
// frame, the yaw about the robot that lays the camera's points best on the scan nearest in time is searched; tau is the slope of that yaw on
// w, with a constant for the error of the extrinsics. Nothing is said before the frames suffice (standard error under 10 ms).
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace sins {

class TimeOffsetEstimator {
public:
    static constexpr double kMinRate = 0.0873;     // [rad/s] 5 deg/s: below it a frame says nothing

    // both clouds in the global frame, c = position of the robot, w = turn rate [rad/s] at the frame. True: the frame was used.
    template <typename CloudA, typename CloudB>
    bool add(const CloudA& cam, const CloudB& lidar, const Eigen::Vector2d& c, double w) {
        if (std::abs(w) < kMinRate || lidar.points.size() < 80) return false;
        std::vector<Eigen::Vector3d> x;
        for (const auto& p : cam.points) {
            const double r = std::hypot(p.x - c.x(), p.y - c.y());
            if (r > 1.0 && r < 9.0) x.emplace_back(p.x - c.x(), p.y - c.y(), p.z);
        }
        if (x.size() < 80) return false;
        const size_t step = std::max<size_t>(1, x.size() / 600);
        std::unordered_set<uint64_t> core, near;
        core.reserve(lidar.points.size() * 2); near.reserve(lidar.points.size() * 12);
        for (const auto& p : lidar.points) {
            const double dx = p.x - c.x(), dy = p.y - c.y();
            if (dx * dx + dy * dy > 100.0) continue;
            if (!core.insert(key(cell(dx), cell(dy), cellZ(p.z))).second) continue;
            for (int i = -1; i <= 1; ++i) for (int j = -1; j <= 1; ++j) near.insert(key(cell(dx) + i, cell(dy) + j, cellZ(p.z)));
        }
        constexpr int N = 41;                      // -5 .. +5 deg, 0.25 deg
        std::vector<double> s(N, 0.0);
        size_t n = 0;
        for (size_t q = 0; q < x.size(); q += step) ++n;
        for (int k = 0; k < N; ++k) {
            const double a = yaw(k), co = std::cos(a), si = std::sin(a);
            int hit = 0;
            for (size_t q = 0; q < x.size(); q += step) {
                const uint64_t h = key(cell(co * x[q].x() - si * x[q].y()), cell(si * x[q].x() + co * x[q].y()), cellZ(x[q].z()));
                if (near.count(h)) hit += core.count(h) ? 2 : 1;
            }
            s[k] = static_cast<double>(hit) / static_cast<double>(n);
        }
        const int b = static_cast<int>(std::max_element(s.begin(), s.end()) - s.begin());
        std::vector<double> m = s;
        std::nth_element(m.begin(), m.begin() + N / 2, m.end());
        if (b == 0 || b == N - 1 || s[b] < 0.5 || s[b] - m[N / 2] < 0.15) return false;   // no match, or one as good as any other
        w_.push_back(w); d_.push_back(yaw(b));
        if (w_.size() > 400) { w_.erase(w_.begin()); d_.erase(d_.begin()); }
        return true;
    }

    // tau [s] and its standard error; false while the frames do not suffice
    bool estimate(double& tau, double& se) const {
        const size_t n = w_.size();
        if (n < 20) return false;
        std::vector<char> in(n, 1);
        double b = 0.0;
        for (int it = 0; it < 5; ++it) {
            double sw = 0, sd = 0, m = 0;
            for (size_t i = 0; i < n; ++i) if (in[i]) { sw += w_[i]; sd += d_[i]; ++m; }
            if (m < 15) return false;
            const double mw = sw / m, md = sd / m;
            double ww = 0, wd = 0;
            for (size_t i = 0; i < n; ++i) if (in[i]) { ww += (w_[i] - mw) * (w_[i] - mw); wd += (w_[i] - mw) * (d_[i] - md); }
            if (ww < 1e-3 * m) return false;       // always the same turn: slope and constant cannot be told apart
            b = wd / ww;
            const double a = md - b * mw;
            std::vector<double> e(n), k;
            double rr = 0;
            for (size_t i = 0; i < n; ++i) { e[i] = std::abs(d_[i] - a - b * w_[i]); if (in[i]) { k.push_back(e[i]); rr += e[i] * e[i]; } }
            se = std::sqrt(rr / (m - 2.0) / ww);
            std::nth_element(k.begin(), k.begin() + k.size() / 2, k.end());
            if (it < 4) for (size_t i = 0; i < n; ++i) in[i] = e[i] < 3.0 * 1.48 * k[k.size() / 2] + 0.00175;
        }
        tau = b;
        return se < 0.010;
    }
    size_t used() const { return w_.size(); }
    void clear() { w_.clear(); d_.clear(); }

private:
    static double yaw(int k) { return (-5.0 + 0.25 * k) * M_PI / 180.0; }
    static int64_t cell(double v) { return static_cast<int64_t>(std::floor(v / 0.1)); }
    static int64_t cellZ(double v) { return static_cast<int64_t>(std::floor(v / 0.3)); }
    static uint64_t key(int64_t a, int64_t b, int64_t c) {
        return (static_cast<uint64_t>(a + (1 << 20)) << 42) | (static_cast<uint64_t>(b + (1 << 20)) << 21) | static_cast<uint64_t>(c + (1 << 20));
    }
    std::vector<double> w_, d_;
};

}  // namespace sins

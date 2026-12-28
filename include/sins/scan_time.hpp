// When was each part of a LiDAR scan taken? (lidar_point_time in preprocessing_node, fusion_lidar_instant in dbscan_detector_node, both default off)
//
// A spinning LiDAR takes a scan in one turn (~100 ms) and gives it one stamp. Its driver writes the instant of every point; within a scan
// the instant depends on the direction only, so what comes after preprocessing (voxels, clusters, boxes) needs no time per point:
// a table direction -> instant relative to the stamp is enough. Directions are azimuths in the global frame about the robot's base.
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

namespace sins {

// Instant of every point relative to the stamp of the message [s]. Understood: "time"/"t"/"offset_time" as float32 [s] (Velodyne) or uint32
// [ns] (Ouster), "timestamp" as float64, absolute [s]. False when there is none or when it cannot be right (more than 0.25 s off the stamp).
inline bool pointTimes(const sensor_msgs::msg::PointCloud2& m, std::vector<float>& out) {
    using F = sensor_msgs::msg::PointField;
    const F* f = nullptr;
    for (const auto& x : m.fields)
        if (((x.name == "time" || x.name == "t" || x.name == "offset_time") && (x.datatype == F::FLOAT32 || x.datatype == F::UINT32)) ||
            (x.name == "timestamp" && x.datatype == F::FLOAT64)) { f = &x; break; }
    out.clear();
    if (!f || m.point_step == 0 || m.is_bigendian) return false;
    const double stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec;
    const size_t w = m.width, n = w * m.height;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = m.data.data() + (i / w) * m.row_step + (i % w) * m.point_step + f->offset;
        double t;
        if (f->datatype == F::FLOAT32) { float v; std::memcpy(&v, p, 4); t = v; }
        else if (f->datatype == F::UINT32) { uint32_t v; std::memcpy(&v, p, 4); t = 1e-9 * v; }
        else { double v; std::memcpy(&v, p, 8); t = v - stamp; }
        if (!std::isfinite(t) || std::abs(t) > 0.25) { out.clear(); return false; }
        out[i] = static_cast<float>(t);
    }
    return n > 0;
}

class ScanTimeTable {
public:
    static constexpr int kBins = 72;

    // median instant per 5 deg; an empty direction takes the nearest one that has points
    void build(const std::vector<float>& az, const std::vector<float>& t) {
        std::vector<std::vector<float>> b(kBins);
        for (size_t i = 0; i < az.size(); ++i) b[bin(az[i])].push_back(t[i]);
        std::vector<float> v(kBins, std::numeric_limits<float>::quiet_NaN());
        for (int k = 0; k < kBins; ++k)
            if (!b[k].empty()) { std::nth_element(b[k].begin(), b[k].begin() + b[k].size() / 2, b[k].end()); v[k] = b[k][b[k].size() / 2]; }
        t_ = v;
        for (int k = 0; k < kBins; ++k)
            for (int d = 1; d <= kBins / 2 && !std::isfinite(t_[k]); ++d) {
                if (std::isfinite(v[(k + d) % kBins])) t_[k] = v[(k + d) % kBins];
                else if (std::isfinite(v[(k - d + kBins) % kBins])) t_[k] = v[(k - d + kBins) % kBins];
            }
        if (!std::isfinite(t_[0])) t_.clear();
    }
    bool empty() const { return t_.empty(); }
    // instant relative to the stamp of what lies in direction (dx, dy) from the base
    double at(double dx, double dy) const { return t_.empty() ? 0.0 : t_[bin(static_cast<float>(std::atan2(dy, dx)))]; }

    // carried by a LaserScan: ranges = the instants [s], not distances
    sensor_msgs::msg::LaserScan toMsg(const std_msgs::msg::Header& h) const {
        sensor_msgs::msg::LaserScan m;
        m.header = h; m.angle_min = static_cast<float>(-M_PI); m.angle_increment = static_cast<float>(2.0 * M_PI / kBins);
        m.angle_max = static_cast<float>(M_PI); m.ranges = t_;
        return m;
    }
    static ScanTimeTable fromMsg(const sensor_msgs::msg::LaserScan& m) {
        ScanTimeTable t;
        if (m.ranges.size() == static_cast<size_t>(kBins)) t.t_ = m.ranges;
        return t;
    }

private:
    static int bin(float a) { return std::clamp(static_cast<int>((a + M_PI) / (2.0 * M_PI) * kBins), 0, kBins - 1); }
    std::vector<float> t_;
};

}  // namespace sins

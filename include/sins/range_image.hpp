#pragma once
// The full LiDAR scan as an image of distances seen from the sensor: one cell every 0.7 deg of azimuth and elevation, holding the NEAREST return in
// centimetres, 0 = no return. preprocessing_node publishes it (/sins/lidar/range_image, 16UC1, about 260 KB, the ground included: a ray that reached the
// ground proves that nothing stood before it); tracker_node reads from it whether a place was seen empty (track_free_before_share).
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sins::range_image {
constexpr double kCell = 0.7 * M_PI / 180.0;
constexpr int kCols = static_cast<int>(2.0 * M_PI / kCell) + 1, kRows = static_cast<int>(M_PI / kCell) + 1;
constexpr double kMinRange = 0.8;   // [m] nearer returns are the robot itself

// index of the cell a sensor-frame point falls in; r = its distance from the sensor
inline int cell(double x, double y, double z, double r) {
    const int a = static_cast<int>((std::atan2(y, x) + M_PI) / kCell);
    const int e = static_cast<int>((std::asin(std::clamp(z / r, -1.0, 1.0)) + M_PI / 2.0) / kCell);
    return std::clamp(e, 0, kRows - 1) * kCols + std::clamp(a, 0, kCols - 1);
}

inline void add(uint16_t* img, double x, double y, double z) {
    const double r = std::sqrt(x * x + y * y + z * z);
    if (!(r > kMinRange) || r > 600.0) return;   // also false on NaN
    uint16_t& c = img[cell(x, y, z, r)];
    const auto cm = static_cast<uint16_t>(std::lround(r * 100.0));
    if (c == 0 || cm < c) c = cm;
}

// true if the scan saw past this sensor-frame point: the nearest return of its cell lies beyond it by more than max(0.3 m, 2% of the distance)
inline bool sawPast(const uint16_t* img, const Eigen::Vector3d& p) {
    const double r = p.norm();
    if (r <= kMinRange) return false;
    const uint16_t c = img[cell(p.x(), p.y(), p.z(), r)];
    return c != 0 && c * 0.01 > r + std::max(0.3, 0.02 * r);
}

// 1: the scan saw past this sensor-frame point (as sawPast); 0: a return where the point is; -1: hidden behind something nearer, or no return
inline int compare(const uint16_t* img, const Eigen::Vector3d& p) {
    const double r = p.norm();
    if (r <= kMinRange) return -1;
    const uint16_t c = img[cell(p.x(), p.y(), p.z(), r)];
    if (c == 0) return -1;
    const double d = c * 0.01 - r, tol = std::max(0.3, 0.02 * r);
    return d > tol ? 1 : d < -tol ? -1 : 0;
}
}  // namespace sins::range_image

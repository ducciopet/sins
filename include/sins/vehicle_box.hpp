// Vehicle box completion on the PUBLISHED obstacles (tracker_node, track_vehicle_box, default off). Output only: the
// track state, the association and /sins/tracker/tracks (read back by dbscan_detector_node) are never touched.
//
// The scan and the cameras often see one face of a vehicle, so its box covers that face only and its centre is metres
// off. A memory with one entry per VEHICLE (a partly seen vehicle changes track id often) keeps
//  - its size, once `confirm` scans agree on it (20%) and only from views longer than any vehicle's width (`face`);
//  - for a parked vehicle its place, once `confirm` scans agree on the pose too, until `confirm` scans in a row stick
//    out of it or it moves.
// The published box is the remembered place, or the visible box extended to the remembered size on the side away from
// the robot. Before any length was seen, a face as wide as a vehicle (`rear`..`face`, thinner than half its width) is
// taken as a front/rear end and gets the class size behind it; a smaller fragment is left as it is. Other vehicle-class or
// unclassified, non-dynamic boxes centred inside the published one are joined to it; a box of any other class (person,
// bicycle...) never is. The vehicle keeps the id it was first published with.
// Reference implementation and offline study: jo_sim eval/scripts/analysis/vehicle_box.py (mode RI).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <limits>
#include <list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sins {

class VehicleBoxCompleter {
public:
    struct Box { double x{0}, y{0}, l{0}, w{0}, yaw{0}; };
    struct ClassSize { double max_l, max_w, l, w; };              // cap of a credible view; default size
    struct Obstacle {
        int id{0};
        Box box;
        double vx{0}, vy{0}, age{0};
        bool dynamic{false};
        std::string cls;                                           // "" = unclassified
        // results
        int out_id{0};
        bool keep{true}, changed{false};
    };

    std::map<std::string, ClassSize> classes{{"car", {5.5, 2.3, 4.5, 1.8}}, {"truck", {12.0, 3.0, 5.5, 2.0}}, {"bus", {14.0, 3.0, 10.0, 2.5}}};
    double forget{10.0};    // [s] an entry without a view this long is dropped
    double margin{0.5};     // [m] a view belongs to the entry whose published box contains its centre, + margin
    double moving{0.5};     // [m/s]
    double face{2.5};       // [m] a longer side cannot be a vehicle's width
    double rear{1.4};       // [m] narrowest vehicle end
    int confirm{3};         // scans

    void process(double t, double rx, double ry, std::vector<Obstacle>& obs) {
        mem_.remove_if([&](const Entry& e) { return t - e.t > forget; });
        const size_t n = obs.size();
        std::vector<Box> raw(n);
        std::vector<size_t> cand;
        for (size_t i = 0; i < n; ++i) {
            auto& o = obs[i];
            o.out_id = o.id; o.keep = true; o.changed = false;
            raw[i] = longSideFirst(o.box);
            if (classes.count(o.cls)) track_cls_[o.id] = o.cls;
            else if (!o.cls.empty()) track_cls_.erase(o.id);
            if (track_cls_.count(o.id)) cand.push_back(i);
        }
        std::stable_sort(cand.begin(), cand.end(), [&](size_t a, size_t b) { return raw[a].l * raw[a].w > raw[b].l * raw[b].w; });
        std::vector<std::pair<Entry*, std::vector<size_t>>> used;
        for (size_t i : cand) {
            Entry& e = entryOf(t, obs[i], raw[i]);
            auto it = std::find_if(used.begin(), used.end(), [&](const auto& u) { return u.first == &e; });
            if (it == used.end()) used.push_back({&e, {i}});
            else it->second.push_back(i);
        }
        for (auto& [e, views] : used) {
            size_t h = views.front();                              // host = the entry's track of the last scan, else the oldest
            auto rank = [&](size_t i) { return std::make_pair(e->has_host && obs[i].id == e->host, obs[i].age); };
            for (size_t i : views) if (rank(i) > rank(h)) h = i;
            e->cls = track_cls_[obs[h].id];
            const bool mov = obs[h].dynamic && std::hypot(obs[h].vx, obs[h].vy) > moving;
            const Box& b = raw[h];
            const Box out = publishedBox(*e, b, raw[views.front()], mov, rx, ry, std::atan2(obs[h].vy, obs[h].vx));
            e->pub = out; e->host = obs[h].id; e->has_host = true;
            obs[h].changed = out.x != b.x || out.y != b.y || out.l != b.l || out.w != b.w || out.yaw != b.yaw;
            obs[h].box = out;
            obs[h].out_id = e->id;
            for (size_t i = 0; i < n; ++i)
                if (i != h && obs[i].keep && (obs[i].cls.empty() || classes.count(obs[i].cls)) && !obs[i].dynamic && contains(out, raw[i].x, raw[i].y, 0.0))
                    obs[i].keep = false;
        }
        std::set<int> seen;                                        // one id per scan
        for (auto& o : obs)
            if (o.keep) { if (seen.count(o.out_id)) o.out_id = o.id; seen.insert(o.out_id); }
    }

private:
    struct Entry {
        double t{0};
        int id{0}, host{0};
        bool has_host{false};
        std::string cls;
        std::set<int> ids;
        Box pub;
        std::deque<Box> views;
        std::optional<Box> place;                                  // parked: the remembered box
        std::optional<std::pair<double, double>> size;
        int out{0};                                                // scans in a row sticking out of `place`
    };
    std::list<Entry> mem_;
    std::map<int, std::string> track_cls_;

    static Box longSideFirst(const Box& b) { return b.l >= b.w ? b : Box{b.x, b.y, b.w, b.l, b.yaw + M_PI / 2}; }
    static std::pair<double, double> local(double px, double py, double x, double y, double yaw) {
        const double dx = px - x, dy = py - y, c = std::cos(yaw), s = std::sin(yaw);
        return {c * dx + s * dy, -s * dx + c * dy};
    }
    static bool contains(const Box& b, double x, double y, double m) {
        const auto [u, v] = local(x, y, b.x, b.y, b.yaw);
        return std::abs(u) <= b.l / 2 + m && std::abs(v) <= b.w / 2 + m;
    }
    static std::array<std::pair<double, double>, 4> corners(const Box& b) {
        const double c = std::cos(b.yaw), s = std::sin(b.yaw);
        std::array<std::pair<double, double>, 4> p;
        int k = 0;
        for (int i : {-1, 1}) for (int j : {-1, 1})
            p[k++] = {b.x + c * i * b.l / 2 - s * j * b.w / 2, b.y + s * i * b.l / 2 + c * j * b.w / 2};
        return p;
    }
    static double yawDiff(double a, double b) {                    // of undirected axes, [0, pi/2]
        double d = std::fmod(a - b + M_PI / 2, M_PI);
        if (d < 0) d += M_PI;
        return std::abs(d - M_PI / 2);
    }
    static bool sameLength(const Box& a, const Box& b) { return std::abs(a.l - b.l) <= 0.2 * std::max(a.l, b.l); }
    static bool samePose(const Box& a, const Box& b) { return std::hypot(a.x - b.x, a.y - b.y) <= 0.5 && yawDiff(a.yaw, b.yaw) <= 20.0 * M_PI / 180.0 && sameLength(a, b); }
    // [lo, hi] grown to `size` on the side away from the robot's coordinate r (both sides when the robot is alongside)
    static std::pair<double, double> grow(double lo, double hi, double size, double r) {
        if (hi - lo >= size) return {lo, hi};
        if (r < lo) return {lo, lo + size};
        if (r > hi) return {hi - size, hi};
        const double m = (lo + hi) / 2;
        return {m - size / 2, m + size / 2};
    }
    static Box extend(const Box& b, double l, double w, double rx, double ry, double axis) {
        double u0 = std::numeric_limits<double>::infinity(), v0 = u0, u1 = -u0, v1 = -u0;
        for (const auto& [px, py] : corners(b)) {
            const auto [u, v] = local(px, py, b.x, b.y, axis);
            u0 = std::min(u0, u); u1 = std::max(u1, u); v0 = std::min(v0, v); v1 = std::max(v1, v);
        }
        const auto [ru, rv] = local(rx, ry, b.x, b.y, axis);
        std::tie(u0, u1) = grow(u0, u1, l, ru);
        std::tie(v0, v1) = grow(v0, v1, w, rv);
        const double U = (u0 + u1) / 2, V = (v0 + v1) / 2, c = std::cos(axis), s = std::sin(axis);
        return {b.x + c * U - s * V, b.y + s * U + c * V, u1 - u0, v1 - v0, axis};
    }

    Entry& entryOf(double t, const Obstacle& o, const Box& b) {
        auto it = std::find_if(mem_.begin(), mem_.end(), [&](const Entry& e) {
            return e.ids.count(o.id) && std::hypot(b.x - e.pub.x, b.y - e.pub.y) < classes.at(e.cls).max_l / 2 + 1; });
        if (it == mem_.end())
            it = std::find_if(mem_.begin(), mem_.end(), [&](const Entry& e) { return contains(e.pub, b.x, b.y, margin); });
        if (it == mem_.end()) {
            Entry e;
            e.id = o.id; e.cls = track_cls_[o.id]; e.pub = b;
            it = mem_.insert(mem_.end(), e);
        }
        it->ids.insert(o.id);
        it->t = t;
        return *it;
    }

    // b = the host's view, big = the largest view of this scan
    Box publishedBox(Entry& e, const Box& b, const Box& big, bool mov, double rx, double ry, double vyaw) const {
        const ClassSize& k = classes.at(e.cls);
        if (big.l >= face && big.l <= k.max_l && big.w <= k.max_w) {
            e.views.push_back(big);
            if (e.views.size() > 10) e.views.pop_front();
            const auto votes = [&](auto same) { return std::count_if(e.views.begin(), e.views.end(), [&](const Box& v) { return same(big, v); }); };
            if (votes(sameLength) >= confirm && (!e.size || big.l * big.w > e.size->first * e.size->second)) e.size = {big.l, big.w};
            if (!mov && votes(samePose) >= confirm && (!e.place || big.l * big.w > e.place->l * e.place->w)) e.place = big;
        }
        if (e.place) {
            const auto c = corners(b);
            e.out = std::all_of(c.begin(), c.end(), [&](const auto& p) { return contains(*e.place, p.first, p.second, 0.3); }) ? 0 : e.out + 1;
            if (mov || e.out >= confirm) { e.place.reset(); e.out = 0; }
        }
        if (e.place) return *e.place;
        if (b.l >= face) return e.size ? extend(b, e.size->first, e.size->second, rx, ry, b.yaw) : b;
        if (mov) return e.size ? extend(b, e.size->first, e.size->second, rx, ry, vyaw) : b;
        if (b.l >= rear && b.w < 0.5 * b.l)
            return extend(b, e.size ? e.size->first : k.l, e.size ? e.size->second : k.w, rx, ry, b.yaw + M_PI / 2);
        return b;
    }
};

}  // namespace sins

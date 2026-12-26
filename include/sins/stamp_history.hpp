// Short history of a value that another node publishes, looked up by STAMP: the choice depends on the data, not on which message
// happened to arrive first (repeatable runs, 26/12/2026).
#pragma once
#include <deque>
#include <utility>

namespace sins {

template <typename T>
class StampHistory {
public:
    explicit StampHistory(size_t keep = 12) : keep_(keep) {}

    // values come in stamp order; a second message with the same stamp is ignored
    void push(double t, T v) {
        if (!h_.empty() && t < h_.back().first - 1.0) h_.clear();   // clock jumped back (bag loop)
        if (!h_.empty() && t <= h_.back().first) return;
        h_.emplace_back(t, std::move(v));
        while (h_.size() > keep_) h_.pop_front();
    }

    // the newest value taken at least min_age before t; nullptr = none
    const T* at(double t, double min_age) const {
        for (auto it = h_.rbegin(); it != h_.rend(); ++it)
            if (t - it->first >= min_age - 1e-6) return &it->second;
        return nullptr;
    }

    // stamp of the value at() returns; a large negative number = none
    double stampAt(double t, double min_age) const {
        for (auto it = h_.rbegin(); it != h_.rend(); ++it)
            if (t - it->first >= min_age - 1e-6) return it->first;
        return -1e18;
    }

private:
    size_t keep_;
    std::deque<std::pair<double, T>> h_;
};

}  // namespace sins

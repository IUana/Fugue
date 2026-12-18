#include "metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace lantern {

namespace {

std::string fmt_double(double v) {
    if (std::isinf(v)) {
        return v > 0 ? "+Inf" : "-Inf";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.10g", v);
    return buf;
}

std::string join_labels(const std::string & a, const std::string & b) {
    if (a.empty()) {
        return b;
    }
    return b.empty() ? a : a + "," + b;
}

} // namespace

Histogram::Histogram(std::vector<double> bounds) : bounds_(std::move(bounds)), counts_(bounds_.size() + 1, 0) {
    std::sort(bounds_.begin(), bounds_.end());
}

void Histogram::observe(double v) {
    const auto i = static_cast<size_t>(std::lower_bound(bounds_.begin(), bounds_.end(), v) - bounds_.begin());
    ++counts_[i];
    sum_ += v;
    ++count_;
}

void Histogram::render(std::string & out, const std::string & name, const std::string & labels) const {
    uint64_t cum = 0;
    for (size_t i = 0; i <= bounds_.size(); ++i) {
        cum += counts_[i];
        const double le = i < bounds_.size() ? bounds_[i] : INFINITY;
        prom_sample(out, name + "_bucket", join_labels(labels, "le=\"" + fmt_double(le) + "\""), static_cast<double>(cum));
    }
    prom_sample(out, name + "_sum", labels, sum_);
    prom_sample(out, name + "_count", labels, static_cast<double>(count_));
}

void prom_header(std::string & out, const std::string & name, const char * type, const std::string & help) {
    out += "# HELP " + name + " " + help + "\n";
    out += "# TYPE " + name + " " + type + "\n";
}

void prom_sample(std::string & out, const std::string & name, const std::string & labels, double value) {
    out += name;
    if (!labels.empty()) {
        out += "{" + labels + "}";
    }
    out += " " + fmt_double(value) + "\n";
}

} // namespace lantern

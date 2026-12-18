#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lantern {

// Prometheus histogram with fixed upper bounds. Not thread-safe; the owner locks.
class Histogram {
public:
    explicit Histogram(std::vector<double> bounds);

    void observe(double v);

    // Writes the _bucket, _sum and _count series. labels is "" or like `priority="interactive"`.
    void render(std::string & out, const std::string & name, const std::string & labels) const;

    uint64_t count() const { return count_; }
    double   sum() const { return sum_; }

private:
    std::vector<double>   bounds_;
    std::vector<uint64_t> counts_; // per bucket, not cumulative; last one is +Inf
    double                sum_   = 0;
    uint64_t              count_ = 0;
};

// Helpers for the Prometheus text format.
void prom_header(std::string & out, const std::string & name, const char * type, const std::string & help);
void prom_sample(std::string & out, const std::string & name, const std::string & labels, double value);

} // namespace lantern

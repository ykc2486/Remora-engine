// Match statistics on game pairs. penta[k] counts pairs in which engine A scored k/2 points of 2.
#pragma once

#include <array>
#include <cmath>
#include <limits>

namespace match {

using Penta = std::array<int, 5>;

// SPRT with alpha = beta = 0.05: stop when the LLR leaves (-SPRT_BOUND, SPRT_BOUND).
inline const double SPRT_BOUND = std::log(19.0);
// The normal approximation means nothing on a handful of pairs.
constexpr int SPRT_MIN_PAIRS = 16;

inline double score_from_elo(double elo) { return 1 / (1 + std::pow(10, -elo / 400)); }

inline double elo_from_score(double score) {
    if (score <= 0) return -std::numeric_limits<double>::infinity();
    if (score >= 1) return std::numeric_limits<double>::infinity();
    return -400 * std::log10(1 / score - 1);
}

inline int pairs(const Penta& penta) { return penta[0] + penta[1] + penta[2] + penta[3] + penta[4]; }

struct Moments {
    double pairs = 0, mean = 0.5, variance = 0;  // of the per-game score of a pair, 0..1
};

// `floor` replaces empty bins, so that the variance of a one-sided result is not zero.
inline Moments moments(const Penta& penta, double floor = 0) {
    Moments m;
    double sum = 0, squares = 0;
    for (int k = 0; k < 5; ++k) {
        const double n = penta[k] ? penta[k] : floor;
        m.pairs += n;
        sum += n * k / 4;
        squares += n * k * k / 16;
    }
    if (m.pairs > 0) {
        m.mean = sum / m.pairs;
        m.variance = squares / m.pairs - m.mean * m.mean;
    }
    return m;
}

struct Estimate {
    double elo = 0, margin = std::numeric_limits<double>::infinity();  // 95%
};

inline Estimate estimate(const Penta& penta) {
    const Moments m = moments(penta);
    if (m.pairs == 0) return {};
    const double error = 1.959964 * std::sqrt(m.variance / m.pairs);
    const double low = elo_from_score(m.mean - error), high = elo_from_score(m.mean + error);
    Estimate e{elo_from_score(m.mean)};
    if (std::isfinite(low) && std::isfinite(high)) e.margin = (high - low) / 2;
    return e;
}

// Log-likelihood ratio of H1 (elo1) against H0 (elo0), normal approximation.
inline double llr(const Penta& penta, double elo0, double elo1) {
    if (penta == Penta{}) return 0;
    const Moments m = moments(penta, 1e-3);
    const double s0 = score_from_elo(elo0), s1 = score_from_elo(elo1);
    return m.pairs * (s1 - s0) * (2 * m.mean - s0 - s1) / (2 * m.variance);
}

// +1: accept H1, -1: accept H0, 0: undecided.
inline int sprt_verdict(const Penta& penta, double elo0, double elo1) {
    if (pairs(penta) < SPRT_MIN_PAIRS) return 0;
    const double value = llr(penta, elo0, elo1);
    return value >= SPRT_BOUND ? 1 : value <= -SPRT_BOUND ? -1 : 0;
}

}  // namespace match

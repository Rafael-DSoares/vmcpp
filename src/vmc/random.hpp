#pragma once

#include <algorithm>
#include <boost/random/xoshiro.hpp>
#include <cstdint>
#include <stdexcept>

#include "vmc/types.hpp"

namespace vmc
{
    // xoshiro256 generator.
    // Independent streams (Markov chains, jobs, MPI ranks) come from the SAME seed and a
    // different `stream` index: each stream is jumped 2^128 steps ahead, so they never overlap.
    class Random
    {
    public:
        explicit Random(uint64_t seed = 42, uint64_t stream = 0) : rng_(seed)
        {
            for (uint64_t s = 0; s < stream; ++s)
                rng_.jump();
        }

        // uniform in [0, 1)
        double uniform() { return rng_(); }

        // uniform in {0, ..., n-1}
        int uniform_int(int n) { return std::min(static_cast<int>(uniform() * n), n - 1); }

        // index i in {0, ..., w.size()-1} with probability w_i / sum(w).
        // Weights need not be normalized; they must be >= 0 with a positive sum.
        int sample_discrete(const Vec<double> &w)
        {
            const double target = uniform() * w.sum();
            double cumulative = 0.0;
            int last = -1; // last index with positive weight (fallback against round-off)
            for (int i = 0; i < w.size(); ++i)
            {
                if (w(i) <= 0.0)
                    continue;
                cumulative += w(i);
                last = i;
                if (target < cumulative)
                    return i;
            }
            if (last < 0)
                throw std::invalid_argument("Random::sample_discrete: all weights are zero");
            return last;
        }

    private:
        boost::random::xoshiro256d rng_;
    };

} // namespace vmc

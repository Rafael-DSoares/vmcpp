#pragma once

#include <algorithm>
#include <boost/random/xoshiro.hpp>
#include <cstdint>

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

    private:
        boost::random::xoshiro256d rng_;
    };

} // namespace vmc

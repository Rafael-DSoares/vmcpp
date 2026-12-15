#pragma once
// sampler.hpp — Metropolis sampling of a spin wave function.
//
//   Walker<WF>   one Markov chain (configuration + ansatz-specific State + its own RNG)
//   Samples<T>   binned measurement data of several chains
//   Sampler<WF>  a set of persistent, independent chains run in parallel (OpenMP)
//   run_chains   one-shot convenience wrapper around Sampler
//
// ---------------------------------------------------------------------------------------------
// Requirements on the wave-function class WF
// ---------------------------------------------------------------------------------------------
//   using scalar = double or std::complex<double>;
//   struct State;                                       // ansatz-specific cache (inverse matrix, ...)
//   Config initial_config(Random &rng) const;           // random starting configuration
//   State  init_state(const Config &cfg) const;         // build State from scratch;
//                                                       //   throws vmc::ZeroAmplitude if psi(cfg) = 0
//   scalar ratio(const State &, const Config &, const Move &) const;   // psi(cfg') / psi(cfg)
//   void   update(State &, const Config &, const Move &) const;        // called BEFORE apply_move
//
// Thread safety: all walkers share ONE const WF and call it concurrently. These member functions
// must therefore not modify any data inside WF (no `mutable` caches or scratch buffers in WF);
// per-chain scratch space belongs in State.
//
// Conventions: all counts (sweeps, bins, chains) are int64_t, matching Eigen::Index. Negative
// values are rejected with std::invalid_argument instead of silently wrapping around.
// ---------------------------------------------------------------------------------------------

#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include "vmc/errors.hpp"
#include "vmc/hamiltonian.hpp"
#include "vmc/types.hpp"
#include "vmc/random.hpp"

namespace vmc
{

    // =============================================================================================
    // Walker: a single Markov chain
    // =============================================================================================
    //
    // alignas(64): walkers are stored contiguously in Sampler and each thread writes its walker's
    // RNG state and counters on every step. Aligning to a cache line keeps two threads from
    // writing to the same line (false sharing). Requires C++17 (aligned new in std::vector).
    template <class WF>
    class Walker // alignas(64)
    {
    public:
        using T = typename WF::scalar; // double or std::complex<double>, set by the ansatz

    private:
        const WF &wf_;                     // shared wave function (must outlive the walker)
        Random rng_;                       // this chain's own RNG stream (random.hpp)
        Config cfg_;                       // current spin configuration
        typename WF::State st_;            // ansatz-specific cache for the current configuration
        int64_t accepted_ = 0;             // accepted moves (whole lifetime of the walker)
        int64_t proposed_ = 0;             // proposed moves (whole lifetime of the walker)
        int64_t n_reinit_ = 0;             // times reset_state() had to draw a new configuration
        int64_t max_tries_;                // attempts in init() to find a configuration with psi != 0
        int64_t refresh_every_;            // rebuild State every this many sweeps (<= 0: never)
        int64_t sweeps_since_refresh_ = 0; // sweeps since the last refresh()

        // Draw initial_config() until psi != 0, at most max_tries_ times.
        void init()
        {
            for (int64_t k = 0; k < max_tries_; ++k)
            {
                cfg_ = wf_.initial_config(rng_);
                check_both_spins();
                try
                {
                    st_ = wf_.init_state(cfg_);
                    return;
                }
                catch (const ZeroAmplitude &)
                {
                    // psi(cfg) = 0: draw another configuration
                }
            }
            throw std::runtime_error("Walker: no configuration with psi != 0 after " +
                                     std::to_string(max_tries_) + " tries");
        }

        void check_both_spins() const
        {
            const int64_t N = static_cast<int64_t>(cfg_.size());
            if (N < 2)
                throw std::invalid_argument("Walker: need at least 2 sites");
            for (int64_t i = 1; i < N; ++i)
                if (cfg_.sigma(i) != cfg_.sigma(0))
                    return;
            throw std::invalid_argument("Walker: configuration is fully polarized; "
                                        "exchange moves need both up and down spins");
        }

    public:
        // Chain `stream` of `seed`: distinct streams never overlap (see random.hpp).
        // Starts from wf.initial_config(), redrawn while psi(config) = 0 (at most max_tries times).
        // refresh_every: rebuild the State every this many sweeps (<= 0: never).
        Walker(const WF &wf, int64_t refresh_every, int64_t max_tries, uint64_t seed, uint64_t stream)
            : wf_(wf), rng_(seed, stream), max_tries_(max_tries), refresh_every_(refresh_every)
        {
            if (max_tries_ < 1)
            {
                throw std::invalid_argument("Walker: max_tries must be >= 1");
            }
            init();
        }

        // A temporary wave function is rejected at compile time: the walker keeps a reference to wf,
        // which would dangle. Pass a named object that outlives the walker.
        Walker(const WF &&, int64_t, int64_t, uint64_t, uint64_t) = delete;

        // Call after the wave function's parameters changed (wf.set_params): rebuilds the State
        // for the current configuration. If psi(config) = 0 with the new parameters, draws a new
        // starting configuration and thermalizes it with n_therm_new sweeps (counted in n_reinit()).
        void reset_state(int64_t n_therm_new = 0)
        {
            if (n_therm_new < 0)
                throw std::invalid_argument("Walker::reset_state: n_therm_new must be >= 0");

            try
            {
                refresh();
            }
            catch (const ZeroAmplitude &)
            {
                init();
                ++n_reinit_;
                for (int64_t t = 0; t < n_therm_new; ++t)
                    sweep();
            }
        }

        // ---------------------------------------------------------------- Metropolis moves

        // One Metropolis exchange move. Proposal: i uniform over all sites, j redrawn uniformly
        // until sigma_j != sigma_i. Summed over the two orderings (i,j) and (j,i) of the same
        // exchange, the proposal probability is symmetric, so the acceptance is min(1, |psi'/psi|^2).
        // Uses only cfg_ for the proposal, never the ansatz-specific State.
        void step()
        {
            const int64_t N = static_cast<int64_t>(cfg_.size());

            Move m{rng_.uniform_int(N), rng_.uniform_int(N)};

            while (cfg_.sigma(m.i) == cfg_.sigma(m.j))
            {
                m.j = rng_.uniform_int(N); // redrawing j alone is enough
            }

            ++proposed_;
            const double p = std::norm(wf_.ratio(st_, cfg_, m)); // |psi'/psi|^2
            // p >= 1: always accept, no random number needed.
            if (p >= 1.0 || rng_.uniform() < p)
            {
                wf_.update(st_, cfg_, m); // BEFORE apply_move: update needs the old configuration
                apply_move(cfg_, m);
                ++accepted_;
            }
        }

        void refresh()
        {
            st_ = wf_.init_state(cfg_);
            sweeps_since_refresh_ = 0;
        }

        // One sweep = N proposed moves; refreshes the State automatically every refresh_every_ sweeps.
        void sweep()
        {
            const int64_t N = static_cast<int64_t>(cfg_.size());
            for (int64_t k = 0; k < N; ++k)
                step();
            if (refresh_every_ > 0 && ++sweeps_since_refresh_ >= refresh_every_)
                refresh();
        }

        void thermalize(int64_t n_sweeps)
        {
            for (int64_t t = 0; t < n_sweeps; ++t)
                sweep();
        }


        // After every measured sweep, measure(wf, state, config) must return a Vec<T> of
        // K = out.cols() values. out(b, k) is the average of value k over bin b
        // (bin = 1 gives the full time series).
        //
        // out: preallocated by the caller (n_bins x K). Eigen::Ref so that a block of a larger
        //      matrix can be passed and filled in place.
        // The State is rebuilt every refresh_every_ sweeps (set in the constructor) to remove
        //      round-off drift of the Sherman–Morrison updates.
        // Complex T: for a Hermitian observable the per-sample local estimator is complex in
        // general; only its average is real. Keep complex values here and take .real() after
        // averaging. A large imaginary part of the final average signals a non-Hermitian
        // estimator or too few samples.
        
        template <class F>
        void run(int64_t n_therm, int64_t bin, F &&measure, Eigen::Ref<Mat<T>> out)
        {
            if (n_therm < 0)
            {
                throw std::invalid_argument("Walker::run: n_therm must be >= 0");
            }

            if (bin < 1)
            {
                throw std::invalid_argument("Walker::run: bin must be >= 1");
            }

            thermalize(n_therm);

            refresh(); // start measuring from an exact State

            const Eigen::Index K = out.cols();
            Vec<T> acc(K); // accumulate

            for (Eigen::Index b = 0; b < out.rows(); ++b)
            {
                acc.setZero();
                for (int64_t s = 0; s < bin; ++s)
                {
                    sweep();
                    const Vec<T> v = measure(wf_, st_, cfg_);
                    if (v.size() != K)
                        throw std::runtime_error("Walker::run: measure returned " + std::to_string(v.size()) +
                                                 " values, expected " + std::to_string(K));
                    acc += v;
                }
                out.row(b) = (acc / T(double(bin))).transpose();
            }
        }

        const WF &wf() const { return wf_; }
        const Config &config() const { return cfg_; }
        const typename WF::State &state() const { return st_; }
        int64_t accepted() const { return accepted_; }
        int64_t proposed() const { return proposed_; }
        int64_t n_reinit() const { return n_reinit_; }
        double acceptance() const { return proposed_ > 0 ? double(accepted_) / double(proposed_) : 0.0; }
        int64_t refresh_every() const { return refresh_every_; }
    };

    // =============================================================================================
    // Samples: result of Sampler::run / run_chains
    // =============================================================================================
    //
    // data[c] is chain c, an (n_bins x K) matrix: row b = average over the b-th bin of `bin`
    // sweeps. Each chain owns its matrix, so every thread writes only its own.
    // accepted / proposed count the moves of that run only.
    template <class T>
    struct Samples
    {
        std::vector<Mat<T>> data;               // n_chains entries, each n_bins x K
        int64_t bin = 1;                        // sweeps per row
        Eigen::Matrix<int64_t, -1, 1> accepted; // per chain
        Eigen::Matrix<int64_t, -1, 1> proposed; // per chain

        int64_t n_chains() const { return static_cast<int64_t>(data.size()); }
        Eigen::Index n_bins() const { return data.empty() ? 0 : data[0].rows(); }
        Eigen::Index n_obs() const { return data.empty() ? 0 : data[0].cols(); }
    };


    // =============================================================================================
    // Sampler: independent, persistent chains in parallel
    // =============================================================================================
    // Chain c uses Random(seed, c) and its own initial_config. Walkers keep their configurations
    // between calls to run(), so repeated runs (e.g. SR iterations) only need a short
    // re-thermalization. Parallel over chains with OpenMP, serial without it. data[c] always holds
    // chain c, so the output does not depend on the number of threads.
    template <class WF>
    class Sampler
    {
    public:
        using T = typename WF::scalar;

    private:
        std::vector<Walker<WF>> walkers_; // a vector of walkers

        // f(c) for every chain c, in parallel. Exceptions must not leave an OpenMP region, so the
        // first one is stored and rethrown after the loop (the other chains still run to the end).
        template <class F>
        void for_each_chain(F &&f)
        {
            const int64_t n = n_chains();
            std::exception_ptr error = nullptr;
#pragma omp parallel for schedule(dynamic)
            for (int64_t c = 0; c < n; ++c)
            {
                try
                {
                    f(c);
                }
                catch (...)
                {
#pragma omp critical(vmc_sampler_error)
                    if (!error)
                        error = std::current_exception();
                }
            }
            if (error)
                std::rethrow_exception(error);
        }

    public:
        // wf must outlive the Sampler (walkers keep a reference to it).
        // refresh_every, max_tries: see Walker. Chain c uses Random(seed, c).
        Sampler(const WF &wf, int64_t n_chains, int64_t refresh_every, int64_t max_tries, uint64_t seed)
        {
            if (n_chains < 1)
                throw std::invalid_argument("Sampler: n_chains must be >= 1");

            walkers_.reserve(static_cast<std::size_t>(n_chains));
            
            for (int64_t c = 0; c < n_chains; ++c)
                walkers_.emplace_back(wf, refresh_every, max_tries, seed, static_cast<uint64_t>(c));
        }

        // A temporary wave function is rejected at compile time: the walkers keep a reference to wf,
        // which would dangle. Pass a named object that outlives the Sampler.
        Sampler(const WF &&, int64_t, int64_t, int64_t, uint64_t) = delete;

        // Runs every chain: n_therm sweeps, then n_bins bins of `bin` sweeps (see Walker::run).
        //
        // measure(wf, state, config) -> Vec<T> of a fixed size K. It is called concurrently from
        // several threads, so it must not modify shared data (capture outputs by value or write
        // only to per-chain storage).
        template <class F>
        Samples<T> run(F &&measure, int64_t n_therm, int64_t n_bins, int64_t bin)
        {
            if (n_bins < 1)
                throw std::invalid_argument("Sampler::run: n_bins must be >= 1");

            // Number of observables, determined once (serially) instead of once per chain:
            // saves one full measurement per chain and guarantees the same K everywhere.
            const Walker<WF> &w0 = walkers_.front();
            const Eigen::Index K = measure(w0.wf(), w0.state(), w0.config()).size();

            Samples<T> out;
            out.data.resize(walkers_.size());
            out.bin = bin;
            out.accepted.setZero(n_chains());
            out.proposed.setZero(n_chains());

            for_each_chain(
                [&](int64_t c)
                {
                    Walker<WF> &w = walkers_[c];
                    const int64_t acc0 = w.accepted(), prop0 = w.proposed();
                    out.data[c].resize(n_bins, K);
                    w.run(n_therm, bin, measure, out.data[c]);
                    out.accepted(c) = w.accepted() - acc0;
                    out.proposed(c) = w.proposed() - prop0;
                });
            return out;
        }

        // Call after wf.set_params(...): every walker rebuilds its State (see Walker::reset_state).
        // A walker that must restart from a new configuration is thermalized with n_therm_new sweeps.
        void reset_state(int64_t n_therm_new = 0)
        {
            for_each_chain([&](int64_t c)
                           { walkers_[c].reset_state(n_therm_new); });
        }

        int64_t n_chains() const { return static_cast<int64_t>(walkers_.size()); }

        // Total walker restarts in reset_state. Should stay 0; > 0 signals psi = 0 regions.
        int64_t n_reinit() const
        {
            int64_t n = 0;
            for (const auto &w : walkers_)
                n += w.n_reinit();
            return n;
        }

        const Walker<WF> &walker(int64_t c) const { return walkers_[c]; }
    };

    // =============================================================================================
    // One-shot measurement: n_chains fresh chains, n_therm sweeps, then n_bins bins.
    // Energy: measure = energy_observable(H) (hamiltonian.hpp).
    // =============================================================================================
    template <class WF, class F>
    Samples<typename WF::scalar> run_chains(const WF &wf, F &&measure, int64_t n_chains, int64_t n_therm,
                                            int64_t n_bins, int64_t bin, int64_t refresh_every, int64_t max_tries,
                                            uint64_t seed)
    {
        Sampler<WF> sampler(wf, n_chains, refresh_every, max_tries, seed);
        return sampler.run(measure, n_therm, n_bins, bin);
    }

} // namespace vmc
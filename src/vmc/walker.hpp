///// Rafael D. Soares @ 2026
///// Markov-chain walkers and the multi-chain driver.
/////
///// A Walker is one Metropolis chain: it owns its RNG stream, configuration and WF::State,
///// and holds a const reference to the (shared, read-only) wave function. It only uses the
///// generic WF interface of vmc.hpp, so it works for any ansatz.
/////
///// The Walker knows nothing about the Hamiltonian: what is measured after each sweep is a
///// user function measure(wf, state, config) -> Vec<T> (a set of correlators, the energy, ...).
/////
///// A Sampler owns several independent, persistent walkers and runs them in parallel with
///// OpenMP when compiled with -fopenmp, serially otherwise (the pragmas are then ignored); it
///// collects the bin-averaged measurements of every chain in a Samples. run_chains() is the
///// one-shot version (fresh Sampler, one run).

#pragma once
#include <complex>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "vmc/random.hpp"
#include "vmc/types.hpp"

namespace vmc
{
    template <class WF>
    class Walker
    {

    private:
        const WF &wf_;
        Random rng_;
        Config cfg_;
        typename WF::State st_;
        long accepted_ = 0, proposed_ = 0;
        long n_reinit_ = 0; // times reset_state() had to draw a new configuration
        int64_t max_tries_;

        // Draw initial_config() until psi != 0 (at most max_tries_ times).
        void init()
        {
            for (int64_t k = 0; k < max_tries_; ++k)
            {
                cfg_ = wf_.initial_config(rng_);
                try
                {
                    st_ = wf_.init_state(cfg_);
                    return;
                }
                catch (const std::runtime_error &)
                {
                    // psi(cfg) = 0: draw another one
                }
            }
            throw std::runtime_error("Walker: no configuration with psi != 0 after " + std::to_string(max_tries_) +
                                     " tries");
        }

    public:
        using T = typename WF::scalar;

        // Chain `stream` of `seed`: distinct streams never overlap (see random.hpp).
        // Starting config from wf.initial_config(); retried if psi(config) = 0.
        Walker(const WF &wf, uint64_t seed, uint64_t stream, int64_t max_tries = 100)
            : wf_(wf), rng_(seed, stream), max_tries_(max_tries)
        {
            init();
        }

        // After the wave function's parameters changed (wf.set_params): rebuild the State for the
        // current configuration. If psi(config) = 0 with the new parameters, draw a new starting
        // configuration and thermalize it with n_therm_new sweeps (counted in n_reinit()).
        void reset_state(long n_therm_new = 0)
        {
            try
            {
                refresh();
            }
            catch (const std::runtime_error &)
            {
                init();
                ++n_reinit_;
                for (long t = 0; t < n_therm_new; ++t)
                    sweep();
            }
        }

        // ---------------- Metropolis loop ----------------

        // One Metropolis exchange move. Proposal: (i, j) uniform over all antiparallel pairs
        // (redraw until sigma_i != sigma_j) -> symmetric, so accept with min(1, |psi'/psi|^2).
        // Uses only cfg_, never the ansatz-specific State.
        bool step()
        {
            const int64_t N = cfg_.size();
            Move m{rng_.uniform_int(N), rng_.uniform_int(N)};
            
            while (cfg_.sigma(m.i) == cfg_.sigma(m.j))
            {
                m.j = rng_.uniform_int(N); //enough to change one.
            }

            ++proposed_;
            if (rng_.uniform() < std::norm(wf_.ratio(st_, cfg_, m)))
            {
                wf_.update(st_, cfg_, m); // BEFORE apply_move
                apply_move(cfg_, m);
                ++accepted_;
                return true;
            }
            return false;
        }

        // One sweep = num_sites() proposed moves (accepted or not).
        void sweep()
        {
            for (int64_t k = 0; k < cfg_.size(); ++k)
                step();
        }

        // n_therm sweeps without measuring, then out.rows() bins of `bin` sweeps each. After every
        // sweep (accepted moves or not) measure(wf, state, config) returns a Vec<T> of K = out.cols()
        // values; out(b, k) is the average of value k over bin b (bin = 1: full time series).
        // out is preallocated by the caller. refresh() every refresh_every measured sweeps (<= 0: never).
        template <class F>
        void run(long n_therm, long bin, int64_t refresh_every, F &&measure, Eigen::Ref<Mat<T>> out)
        {
            if (bin < 1)
                throw std::invalid_argument("Walker::run: bin must be >= 1");
            for (long t = 0; t < n_therm; ++t)
                sweep();

            refresh();
            long n_meas = 0;
            Vec<T> acc(out.cols());
            for (Eigen::Index b = 0; b < out.rows(); ++b)
            {
                acc.setZero();
                for (long s = 0; s < bin; ++s)
                {
                    sweep();
                    if (refresh_every > 0 && ++n_meas % refresh_every == 0)
                        refresh();
                    const Vec<T> v = measure(wf_, st_, cfg_);
                    if (v.size() != acc.size())
                        throw std::runtime_error("Walker::run: measure returned " + std::to_string(v.size()) +
                                                 " values, expected " + std::to_string(acc.size()));
                    acc += v;
                }
                out.row(b) = (acc / T(bin)).transpose();
            }
        }

        // ---------------------------------------------------------------

        // Rebuild the State from scratch (removes Sherman-Morrison round-off drift).
        void refresh() { st_ = wf_.init_state(cfg_); }

        const WF &wf() const { return wf_; }
        const Config &config() const { return cfg_; }
        const typename WF::State &state() const { return st_; }
        long accepted() const { return accepted_; }
        long proposed() const { return proposed_; }
        long n_reinit() const { return n_reinit_; }
        double acceptance() const { return proposed_ > 0 ? double(accepted_) / proposed_ : 0.0; }
    };

    // Result of run_chains: the measured data of every chain plus acceptance counts.
    // data[c] is chain c (n_bins x K): row b = average over the b-th bin of `bin` sweeps.
    // Each chain owns its matrix, so every thread writes only its own.
    template <class T>
    struct Samples
    {
        std::vector<Mat<T>> data;            // n_chains entries, each n_bins x K
        long bin = 1;                        // sweeps per row
        Eigen::Matrix<long, -1, 1> accepted; // n_chains
        Eigen::Matrix<long, -1, 1> proposed; // n_chains

        int64_t n_chains() const { return static_cast<int64_t>(data.size()); }
        Eigen::Index n_bins() const { return data.empty() ? 0 : data[0].rows(); }
        Eigen::Index n_obs() const { return data.empty() ? 0 : data[0].cols(); }
    };

    // A set of independent, persistent Markov chains: chain c uses Random(seed, c) and its own
    // initial_config. The walkers keep their configurations between calls to run(), so repeated
    // runs (e.g. SR iterations) only need a short re-thermalization.
    // Parallel over chains with OpenMP; serial without it. data[c] always holds chain c, so the
    // output does not depend on the number of threads.
    template <class WF>
    class Sampler
    {
    private:
        std::vector<Walker<WF>> walkers_;

        // f(c) for every chain, in parallel; the first exception is rethrown afterwards
        // (exceptions must not leave an OpenMP region).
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
        using T = typename WF::scalar;

        Sampler(const WF &wf, int64_t n_chains, uint64_t seed)
        {
            walkers_.reserve(n_chains);
            for (int64_t c = 0; c < n_chains; ++c)
                walkers_.emplace_back(wf, seed, static_cast<uint64_t>(c));
        }

        // measure(wf, state, config) -> Vec<T> of a fixed size K (see Walker::run). It is called
        // concurrently from several threads, so it must not modify shared data.
        // accepted / proposed in the result count the moves of THIS run only.
        template <class F>
        Samples<T> run(F &&measure, long n_therm, long n_bins, long bin, int64_t refresh_every)
        {
            Samples<T> out;
            out.data.resize(n_chains());
            out.bin = bin;
            out.accepted.setZero(n_chains());
            out.proposed.setZero(n_chains());
            for_each_chain(
                [&](int64_t c)
                {
                    Walker<WF> &w = walkers_[c];
                    const long acc0 = w.accepted(), prop0 = w.proposed();
                    const Eigen::Index K = measure(w.wf(), w.state(), w.config()).size(); // number of observables
                    out.data[c].resize(n_bins, K);
                    w.run(n_therm, bin, refresh_every, measure, out.data[c]);
                    out.accepted(c) = w.accepted() - acc0;
                    out.proposed(c) = w.proposed() - prop0;
                });
            return out;
        }

        // Call after wf.set_params(...): every walker rebuilds its State (see Walker::reset_state);
        // a walker that must restart from a new configuration is thermalized with n_therm_new sweeps.
        void reset_state(long n_therm_new = 0)
        {
            for_each_chain([&](int64_t c) { walkers_[c].reset_state(n_therm_new); });
        }

        int64_t n_chains() const { return static_cast<int64_t>(walkers_.size()); }
        // total number of walker restarts in reset_state (should stay 0; > 0 signals psi = 0 regions)
        long n_reinit() const
        {
            long n = 0;
            for (const auto &w : walkers_)
                n += w.n_reinit();
            return n;
        }
        const Walker<WF> &walker(int64_t c) const { return walkers_[c]; }
    };

    // One-shot measurement: n_chains fresh chains (Sampler), n_therm sweeps, then n_bins bins.
    // Energy: measure = energy_observable(H) (hamiltonian.hpp).
    template <class WF, class F>
    Samples<typename WF::scalar> run_chains(const WF &wf, F &&measure, int64_t n_chains, long n_therm, long n_bins,
                                            long bin, int64_t refresh_every, uint64_t seed)
    {
        Sampler<WF> sampler(wf, n_chains, seed);
        return sampler.run(measure, n_therm, n_bins, bin, refresh_every);
    }

} // namespace vmc

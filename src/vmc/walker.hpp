///// Rafael D. Soares @ 2026
///// Markov-chain walkers and the multi-chain driver.
/////
///// A Walker is one Metropolis chain: it owns its RNG stream, configuration and WF::State,
///// and holds a const reference to the (shared, read-only) wave function. It only uses the
///// generic WF interface of vmc.hpp, so it works for any ansatz.
/////
///// run_chains() runs several independent walkers, in parallel with OpenMP when compiled
///// with -fopenmp, serially otherwise (the pragma is then ignored). Each chain returns its
///// full E_loc time series (one value per sweep) for post-processing.

#pragma once
#include <complex>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>

#include "vmc/hamiltonian.hpp"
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

    public:
        using T = typename WF::scalar;

        // Chain `stream` of `seed`: distinct streams never overlap (see random.hpp).
        // Starting config from wf.initial_config(); retried if psi(config) = 0.
        Walker(const WF &wf, uint64_t seed, uint64_t stream, int max_tries = 100) : wf_(wf), rng_(seed, stream)
        {
            for (int k = 0; k < max_tries; ++k)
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
            throw std::runtime_error("Walker: no configuration with psi != 0 after " + std::to_string(max_tries) +
                                     " tries");
        }

        // ---------------- Metropolis loop ----------------

        // One Metropolis exchange move. Proposal: (i, j) uniform over all antiparallel pairs
        // (redraw until sigma_i != sigma_j) -> symmetric, so accept with min(1, |psi'/psi|^2).
        // Uses only cfg_, never the ansatz-specific State.
        bool step()
        {
            const int N = cfg_.size();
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
            for (int k = 0; k < cfg_.size(); ++k)
                step();
        }

        // n_therm sweeps without measuring, then eloc.size() sweeps with one local_energy(H, ...)
        // measurement after each, stored in eloc(t) (measured whether or not moves were accepted).
        // eloc is preallocated by the caller (e.g. one column of a matrix).
        // refresh() every refresh_every measured sweeps (<= 0: never).
        void run(const Heisenberg &H, long n_therm, Eigen::Ref<Vec<T>> eloc, int refresh_every)
        {
            for (long t = 0; t < n_therm; ++t)
                sweep();

            refresh();
            for (Eigen::Index t = 0; t < eloc.size(); ++t)
            {
                sweep();
                if (refresh_every > 0 && (t + 1) % refresh_every == 0)
                    refresh();
                eloc(t) = local_energy(H, wf_, st_, cfg_);
            }
        }

        // ---------------------------------------------------------------

        // Rebuild the State from scratch (removes Sherman-Morrison round-off drift).
        void refresh() { st_ = wf_.init_state(cfg_); }

        const Config &config() const { return cfg_; }
        const typename WF::State &state() const { return st_; }
        long accepted() const { return accepted_; }
        long proposed() const { return proposed_; }
        double acceptance() const { return proposed_ > 0 ? double(accepted_) / proposed_ : 0.0; }
    };

    // Time series of all chains, allocated once (sizes known in advance).
    // Column c = chain c; Eigen is column-major, so each chain's series is contiguous and
    // every thread writes only its own column.
    template <class WF>
    struct Chains
    {
        Mat<typename WF::scalar> eloc;       // n_sweeps x n_chains
        Eigen::Matrix<long, -1, 1> accepted; // n_chains
        Eigen::Matrix<long, -1, 1> proposed; // n_chains
    };

    // n_chains independent chains: chain c uses Random(seed, c) and its own initial_config.
    // Parallel over chains with OpenMP; serial without it. Column c always holds chain c,
    // so the output does not depend on the number of threads.
    template <class WF>
    Chains<WF> run_chains(const WF &wf, const Heisenberg &H, int n_chains, long n_therm, long n_sweeps,
                          int refresh_every, uint64_t seed)
    {
        Chains<WF> out;
        out.eloc.resize(n_sweeps, n_chains);
        out.accepted.setZero(n_chains);
        out.proposed.setZero(n_chains);
        std::exception_ptr error = nullptr; // exceptions must not leave an OpenMP region

#pragma omp parallel for schedule(dynamic)
        for (int c = 0; c < n_chains; ++c)
        {
            try
            {
                Walker<WF> w(wf, seed, static_cast<uint64_t>(c));
                w.run(H, n_therm, out.eloc.col(c), refresh_every);
                out.accepted(c) = w.accepted();
                out.proposed(c) = w.proposed();
            }
            catch (...)
            {
#pragma omp critical(vmc_run_chains_error)
                if (!error)
                    error = std::current_exception();
            }
        }

        if (error)
            std::rethrow_exception(error);
        return out;
    }

} // namespace vmc

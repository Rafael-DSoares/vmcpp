///// Rafael D. Soares @ 2026
///// Stochastic reconfiguration (SR) optimization of the variational parameters.
/////
/////   O_k(x) = d ln psi(x) / d alpha_k                 (wf.log_derivs, hard-coded by each ansatz)
/////   S_kl   = Re[ <O_k^* O_l> - <O_k>^* <O_l> ]
/////   f_k    = -Re[ <O_k^* E_loc> - <O_k>^* <E_loc> ]  (= -1/2 dE/d alpha_k)
/////   alpha <- alpha + eta (S + shift)^{-1} f
/////
///// Parameters are real. Statistics are accumulated while sampling: after every sweep the walker
///// measures one vector [E, |E|^2, O, O^* E, vec(O^* O^T)] and averages it over bins of `bin` sweeps
///// (Walker::run), so only n_bins x K numbers per chain are stored, never a time series.
///// The walkers persist between iterations (Sampler): after the first iteration only n_therm_iter
///// sweeps are spent re-thermalizing with the new parameters.
/////
///// Generic: only the WF interface of vmc.hpp is used.

#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "vmc/hamiltonian.hpp"
#include "vmc/types.hpp"
#include "vmc/walker.hpp"

namespace vmc
{
    struct SROptions
    {
        double eta = 0.05;     // step size
        double eps_rel = 1e-3; // diagonal shift: S_kk -> S_kk (1 + eps_rel) + eps_abs
        double eps_abs = 1e-6;
        long n_therm_first = 1000; // thermalization sweeps before the first iteration
        long n_therm_iter = 5;     // re-thermalization sweeps after each parameter change
        long n_bins = 10;          // bins per chain and iteration (error bar of E)
        long bin = 20;             // sweeps per bin -> n_bins * bin measured sweeps per chain
        int64_t refresh_every = 100; // rebuild each walker's State every this many sweeps
        int64_t max_tries = 100;     // attempts to find a starting configuration with psi != 0
    };

    template <class WF>
    class SR
    {
    public:
        using T = typename WF::scalar;

        // wf is optimized in place: it must outlive this object, and must not be used for sampling
        // elsewhere while step()/run() executes. H is copied.
        SR(WF &wf, const Heisenberg &H, int64_t n_chains, uint64_t seed, const SROptions &opt = {})
            : wf_(wf), H_(H), opt_(opt), sampler_(wf, n_chains, opt.refresh_every, opt.max_tries, seed), P_(wf.num_params())
        {
            if (opt_.n_bins < 1 || opt_.bin < 1)
                throw std::invalid_argument("SR: n_bins and bin must be >= 1");
            history_.resize(0, 4 + P_);
        }

        // One SR iteration: sample at the current parameters, then move them.
        void step()
        {
            sample();
            build();
            solve();
            update();
        }

        void run(long n_iter)
        {
            for (long k = 0; k < n_iter; ++k)
                step();
        }

        // Set the parameters to the mean alpha of the last n_last iterations (noise reduction).
        void set_average(long n_last)
        {
            if (n_last < 1 || n_last > history_.rows())
                throw std::invalid_argument("SR::set_average: need 1 <= n_last <= number of iterations");
            const Vec<double> a = history_.bottomRightCorner(n_last, P_).colwise().mean().transpose();
            wf_.set_params(a);
            sampler_.reset_state(opt_.n_therm_first);
        }

        // ---- results of the last iteration (estimates at the parameters BEFORE its update) ----
        T E() const { return E_; }              // <E_loc> (total, not per site)
        double E_err() const { return E_err_; } // standard error from the bin means
        double E_var() const { return E_var_; } // <|E_loc|^2> - |<E_loc>|^2
        const Vec<T> &O() const { return O_; }
        const Mat<double> &S() const { return S_; } // without the diagonal shift
        const Vec<double> &f() const { return f_; }
        const Vec<double> &dalpha() const { return dalpha_; }
        double acceptance() const { return acceptance_; }
        // walkers restarted because psi(config) = 0 after a parameter change (should stay 0)
        long n_reinit() const { return sampler_.n_reinit(); }

        // One row per iteration: [Re E, E_err, |dalpha|, acceptance, alpha_1 .. alpha_P], where alpha
        // is the value AFTER the update (E was measured at the previous row's alpha).
        const Mat<double> &history() const { return history_; }
        const SROptions &options() const { return opt_; }
        int64_t num_params() const { return P_; }

    private:
        WF &wf_;
        const Heisenberg H_; // own copy: SR(wf, j1j2j3(...), ...) must not dangle
        SROptions opt_;
        Sampler<WF> sampler_;
        int64_t P_;
        bool thermalized_ = false;

        // estimates of the last iteration
        T E_ = T(0);
        double E_err_ = 0, E_var_ = 0, acceptance_ = 0;
        Vec<T> O_;         // <O_k>            (P)
        Vec<T> OE_;        // <O_k^* E>        (P)
        Mat<T> OO_;        // <O_k^* O_l>      (P x P)
        Mat<double> S_;    // Re(OO - O^* O^T) (P x P)
        Vec<double> f_;    // -Re(OE - O^* E)  (P)
        Mat<double> S_reg_;               // S_ with the diagonal shift (what is factorized)
        Eigen::LDLT<Mat<double>> solver_; // factorization of S_reg_
        Vec<double> dalpha_;
        Mat<double> history_;

        // Layout of the measured vector: [E, |E|^2, O (P), O^* E (P), vec(O^* O^T) (P*P, col-major)]
        Eigen::Index n_obs() const { return 2 + 2 * P_ + P_ * P_; }

        // steps 1-2: sample with the current parameters and average over all bins of all chains
        void sample()
        {
            const Eigen::Index P = P_, K = n_obs();
            const Heisenberg &H = H_;
            auto measure = [&H, P, K](const WF &wf, const typename WF::State &st, const Config &cfg)
            {
                const T e = heisenberg_local_energy(H, wf, st, cfg);
                const Vec<T> O = wf.log_derivs(st, cfg);
                if (O.size() != P)
                    throw std::runtime_error("SR: log_derivs returned " + std::to_string(O.size()) +
                                             " values, num_params() = " + std::to_string(P));
                Vec<T> v(K);
                v(0) = e;
                v(1) = T(std::norm(e));
                v.segment(2, P) = O;
                v.segment(2 + P, P) = O.conjugate() * e;
                Eigen::Map<Mat<T>>(v.data() + 2 + 2 * P, P, P).noalias() = O.conjugate() * O.transpose();
                return v;
            };

            const long n_therm = thermalized_ ? opt_.n_therm_iter : opt_.n_therm_first;
            const Samples<T> res = sampler_.run(measure, n_therm, opt_.n_bins, opt_.bin);
            thermalized_ = true;

            // every chain has the same number of bins, each of the same length: plain mean of all rows
            const Eigen::Index n_rows = res.n_chains() * res.n_bins();
            Vec<T> m = Vec<T>::Zero(K);
            Vec<double> e_bins(n_rows); // bin means of Re E_loc, for the error bar
            for (int64_t c = 0; c < res.n_chains(); ++c)
            {
                m += res.data[c].colwise().sum().transpose();
                e_bins.segment(c * res.n_bins(), res.n_bins()) = res.data[c].col(0).real();
            }
            m /= T(double(n_rows));

            E_ = m(0);
            E_var_ = std::real(m(1)) - std::norm(E_);
            O_ = m.segment(2, P);
            OE_ = m.segment(2 + P, P);
            OO_ = Eigen::Map<const Mat<T>>(m.data() + 2 + 2 * P, P, P);
            E_err_ = n_rows > 1 ? std::sqrt((e_bins.array() - e_bins.mean()).square().sum() /
                                            (double(n_rows) * (n_rows - 1.0)))
                                : std::numeric_limits<double>::quiet_NaN();
            acceptance_ = double(res.accepted.sum()) / double(res.proposed.sum());
        }

        // step 3: SR matrix and forces
        void build()
        {
            S_ = (OO_ - O_.conjugate() * O_.transpose()).real();
            f_ = -(OE_ - O_.conjugate() * E_).real();
        }

        // step 4: dalpha = eta (S + shift)^{-1} f
        void solve()
        {
            if (P_ == 0)
            {
                dalpha_.resize(0);
                return;
            }
            S_reg_ = S_;
            S_reg_.diagonal() = S_.diagonal() * (1.0 + opt_.eps_rel) + Vec<double>::Constant(P_, opt_.eps_abs);
            solver_.compute(S_reg_);
            if (solver_.info() != Eigen::Success)
                throw std::runtime_error("SR: LDLT factorization of S failed");
            dalpha_ = opt_.eta * solver_.solve(f_);
        }

        // step 5: move the parameters, rebuild the walkers' States, record the iteration
        void update()
        {
            const Vec<double> alpha = wf_.params() + dalpha_;
            if (P_ > 0)
            {
                wf_.set_params(alpha);
                sampler_.reset_state(opt_.n_therm_first);
            }
            const Eigen::Index r = history_.rows();
            history_.conservativeResize(r + 1, Eigen::NoChange);
            history_(r, 0) = std::real(E_);
            history_(r, 1) = E_err_;
            history_(r, 2) = dalpha_.norm();
            history_(r, 3) = acceptance_;
            history_.row(r).tail(P_) = alpha.transpose();
        }
    };

} // namespace vmc

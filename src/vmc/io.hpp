///// Rafael D. Soares @ 2026
///// Saving Markov-chain measurements (plain text, self-describing).
/////
///// File name:  <dir>/<name>_<wf.tag()>_L<L1>x<L2>_J1-<J1>_J2-<J2>_J3-<J3>_<fixed|sr>_s<seed>.dat
/////   e.g. data/energy_DSL_bcP_A_L6x6_J1-1.00000_J2-0.12500_J3-0.00000_fixed_s42.dat
/////   name: set by the user (RunInfo::name), says what was measured.
/////   Couplings always with 5 decimals (coupling_str), for consistent phase-diagram scans.
/////   The WF part is chosen by each ansatz (tag()); the rest is generic.
/////   fixed: measurement at fixed variational parameters;  sr: stochastic-reconfiguration run.
/////
///// File layout (Samples of walker.hpp, K observables per measurement):
/////   # my_vmc samples v2
/////   # <key> = <value>                 wf.meta(), run parameters, bin, n_bins, n_obs, ...
/////   # observables = <name_0> ... <name_K-1>   one name per observable k (RunInfo::observables)
/////   x(b=0, c=0, k=0) .. x(0, 0, K-1)  x(0, 1, 0) ...   one row per bin, chain-major columns:
/////   ...                               column c*K + k = chain c, observable k
/////                                     complex: Re Im pairs, i.e. 2 columns per value
///// Each value is the average over a bin of `bin` sweeps (bin = 1: full time series),
///// written with 17 significant digits. The energy observable is the TOTAL E_loc (not per site).
/////
///// Python:  x = np.loadtxt(path, ndmin=2)                          # real
/////          x = x[:, 0::2] + 1j * x[:, 1::2]                        # complex only
/////          x = x.reshape(n_bins, n_chains, n_obs)
#pragma once
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vmc/types.hpp"
#include "vmc/sr.hpp"
#include "vmc/walker.hpp"

namespace vmc
{
    // Generic (ansatz-independent) description of a run.
    struct RunInfo
    {
        int L1 = 0, L2 = 0;
        double J1 = 1.0, J2 = 0.0, J3 = 0.0;
        uint64_t seed = 0;
        int n_chains = 0;
        long n_therm = 0;
        long n_bins = 0;            // stored rows; measured sweeps = n_bins * bin
        long bin = 1;               // sweeps averaged per stored row
        int refresh_every = 0;      // rebuild each walker's State every this many sweeps (<= 0: never)
        int max_tries = 0;          // attempts to find a starting configuration with psi != 0 (>= 1)
        std::string name;                     // what was measured, first part of the file name (e.g. "energy")
        std::vector<std::string> observables; // one name per observable k = column of measure() (no spaces)
        bool sr = false;          // false: fixed parameters, true: SR optimization
        std::string dir = "data"; // output directory
    };

    // Throws unless s is non-empty and has no whitespace or '/' (file names, space-separated header).
    inline void check_label(const std::string &s, const std::string &what)
    {
        if (s.empty() || s.find_first_of(" \t\n/") != std::string::npos)
            throw std::invalid_argument(what + ": '" + s + "' must be non-empty, without spaces or '/'");
    }

    template <class WF>
    std::string run_filename(const WF &wf, const RunInfo &run)
    {
        check_label(run.name, "RunInfo::name");
        const std::string name = run.name + "_" + wf.tag() + "_L" + std::to_string(run.L1) + "x" + std::to_string(run.L2) +
                                 "_J1-" + coupling_str(run.J1) + "_J2-" + coupling_str(run.J2) + "_J3-" +
                                 coupling_str(run.J3) + (run.sr ? "_sr" : "_fixed") + "_s" + std::to_string(run.seed) +
                                 ".dat";
        return (std::filesystem::path(run.dir) / name).string();
    }

    template <class WF>
    void write_samples(const std::string &path, const WF &wf, const RunInfo &run,
                       const Samples<typename WF::scalar> &res)
    {
        using T = typename WF::scalar;
        const std::filesystem::path p(path);
        if (p.has_parent_path())
            std::filesystem::create_directories(p.parent_path());
        std::ofstream f(path);
        if (!f)
            throw std::runtime_error("write_samples: cannot open " + path);

        if (res.bin != run.bin || res.n_bins() != run.n_bins || res.n_chains() != run.n_chains)
            throw std::invalid_argument("write_samples: RunInfo (bin, n_bins, n_chains) does not match the samples");
        for (const auto &d : res.data)
            if (d.rows() != res.n_bins() || d.cols() != res.n_obs())
                throw std::invalid_argument("write_samples: chains with different shapes");
        if (static_cast<Eigen::Index>(run.observables.size()) != res.n_obs())
            throw std::invalid_argument("write_samples: RunInfo::observables has " +
                                        std::to_string(run.observables.size()) + " names, measure() returned " +
                                        std::to_string(res.n_obs()) + " values");
        std::string obs;
        for (const auto &o : run.observables)
        {
            check_label(o, "RunInfo::observables");
            obs += (obs.empty() ? "" : " ") + o;
        }

        Meta h = {{"format", "my_vmc samples v2"}};
        for (const auto &kv : wf.meta())
            h.push_back(kv);
        const Meta r = {{"mode", run.sr ? "sr" : "fixed"},
                        {"L1", std::to_string(run.L1)},
                        {"L2", std::to_string(run.L2)},
                        {"J1", to_str(run.J1)},
                        {"J2", to_str(run.J2)},
                        {"J3", to_str(run.J3)},
                        {"seed", std::to_string(run.seed)},
                        {"n_therm", std::to_string(run.n_therm)},
                        {"refresh_every", std::to_string(run.refresh_every)},
                        {"max_tries", std::to_string(run.max_tries)},
                        {"observables", obs},
                        {"layout", "one row per bin; column c*n_obs + k = chain c, observable k"},
                        {"scalar", is_complex_v<T> ? "complex" : "real"},
                        {"bin", std::to_string(res.bin)},
                        {"n_bins", std::to_string(res.n_bins())},
                        {"n_sweeps", std::to_string(res.n_bins() * res.bin)},
                        {"n_obs", std::to_string(res.n_obs())},
                        {"n_chains", std::to_string(res.n_chains())}};
        h.insert(h.end(), r.begin(), r.end());
        std::string acc, prop;
        for (Eigen::Index c = 0; c < res.accepted.size(); ++c)
        {
            acc += (c ? " " : "") + std::to_string(res.accepted(c));
            prop += (c ? " " : "") + std::to_string(res.proposed(c));
        }
        h.emplace_back("accepted", acc);
        h.emplace_back("proposed", prop);

        for (const auto &[k, v] : h)
            f << "# " << k << " = " << v << "\n";

        f << std::setprecision(17);
        for (Eigen::Index b = 0; b < res.n_bins(); ++b)
        {
            bool first = true;
            for (const auto &d : res.data)
                for (Eigen::Index k = 0; k < d.cols(); ++k)
                {
                    if (!first)
                        f << ' ';
                    first = false;
                    if constexpr (is_complex_v<T>)
                        f << d(b, k).real() << ' ' << d(b, k).imag();
                    else
                        f << d(b, k);
                }
            f << '\n';
        }
        if (!f)
            throw std::runtime_error("write_samples: write failed for " + path);
    }

    // SR trajectory (sr.hpp): file run_filename(wf, run) with run.sr = true, header with wf.meta()
    // (final parameters), run and SR options; one row per iteration:
    //   iter  E  E_err  |dalpha|  acceptance  alpha_1 .. alpha_P
    // E (total, not per site) was measured at the alpha of the PREVIOUS row (initial alpha for iter 0).
    template <class WF>
    void write_sr_log(const std::string &path, const WF &wf, const RunInfo &run, const SROptions &opt,
                      const Mat<double> &history)
    {
        if (!run.sr)
            throw std::invalid_argument("write_sr_log: RunInfo::sr must be true");
        const std::filesystem::path p(path);
        if (p.has_parent_path())
            std::filesystem::create_directories(p.parent_path());
        std::ofstream f(path);
        if (!f)
            throw std::runtime_error("write_sr_log: cannot open " + path);

        Meta h = {{"format", "my_vmc sr v1"}};
        for (const auto &kv : wf.meta())
            h.push_back(kv);
        const Meta r = {{"mode", "sr"},
                        {"L1", std::to_string(run.L1)},
                        {"L2", std::to_string(run.L2)},
                        {"J1", to_str(run.J1)},
                        {"J2", to_str(run.J2)},
                        {"J3", to_str(run.J3)},
                        {"seed", std::to_string(run.seed)},
                        {"n_chains", std::to_string(run.n_chains)},
                        {"eta", to_str(opt.eta)},
                        {"eps_rel", to_str(opt.eps_rel)},
                        {"eps_abs", to_str(opt.eps_abs)},
                        {"n_therm_first", std::to_string(opt.n_therm_first)},
                        {"n_therm_iter", std::to_string(opt.n_therm_iter)},
                        {"n_bins", std::to_string(opt.n_bins)},
                        {"bin", std::to_string(opt.bin)},
                        {"refresh_every", std::to_string(opt.refresh_every)},
                        {"max_tries", std::to_string(opt.max_tries)},
                        {"n_iter", std::to_string(history.rows())},
                        {"columns", "iter E E_err |dalpha| acceptance alpha_1..alpha_P (E total, at previous alpha)"}};
        h.insert(h.end(), r.begin(), r.end());
        for (const auto &[k, v] : h)
            f << "# " << k << " = " << v << "\n";

        f << std::setprecision(17);
        for (Eigen::Index t = 0; t < history.rows(); ++t)
        {
            f << t;
            for (Eigen::Index k = 0; k < history.cols(); ++k)
                f << ' ' << history(t, k);
            f << '\n';
        }
        if (!f)
            throw std::runtime_error("write_sr_log: write failed for " + path);
    }

    // Value of `key` in a header (throws if absent).
    inline const std::string &meta_get(const Meta &m, const std::string &key)
    {
        for (const auto &[k, v] : m)
            if (k == key)
                return v;
        throw std::runtime_error("meta_get: missing key '" + key + "'");
    }

} // namespace vmc

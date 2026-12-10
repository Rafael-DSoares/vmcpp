///// Rafael D. Soares @ 2026
///// Saving / loading Markov-chain time series (plain text, self-describing).
/////
///// File name:  <dir>/<wf.tag()>_L<L1>x<L2>_J1-<J1>_J2-<J2>_J3-<J3>_<fixed|sr>_s<seed>.dat
/////   e.g. data/DSL_bcPA_L6x6_J1-1.00000_J2-0.12500_J3-0.00000_fixed_s42.dat
/////   Couplings always with 5 decimals (coupling_str), for consistent phase-diagram scans.
/////   The WF part is chosen by each ansatz (tag()); the rest is generic.
/////   fixed: measurement at fixed variational parameters;  sr: stochastic-reconfiguration run.
/////
///// File layout:
/////   # my_vmc chains v1
/////   # <key> = <value>                 wf.meta(), run parameters, mode, counts, ...
/////   E(0, chain 0)  E(0, chain 1) ...  one row per measured sweep, one column per chain
/////   ...                               complex: Re Im pairs, i.e. 2 columns per chain
///// E_loc is the TOTAL local energy (not per site), written with 17 significant digits.
/////
///// Python:  E = np.loadtxt(path)                  # (n_sweeps, n_chains)   [real]
/////          E = E[:, 0::2] + 1j * E[:, 1::2]      #                        [complex]

#pragma once
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vmc/types.hpp"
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
        long n_therm = 0, n_sweeps = 0;
        int refresh_every = 0;
        bool sr = false;          // false: fixed parameters, true: SR optimization
        std::string dir = "data"; // output directory
    };

    template <class WF>
    std::string run_filename(const WF &wf, const RunInfo &run)
    {
        const std::string name = wf.tag() + "_L" + std::to_string(run.L1) + "x" + std::to_string(run.L2) +
                                 "_J1-" + coupling_str(run.J1) + "_J2-" + coupling_str(run.J2) + "_J3-" +
                                 coupling_str(run.J3) + (run.sr ? "_sr" : "_fixed") + "_s" + std::to_string(run.seed) +
                                 ".dat";
        return (std::filesystem::path(run.dir) / name).string();
    }

    template <class WF>
    void write_chains(const std::string &path, const WF &wf, const RunInfo &run, const Chains<WF> &res)
    {
        using T = typename WF::scalar;
        const std::filesystem::path p(path);
        if (p.has_parent_path())
            std::filesystem::create_directories(p.parent_path());
        std::ofstream f(path);
        if (!f)
            throw std::runtime_error("write_chains: cannot open " + path);

        Meta h = {{"format", "my_vmc chains v1"}};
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
                        {"observable", "E_loc total (not per site), one row per sweep, one column per chain"},
                        {"scalar", is_complex_v<T> ? "complex" : "real"},
                        {"n_sweeps", std::to_string(res.eloc.rows())},
                        {"n_chains", std::to_string(res.eloc.cols())}};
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
        for (Eigen::Index t = 0; t < res.eloc.rows(); ++t)
        {
            for (Eigen::Index c = 0; c < res.eloc.cols(); ++c)
            {
                if (c > 0)
                    f << ' ';
                if constexpr (is_complex_v<T>)
                    f << res.eloc(t, c).real() << ' ' << res.eloc(t, c).imag();
                else
                    f << res.eloc(t, c);
            }
            f << '\n';
        }
        if (!f)
            throw std::runtime_error("write_chains: write failed for " + path);
    }

    // Value of `key` in a header (throws if absent).
    inline const std::string &meta_get(const Meta &m, const std::string &key)
    {
        for (const auto &[k, v] : m)
            if (k == key)
                return v;
        throw std::runtime_error("meta_get: missing key '" + key + "'");
    }

    // Reads a file written by write_chains. The header is returned in *header if given.
    template <class WF>
    Chains<WF> read_chains(const std::string &path, Meta *header = nullptr)
    {
        using T = typename WF::scalar;
        std::ifstream f(path);
        if (!f)
            throw std::runtime_error("read_chains: cannot open " + path);

        Meta h;
        std::vector<double> vals;
        long n_rows = 0;
        for (std::string line; std::getline(f, line);)
        {
            if (line.empty())
                continue;
            if (line[0] == '#')
            {
                const auto eq = line.find(" = ");
                if (eq != std::string::npos && line.size() > 2)
                    h.emplace_back(line.substr(2, eq - 2), line.substr(eq + 3));
                continue;
            }
            std::istringstream is(line);
            for (double x; is >> x;)
                vals.push_back(x);
            ++n_rows;
        }

        if (meta_get(h, "scalar") != (is_complex_v<T> ? "complex" : "real"))
            throw std::runtime_error("read_chains: scalar type mismatch in " + path);
        const long n_sweeps = std::stol(meta_get(h, "n_sweeps"));
        const long n_chains = std::stol(meta_get(h, "n_chains"));
        const long width = is_complex_v<T> ? 2 * n_chains : n_chains;
        if (n_rows != n_sweeps || static_cast<long>(vals.size()) != n_sweeps * width)
            throw std::runtime_error("read_chains: data size does not match header in " + path);

        Chains<WF> res;
        res.eloc.resize(n_sweeps, n_chains);
        for (long t = 0; t < n_sweeps; ++t)
            for (long c = 0; c < n_chains; ++c)
            {
                if constexpr (is_complex_v<T>)
                    res.eloc(t, c) = T(vals[t * width + 2 * c], vals[t * width + 2 * c + 1]);
                else
                    res.eloc(t, c) = vals[t * width + c];
            }

        auto counts = [&](const std::string &key)
        {
            Eigen::Matrix<long, -1, 1> v(n_chains);
            std::istringstream is(meta_get(h, key));
            for (long c = 0; c < n_chains; ++c)
                if (!(is >> v(c)))
                    throw std::runtime_error("read_chains: bad '" + key + "' in " + path);
            return v;
        };
        res.accepted = counts("accepted");
        res.proposed = counts("proposed");

        if (header)
            *header = std::move(h);
        return res;
    }

} // namespace vmc

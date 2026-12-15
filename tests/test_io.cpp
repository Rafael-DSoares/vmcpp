// Round trip of the samples files (io.hpp) and the file-name convention.
//
//  1. run_filename = <dir>/<name>_<wf.tag()>_L.._J1-.._J2-.._J3-.._<fixed|sr>_s<seed>.dat
//  2. write_samples -> reading back gives bit-identical data (2 observables, bin = 3), counts
//     and header entries (real and complex wave functions).
//  3. bin averages equal the means of the unbinned series of the same chain.

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "vmc/vmc.hpp"

using namespace vmc;

static int n_fail = 0;
static void check(bool ok, const char *what, double val)
{
    std::printf("  [%s] %-55s %.3e\n", ok ? " ok " : "FAIL", what, val);
    if (!ok)
        ++n_fail;
}

// Reads a samples file back (header + data), for the round-trip check only.
template <class T>
static Samples<T> read_back(const std::string &path, Meta &h)
{
    std::ifstream f(path);
    std::vector<double> vals;
    long n_rows = 0;
    for (std::string line; std::getline(f, line);)
    {
        if (line.empty())
            continue;
        if (line[0] == '#')
        {
            const auto eq = line.find(" = ");
            if (eq != std::string::npos)
                h.emplace_back(line.substr(2, eq - 2), line.substr(eq + 3));
            continue;
        }
        std::istringstream is(line);
        for (double x; is >> x;)
            vals.push_back(x);
        ++n_rows;
    }
    const long n_bins = std::stol(meta_get(h, "n_bins")), n_chains = std::stol(meta_get(h, "n_chains")),
               K = std::stol(meta_get(h, "n_obs")), w = is_complex_v<T> ? 2 : 1;
    if (n_rows != n_bins || static_cast<long>(vals.size()) != n_bins * n_chains * K * w)
        throw std::runtime_error("read_back: data size does not match header");

    Samples<T> res;
    res.bin = std::stol(meta_get(h, "bin"));
    res.data.assign(n_chains, Mat<T>(n_bins, K));
    for (long b = 0; b < n_bins; ++b)
        for (long c = 0; c < n_chains; ++c)
            for (long k = 0; k < K; ++k)
            {
                const long i = ((b * n_chains + c) * K + k) * w;
                if constexpr (is_complex_v<T>)
                    res.data[c](b, k) = T(vals[i], vals[i + 1]);
                else
                    res.data[c](b, k) = vals[i];
            }
    auto counts = [&](const std::string &key)
    {
        Eigen::Matrix<int64_t, -1, 1> v(n_chains);
        std::istringstream is(meta_get(h, key));
        for (long c = 0; c < n_chains; ++c)
            is >> v(c);
        return v;
    };
    res.accepted = counts("accepted");
    res.proposed = counts("proposed");
    return res;
}

// Two observables per measurement: E_loc and S^z_0 S^z_1 (checks the chain-major layout).
static auto energy_and_szsz(const Heisenberg &H)
{
    return [H](const auto &wf, const auto &st, const Config &cfg)
    {
        using T = typename std::decay_t<decltype(wf)>::scalar;
        Vec<T> v(2);
        v(0) = heisenberg_local_energy(H, wf, st, cfg);
        v(1) = T(0.25 * cfg.sigma(0) * cfg.sigma(1));
        return v;
    };
}

template <class T>
static void round_trip(const char *name, const TriangularLattice &lat, const FermionBC &bc, double J2, bool sr,
                       const std::string &dir)
{
    std::printf("%s\n", name);
    const DSL<T> wf(lat, bc);
    RunInfo run;
    run.L1 = lat.L1();
    run.L2 = lat.L2();
    run.J2 = J2;
    run.seed = 3;
    run.n_chains = 3;
    run.n_therm = 10;
    run.n_bins = 50;
    run.bin = 3;
    run.refresh_every = 20;
    run.max_tries = 100;
    run.sr = sr;
    run.dir = dir;
    run.name = "energy-szsz";
    run.observables = {"E_loc", "Sz0Sz1"};

    const Heisenberg H = j1j2j3(lat, run.J1, run.J2, run.J3);
    const auto res =
        run_chains(wf, energy_and_szsz(H), run.n_chains, run.n_therm, run.n_bins, run.bin, run.refresh_every, run.max_tries, run.seed);

    const std::string path = run_filename(wf, run);
    std::printf("  %s\n", path.c_str());
    write_samples(path, wf, run, res);

    Meta h;
    const auto back = read_back<T>(path, h);
    bool same_shape = back.data.size() == res.data.size() && back.bin == res.bin;
    double diff = 0.0;
    for (size_t c = 0; same_shape && c < res.data.size(); ++c)
    {
        same_shape = back.data[c].rows() == res.data[c].rows() && back.data[c].cols() == res.data[c].cols();
        if (same_shape)
            diff = std::max(diff, (back.data[c] - res.data[c]).cwiseAbs().maxCoeff());
    }
    check(same_shape && back.n_obs() == 2, "shape preserved (n_chains, n_bins, n_obs = 2, bin)", 0.0);
    check(same_shape && diff == 0.0, "data bit-identical after round trip", diff);
    check(back.accepted == res.accepted && back.proposed == res.proposed, "accepted / proposed preserved", 0.0);
    check(meta_get(h, "wf") == "DSL" && meta_get(h, "mode") == (sr ? "sr" : "fixed") &&
              meta_get(h, "L1") == std::to_string(lat.L1()) && meta_get(h, "J2") == to_str(J2) &&
              meta_get(h, "seed") == "3" && meta_get(h, "observables") == "E_loc Sz0Sz1" &&
              meta_get(h, "n_sweeps") == "150",
          "header entries (wf, mode, L1, J2, seed, observables, n_sweeps)", 0.0);

    bool threw = false;
    try
    {
        RunInfo bad = run;
        bad.observables = {"E_loc"}; // 1 name for 2 values
        write_samples(path, wf, bad, res);
    }
    catch (const std::invalid_argument &)
    {
        threw = true;
    }
    check(threw, "observables count != n_obs rejected", 0.0);
}

// Bin averages of a run with bin = 4 equal the 4-sweep means of the same run with bin = 1.
static void bin_consistency()
{
    std::printf("Binning\n");
    const TriangularLattice lat(4, 4);
    const DSL<double> wf(lat, dsl_closed_shell_bc(lat));
    const Heisenberg H = j1j2j3(lat, 1.0, 0.0, 0.0);
    const auto full = run_chains(wf, energy_and_szsz(H), 2, 10, 40, 1, 7, 100, 5);
    const auto binned = run_chains(wf, energy_and_szsz(H), 2, 10, 10, 4, 7, 100, 5);
    double diff = 0.0;
    for (int c = 0; c < 2; ++c)
        for (int b = 0; b < 10; ++b)
            diff = std::max(diff, (binned.data[c].row(b) - full.data[c].middleRows(4 * b, 4).colwise().mean())
                                      .cwiseAbs()
                                      .maxCoeff());
    check(diff < 1e-12, "bin = 4 rows = means of 4 rows of bin = 1", diff);
    check(full.accepted == binned.accepted, "same Markov chain (accepted counts)", 0.0);
}

int main()
{
    const std::string dir = (std::filesystem::temp_directory_path() / "my_vmc_test_io").string();
    std::filesystem::remove_all(dir);

    {
        std::printf("File names\n");
        const TriangularLattice lat(4, 4);
        const DSL<double> wf(lat, FermionBC{1.0, -1.0});
        RunInfo run;
        run.L1 = 4;
        run.L2 = 4;
        run.seed = 7;
        bool threw = false;
        try
        {
            run_filename(wf, run); // name not set
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        check(threw, "empty RunInfo::name rejected", 0.0);
        run.name = "energy";
        check(run_filename(wf, run) == "data/energy_DSL_bcP_A_L4x4_J1-1.00000_J2-0.00000_J3-0.00000_fixed_s7.dat",
              "energy_DSL_bcP_A_L4x4_J1-1.00000_J2-0.00000_J3-0.00000_fixed_s7.dat", 0.0);
        run.J2 = 0.125;
        run.sr = true;
        check(run_filename(wf, run) == "data/energy_DSL_bcP_A_L4x4_J1-1.00000_J2-0.12500_J3-0.00000_sr_s7.dat",
              "energy_DSL_bcP_A_L4x4_J1-1.00000_J2-0.12500_J3-0.00000_sr_s7.dat", 0.0);
        check(coupling_str(-0.0) == "0.00000" && coupling_str(-0.3) == "-0.30000" &&
                  coupling_str(0.123456) == "0.12346",
              "coupling_str: 5 decimals, no -0.00000", 0.0);
        const DSL<cplx> wfc(TriangularLattice(4, 3), FermionBC{std::polar(1.0, 0.7), std::polar(1.0, 0.3)});
        std::printf("  twisted tag: %s\n", wfc.tag().c_str());
        check(wfc.tag() == "DSL_bcT0.2228_T0.09549", "twisted BC tag", 0.0);
        const TriangularLattice l66(6, 6);
        const DSL<cplx> wft(l66, dsl_twist_bc(l66));
        std::printf("  dsl_twist_bc tag (6x6): %s\n", wft.tag().c_str());
        check(wft.tag() == "DSL_bcpi3_-pi3", "dsl_twist_bc tag (6x6)", 0.0);
    }

    const TriangularLattice l44(4, 4), l43(4, 3);
    round_trip<double>("Round trip, real (4x4)", l44, dsl_closed_shell_bc(l44), 0.125, false, dir);
    round_trip<cplx>("Round trip, complex (4x3 twisted)", l43,
                     FermionBC{std::polar(1.0, 0.7), std::polar(1.0, 0.3)}, 0.0, true, dir);

    bin_consistency();

    std::filesystem::remove_all(dir);
    std::printf("\n%s (%d failure%s)\n", n_fail ? "FAILED" : "ALL PASSED", n_fail, n_fail == 1 ? "" : "s");
    return n_fail ? 1 : 0;
}

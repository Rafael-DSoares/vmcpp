// Round trip of the chain files (io.hpp) and the file-name convention.
//
//  1. run_filename = <dir>/<wf.tag()>_L.._J1-.._J2-.._J3-.._<fixed|sr>_s<seed>.dat
//  2. write_chains -> read_chains gives bit-identical E_loc, counts and the header entries
//     (real and complex wave functions).

#include <cstdio>
#include <filesystem>
#include <string>

#include "vmc/vmc.hpp"

using namespace vmc;

static int n_fail = 0;
static void check(bool ok, const char *what, double val)
{
    std::printf("  [%s] %-55s %.3e\n", ok ? " ok " : "FAIL", what, val);
    if (!ok)
        ++n_fail;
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
    run.n_sweeps = 50;
    run.refresh_every = 20;
    run.sr = sr;
    run.dir = dir;

    const Heisenberg H = j1j2j3_triangular(lat, run.J1, run.J2, run.J3);
    const auto res = run_chains(wf, H, run.n_chains, run.n_therm, run.n_sweeps, run.refresh_every, run.seed);

    const std::string path = run_filename(wf, run);
    std::printf("  %s\n", path.c_str());
    write_chains(path, wf, run, res);

    Meta h;
    const auto back = read_chains<DSL<T>>(path, &h);
    check(back.eloc.rows() == res.eloc.rows() && back.eloc.cols() == res.eloc.cols(), "shape preserved", 0.0);
    const double diff = (back.eloc - res.eloc).cwiseAbs().maxCoeff();
    check(diff == 0.0, "E_loc bit-identical after round trip", diff);
    check(back.accepted == res.accepted && back.proposed == res.proposed, "accepted / proposed preserved", 0.0);
    check(meta_get(h, "wf") == "DSL" && meta_get(h, "mode") == (sr ? "sr" : "fixed") &&
              meta_get(h, "L1") == std::to_string(lat.L1()) && meta_get(h, "J2") == to_str(J2) &&
              meta_get(h, "seed") == "3",
          "header entries (wf, mode, L1, J2, seed)", 0.0);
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
        check(run_filename(wf, run) == "data/DSL_bcPA_L4x4_J1-1.00000_J2-0.00000_J3-0.00000_fixed_s7.dat",
              "DSL_bcPA_L4x4_J1-1.00000_J2-0.00000_J3-0.00000_fixed_s7.dat", 0.0);
        run.J2 = 0.125;
        run.sr = true;
        check(run_filename(wf, run) == "data/DSL_bcPA_L4x4_J1-1.00000_J2-0.12500_J3-0.00000_sr_s7.dat",
              "DSL_bcPA_L4x4_J1-1.00000_J2-0.12500_J3-0.00000_sr_s7.dat", 0.0);
        check(coupling_str(-0.0) == "0.00000" && coupling_str(-0.3) == "-0.30000" &&
                  coupling_str(0.123456) == "0.12346",
              "coupling_str: 5 decimals, no -0.00000", 0.0);
        const DSL<cplx> wfc(TriangularLattice(4, 3), FermionBC{std::polar(1.0, 0.7), std::polar(1.0, 0.3)});
        std::printf("  twisted tag: %s\n", wfc.tag().c_str());
        check(wfc.tag() == "DSL_bcT0.2228T0.09549", "twisted BC tag", 0.0);
    }

    const TriangularLattice l44(4, 4), l43(4, 3);
    round_trip<double>("Round trip, real (4x4)", l44, dsl_closed_shell_bc(l44), 0.125, false, dir);
    round_trip<cplx>("Round trip, complex (4x3 twisted)", l43,
                     FermionBC{std::polar(1.0, 0.7), std::polar(1.0, 0.3)}, 0.0, true, dir);

    std::filesystem::remove_all(dir);
    std::printf("\n%s (%d failure%s)\n", n_fail ? "FAILED" : "ALL PASSED", n_fail, n_fail == 1 ? "" : "s");
    return n_fail ? 1 : 0;
}

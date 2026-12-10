// VMC energy of a projected coplanar magnetic state (DSL hopping + in-plane field h) on the
// J1-J2-J3 triangular lattice, at fixed h. Saves the E_loc time series to data/.
//
//   ./build/coplanar [L1 L2 J2 J3 h order seed n_chains n_sweeps]
//   order: 120 (q = K, needs L1, L2 multiples of 3)  |  stripe (q = M, needs L1 even)
//
// Scan h by hand (e.g. 0, 0.1, ..., 0.5) until SR is available. The stripe state of Iqbal et al.
// uses a different (Z2 nematic) hopping; with DSL hopping it is only a first approximation.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "vmc/vmc.hpp"

int main(int argc, char **argv)
{
    vmc::RunInfo run;
    run.L1 = argc > 1 ? std::atoi(argv[1]) : 6;
    run.L2 = argc > 2 ? std::atoi(argv[2]) : 6;
    run.J1 = 1.0;
    run.J2 = argc > 3 ? std::atof(argv[3]) : 0.0;
    run.J3 = argc > 4 ? std::atof(argv[4]) : 0.0;
    const double h = argc > 5 ? std::atof(argv[5]) : 0.3;
    const std::string order = argc > 6 ? argv[6] : "120";
    run.seed = argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 42;
    run.n_chains = argc > 8 ? std::atoi(argv[8]) : 16;
    run.n_sweeps = argc > 9 ? std::atol(argv[9]) : 10000;
    run.n_therm = 2000; // random start (no DPP for spinor orbitals): thermalize longer
    run.refresh_every = 1000;
    run.sr = false;

    const vmc::TriangularLattice lat(run.L1, run.L2);
    const vmc::Heisenberg H = vmc::j1j2j3_triangular(lat, run.J1, run.J2, run.J3);
    const int N = lat.num_sites();

    const vmc::SpiralQ q = order == "stripe" ? vmc::q_stripe(lat) : vmc::q_120(lat);
    const vmc::FermionBC bc = vmc::dsl_closed_shell_bc(lat);
    const vmc::Coplanar<vmc::cplx> wf(lat, vmc::dsl_hopping(lat, bc), "DSL", bc, h, q);

    std::printf("L = %d x %d, J2 = %g, J3 = %g, %zu bonds\n", run.L1, run.L2, run.J2, run.J3, H.terms.size());
    std::printf("Coplanar %s: q = (%d, %d), h = %g, fermion BC %s, mean-field gap %.4e\n", order.c_str(), wf.q().n1,
                wf.q().n2, h, vmc::bc_tag(bc).c_str(), wf.gap());

    const auto res = vmc::run_chains(wf, H, run.n_chains, run.n_therm, run.n_sweeps, run.refresh_every, run.seed);

    const vmc::Vec<double> cm = res.eloc.real().colwise().mean().transpose() / N;
    const double mean = cm.mean();
    const double err = run.n_chains > 1
                           ? std::sqrt((cm.array() - mean).square().sum() / (run.n_chains * (run.n_chains - 1.0)))
                           : NAN;
    std::printf("%d chains x %ld sweeps, acceptance %.3f\n", run.n_chains, run.n_sweeps,
                double(res.accepted.sum()) / res.proposed.sum());
    std::printf("E/N = %.6f +- %.6f\n", mean, err);

    const std::string path = vmc::run_filename(wf, run);
    vmc::write_chains(path, wf, run, res);
    std::printf("saved %s\n", path.c_str());
}

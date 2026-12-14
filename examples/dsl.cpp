// VMC energy of the projected DSL on the J1-J2-J3 triangular lattice (fixed parameters).
// Runs n_chains independent Markov chains (OpenMP) and saves the E_loc series
// (averaged over bins of `bin` sweeps) to data/.
//
//   ./build/dsl [L1 L2 J2 J3 seed n_chains n_bins bin]

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "vmc/vmc.hpp"

int main(int argc, char **argv)
{
    vmc::RunInfo run;
    run.L1 = argc > 1 ? std::atoi(argv[1]) : 6;
    run.L2 = argc > 2 ? std::atoi(argv[2]) : 6;
    run.J1 = 1.0;
    run.J2 = argc > 3 ? std::atof(argv[3]) : 0.4;
    run.J3 = argc > 4 ? std::atof(argv[4]) : 0.5;
    run.seed = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 42;
    run.n_chains = argc > 6 ? std::atoi(argv[6]) : 64;
    run.n_bins = argc > 7 ? std::atol(argv[7]) : 100000;
    run.bin = argc > 8 ? std::atol(argv[8]) : 1;
    run.n_therm = 10000;
    run.refresh_every = 1000;
    run.sr = false;

    const vmc::TriangularLattice lat(run.L1, run.L2);
    const vmc::Heisenberg H = vmc::j1j2j3_triangular(lat, run.J1, run.J2, run.J3);
    const int N = lat.num_sites();

//    const vmc::FermionBC bc = vmc::dsl_closed_shell_bc(lat);

    const vmc::FermionBC bc{1.0, 1.0}; // PP (periodic in both directions)

    const vmc::DSL<double> wf(lat, bc);

    std::printf("L = %d x %d, J2 = %g, J3 = %g, %zu bonds\n", run.L1, run.L2, run.J2, run.J3, H.terms.size());

    std::printf("fermion BC (%+g, %+g), mean-field gap %.4e, %lld variational parameters\n", bc.b1.real(),
                bc.b2.real(), wf.gap(), static_cast<long long>(wf.num_params()));

    const auto res = vmc::run_chains(wf, vmc::energy_observable(H), run.n_chains, run.n_therm, run.n_bins, run.bin,
                                     run.refresh_every, run.seed);

    // E/N from independent chain means (observable 0 = E_loc)
    vmc::Vec<double> cm(run.n_chains);
    for (int c = 0; c < run.n_chains; ++c)
        cm(c) = res.data[c].col(0).mean() / N;

    const double mean = cm.mean();

    const double err = run.n_chains > 1
                           ? std::sqrt((cm.array() - mean).square().sum() / (run.n_chains * (run.n_chains - 1.0)))
                           : NAN;


    std::printf("%d chains x %ld sweeps, acceptance %.3f\n", run.n_chains, run.n_bins * run.bin,
                double(res.accepted.sum()) / res.proposed.sum());
    std::printf("E/N = %.6f +- %.6f\n", mean, err);

    const std::string path = vmc::run_filename(wf, run);
    vmc::write_samples(path, wf, run, res);
    std::printf("saved %s\n", path.c_str());
}
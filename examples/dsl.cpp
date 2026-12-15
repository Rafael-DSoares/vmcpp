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
    run.max_tries = 100;
    run.sr = false;
    run.name = "energy";          // first part of the file name
    run.observables = {"E_loc"};  // one name per value returned by the measure function

    const vmc::TriangularLattice lat(run.L1, run.L2);

    const vmc::Heisenberg H = vmc::j1j2j3(lat, run.J1, run.J2, run.J3);
    const int N = lat.num_sites();

    // Twisted spinon BC: avoids the Dirac nodes and keeps C3 (see dsl_twist_bc).
    const vmc::FermionBC bc = vmc::dsl_twist_bc(lat);
    const vmc::DSL<vmc::cplx> wf(lat, bc);

    std::printf("L = %d x %d, J2 = %g, J3 = %g, %zu bonds\n", run.L1, run.L2, run.J2, run.J3, H.terms.size());
    std::printf("fermion BC (%s), mean-field gap %.4e, %lld variational parameters\n", vmc::bc_tag(bc).c_str(),
                wf.gap(), static_cast<int64_t>(wf.num_params()));

    // lets get walker working and pass wf:
    const auto res = vmc::run_chains(wf, vmc::energy_observable(H), run.n_chains, run.n_therm, run.n_bins, run.bin, run.refresh_every, run.max_tries, run.seed);

    // E/N from independent chain means (observable 0 = E_loc). E_loc is complex per sample for a
    // complex psi; only its average is real, so take the real part of each chain mean.
    vmc::Vec<double> cm(run.n_chains);
    double max_imag = 0;
    for (int64_t c = 0; c < run.n_chains; ++c)
    {
        const vmc::cplx m = res.data[c].col(0).mean() / double(N);
        cm(c) = m.real();
        max_imag = std::max(max_imag, std::abs(m.imag()));
    }

    const double mean = cm.mean();
    const double err = run.n_chains > 1
                           ? std::sqrt((cm.array() - mean).square().sum() / (run.n_chains * (run.n_chains - 1.0)))
                           : NAN;

    std::printf("%d chains x %ld sweeps, acceptance %.3f\n", run.n_chains, run.n_bins * run.bin,
                double(res.accepted.sum()) / res.proposed.sum());
    std::printf("E/N = %.6f +- %.6f   (max |Im| of chain means %.1e)\n", mean, err, max_imag);

    const std::string path = vmc::run_filename(wf, run);
    vmc::write_samples(path, wf, run, res);
    std::printf("saved %s\n", path.c_str());
}
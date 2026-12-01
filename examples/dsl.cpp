// Smoke test of the projected DSL on the J1-J2-J3 triangular lattice.
// Will become the full VMC run once the sampler is in place.
//
//   ./build/dsl [L1 L2 J2 J3 seed]

#include <cstdio>
#include <cstdlib>
#include <utility>

#include "vmc/vmc.hpp"

// Random S^z_tot = 0 configuration (Fisher-Yates shuffle).
vmc::Config random_config(int N, vmc::Random &rng)
{
    vmc::Config cfg;
    cfg.sigma = vmc::SpinVec::Constant(N, -1);
    cfg.sigma.head(N / 2).setConstant(1);
    for (int i = N - 1; i > 0; --i)
        std::swap(cfg.sigma(i), cfg.sigma(rng.uniform_int(i + 1)));
    return cfg;
}

int main(int argc, char **argv)
{
    const int L1 = argc > 1 ? std::atoi(argv[1]) : 6;
    const int L2 = argc > 2 ? std::atoi(argv[2]) : 6;
    const double J2 = argc > 3 ? std::atof(argv[3]) : 0.125;
    const double J3 = argc > 4 ? std::atof(argv[4]) : 0.0;
    const uint64_t seed = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 42;

    const vmc::TriangularLattice lat(L1, L2);
    const vmc::Heisenberg H = vmc::j1j2j3_triangular(lat, 1.0, J2, J3);
    const int N = lat.num_sites();

    const vmc::FermionBC bc = vmc::dsl_closed_shell_bc(lat);
    const vmc::DSL<double> wf(lat, bc);
    std::printf("L = %d x %d, J2 = %g, J3 = %g, %zu bonds\n", L1, L2, J2, J3, H.terms.size());
    std::printf("fermion BC (%+g, %+g), mean-field gap %.4e, %d variational parameters\n",
                bc.b1.real(), bc.b2.real(), wf.gap(), wf.num_params());

    vmc::Random rng(seed);
    vmc::Config cfg = random_config(N, rng);
    const auto st = wf.init_state(cfg);
    std::printf("E_loc/N of a random config = %.6f\n", vmc::local_energy(H, wf, st, cfg) / N);
}

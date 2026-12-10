// End-to-end Metropolis check: VMC energies from run_chains must agree, within statistical
// error, with the exact <H> of the same wave function (exact enumeration, test_dsl_exact).
//
// Error bar: chains are independent, so sigma = std(chain means) / sqrt(n_chains). This is
// safe against autocorrelation inside each chain as long as every chain is much longer than
// tau_int. A naive binning analysis of one chain is also printed for comparison.

#include <cmath>
#include <cstdio>
#include <utility>

#include "vmc/vmc.hpp"

using namespace vmc;

static int n_fail = 0;
static void check(bool ok, const char *what, double val)
{
    std::printf("  [%s] %-55s %.3e\n", ok ? " ok " : "FAIL", what, val);
    if (!ok)
        ++n_fail;
}

// error of the mean of x from bins of size b (b = 1: naive, ignores autocorrelation)
static double binned_error(const Vec<double> &x, long b)
{
    const long nb = x.size() / b;
    Vec<double> m(nb);
    for (long k = 0; k < nb; ++k)
        m(k) = x.segment(k * b, b).mean();
    return std::sqrt((m.array() - m.mean()).square().sum() / (nb * (nb - 1.0)));
}

// Any ansatz: VMC energy of wf for H must match the exact <H>/N within 4 sigma.
template <class WF>
static void vmc_check(const char *name, const WF &wf, const Heisenberg &H, int N, double e_exact)
{
    using T = typename WF::scalar;

    const int n_chains = 32;
    const long n_therm = 500, n_sweeps = 20000;
    const auto res = run_chains(wf, H, n_chains, n_therm, n_sweeps, /*refresh_every=*/100, /*seed=*/7);

    // mean and error from independent chain means
    auto stats = [&](const Mat<double> &x)
    {
        const Vec<double> cm = x.colwise().mean().transpose();
        const double m = cm.mean();
        return std::pair{m, std::sqrt((cm.array() - m).square().sum() / (n_chains * (n_chains - 1.0)))};
    };
    const Mat<double> e = res.eloc.real() / N; // per site
    const auto [mean, err] = stats(e);
    const double acc = double(res.accepted.sum()) / res.proposed.sum();

    std::printf("%s  (%d chains x %ld sweeps, acceptance %.3f)\n", name, n_chains, n_sweeps, acc);
    std::printf("  E_VMC/N = %.6f +- %.6f   exact <H>/N = %.10f\n", mean, err, e_exact);
    std::printf("  chain 0: error naive %.2e, bins of 64 sweeps %.2e\n", binned_error(e.col(0), 1),
                binned_error(e.col(0), 64));
    check(std::abs(mean - e_exact) < 4 * err, "|E_VMC - E_exact| < 4 sigma", std::abs(mean - e_exact) / err);
    check(err < 1e-3, "statistical error < 1e-3 per site", err);
    if constexpr (is_complex_v<T>)
    {
        // single E_loc values are complex; only their average is real (H Hermitian)
        const auto [im, im_err] = stats(Mat<double>(res.eloc.imag() / N));
        check(std::abs(im) < 4 * im_err, "<Im E_loc> = 0 within 4 sigma", std::abs(im) / im_err);
    }
}

int main()
{
    // exact values from test_dsl_exact (sum_x |psi|^2 E_loc by enumeration)
    {
        const TriangularLattice lat(4, 4);
        const DSL<double> wf(lat, dsl_closed_shell_bc(lat));
        vmc_check("4x4 J1", wf, j1j2j3_triangular(lat, 1.0, 0.0, 0.0), 16, -0.5216065631);
        vmc_check("4x4 J1-J2 (J2 = 0.5)", wf, j1j2j3_triangular(lat, 1.0, 0.5, 0.0), 16, -0.4808739182);
    }
    {
        const TriangularLattice lat(4, 3);
        const DSL<cplx> wf(lat, FermionBC{std::polar(1.0, 0.7), std::polar(1.0, 0.3)});
        vmc_check("4x3 J1, twisted complex BC", wf, j1j2j3_triangular(lat, 1.0, 0.0, 0.0), 12, -0.5329790305);
    }
    // exact values from test_coplanar_exact
    {
        const TriangularLattice lat(6, 3);
        const FermionBC bc{1.0, 1.0};
        const Coplanar<cplx> wf(lat, dsl_hopping(lat, bc), "DSL", bc, 0.3, q_120(lat));
        vmc_check("6x3 J1, Coplanar 120 deg (h = 0.3)", wf, j1j2j3_triangular(lat, 1.0, 0.0, 0.0), 18,
                  -0.5421930737);
    }
    {
        const TriangularLattice lat(4, 4);
        const FermionBC bc = dsl_closed_shell_bc(lat);
        const Coplanar<double> wf(lat, dsl_hopping(lat, bc), "DSL", bc, 0.5, q_stripe(lat));
        vmc_check("4x4 J1-J2 (J2 = 0.5), Coplanar stripe (h = 0.5)", wf, j1j2j3_triangular(lat, 1.0, 0.5, 0.0), 16,
                  -0.4826731850);
    }

    std::printf("\n%s (%d failure%s)\n", n_fail ? "FAILED" : "ALL PASSED", n_fail, n_fail == 1 ? "" : "s");
    return n_fail ? 1 : 0;
}

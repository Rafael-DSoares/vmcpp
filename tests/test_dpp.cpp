// Checks of the projection-DPP initial configurations and of the Walker set-up.
//
//  1. sum_S |det U(S,:)|^2 = 1 over all up-site subsets S (Cauchy-Binet).
//  2. DPP sample frequencies match |det U(S,:)|^2 within 5 sigma for every S.
//  3. DSL::initial_config gives S^z_tot = 0; Walker construction works on many streams.

#include <cmath>
#include <cstdio>
#include <unordered_map>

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
static void dpp_checks(const TriangularLattice &lat, const FermionBC &bc, long n_samples)
{
    const DSL<T> wf(lat, bc);
    const Mat<T> &U = wf.orbitals();
    const int N = lat.num_sites(), M = wf.n_occupied();
    std::printf("DPP  %lld x %lld, %s, %ld samples\n", (long long)lat.L1(), (long long)lat.L2(), is_complex_v<T> ? "complex" : "real",
                n_samples);

    // exact P(S) for every subset with M sites (bit i set <=> site i up)
    std::unordered_map<uint32_t, double> p;
    double total = 0.0;
    for (uint32_t m = 0; m < (1u << N); ++m)
    {
        if (__builtin_popcount(m) != M)
            continue;
        IVec S(M);
        for (int i = 0, k = 0; i < N; ++i)
            if (m >> i & 1u)
                S(k++) = i;
        const double pS = std::norm(Mat<T>(U(S, Eigen::placeholders::all)).determinant());
        p[m] = pS;
        total += pS;
    }
    check(std::abs(total - 1.0) < 1e-10, "sum_S |det U(S,:)|^2 = 1", std::abs(total - 1.0));

    // sampled frequencies
    Random rng(123);
    std::unordered_map<uint32_t, long> count;
    bool sz_ok = true;
    for (long s = 0; s < n_samples; ++s)
    {
        const Config cfg = wf.initial_config(rng);
        uint32_t m = 0;
        int n_up = 0;
        for (int i = 0; i < N; ++i)
            if (cfg.sigma(i) > 0)
            {
                m |= 1u << i;
                ++n_up;
            }
        sz_ok = sz_ok && (n_up == M);
        ++count[m];
    }
    check(sz_ok, "initial_config has S^z_tot = 0", 0.0);

    double worst = 0.0; // max |f - p| / sigma
    for (const auto &[m, pS] : p)
    {
        const auto it = count.find(m);
        const double f = it == count.end() ? 0.0 : double(it->second) / n_samples;
        const double sigma = std::sqrt(pS * (1.0 - pS) / n_samples) + 1.0 / n_samples;
        worst = std::max(worst, std::abs(f - pS) / sigma);
    }
    bool support_ok = true; // never samples a subset with P(S) = 0
    for (const auto &[m, c] : count)
        support_ok = support_ok && p.count(m) && p[m] > 1e-14;
    check(worst < 5.0, "max |freq - P(S)| / sigma < 5", worst);
    check(support_ok, "only subsets with P(S) > 0 are sampled", 0.0);
}

int main()
{
    dpp_checks<double>(TriangularLattice(4, 4), dsl_closed_shell_bc(TriangularLattice(4, 4)), 400000);
    dpp_checks<cplx>(TriangularLattice(4, 3), FermionBC{std::polar(1.0, 0.7), std::polar(1.0, 0.3)}, 400000);

    {
        std::printf("Walker set-up\n");
        const TriangularLattice lat(6, 6);
        const DSL<double> wf(lat, dsl_closed_shell_bc(lat));
        bool ok = true;
        for (uint64_t c = 0; c < 16; ++c)
        {
            const Walker<DSL<double>> w(wf, /*refresh_every=*/1000, /*max_tries=*/100, 42, c);
            const Config &cfg = w.config();
            ok = ok && cfg.size() == lat.num_sites() && (cfg.sigma.array() > 0).count() == lat.num_sites() / 2;
        }
        check(ok, "16 walkers (6x6) start with psi != 0, S^z_tot = 0", 0.0);
    }

    std::printf("\n%s (%d failure%s)\n", n_fail ? "FAILED" : "ALL PASSED", n_fail, n_fail == 1 ? "" : "s");
    return n_fail ? 1 : 0;
}

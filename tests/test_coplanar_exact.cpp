// Exact-enumeration checks of the Coplanar (spinor-determinant) wave function.
//
//  psi(x) = det A(x), A(i, :) = U(row(i, sigma_i), :) built independently here (site order).
//  1. wf.ratio == psi(x')/psi(x) for every antiparallel exchange (rank-2 ratio, sign included).
//  2. <psi|H|psi>/<psi|psi> (spin-basis action of H) == sum_x |psi|^2 E_loc / sum |psi|^2.
//  3. After 1e4 rank-2 (Woodbury) updates: A Ainv = 1 and ratios agree with a fresh State.
//  4. h = 0 reproduces the DSL energy (4x4, J1: -0.5216065631, from test_dsl_exact).
//  5. Variational energy >= exact ground state (Lanczos).
// Clusters: 4x4 stripe (q = M, real) and 6x3 120-degree order (q = K, complex), S^z = 0 sector.

#include <bitset>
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

static Config config_of(uint32_t mask, int N)
{
    Config c;
    c.sigma.resize(N);
    for (int i = 0; i < N; ++i)
        c.sigma(i) = (mask >> i & 1u) ? 1 : -1;
    return c;
}

// Independent amplitude: determinant of the spinor rows in site order.
template <class T>
static T psi_exact(const Mat<T> &U, const Config &c)
{
    const int N = c.size();
    Mat<T> A(N, N);
    for (int i = 0; i < N; ++i)
        A.row(i) = U.row(c.sigma(i) > 0 ? i : N + i);
    return A.partialPivLu().determinant();
}

template <class T>
struct Basis
{
    std::vector<uint32_t> masks;
    std::unordered_map<uint32_t, int> index;
    std::vector<Config> cfgs;
    Vec<T> psi;
};

template <class T>
static Basis<T> build_basis(const Coplanar<T> &wf, int N)
{
    Basis<T> B;
    std::vector<T> psi;
    for (uint32_t m = 0; m < (1u << N); ++m)
        if (std::bitset<32>(m).count() == static_cast<size_t>(N / 2))
        {
            B.index[m] = static_cast<int>(B.masks.size());
            B.masks.push_back(m);
            B.cfgs.push_back(config_of(m, N));
            psi.push_back(psi_exact(wf.orbitals(), B.cfgs.back()));
        }
    B.psi = Eigen::Map<const Vec<T>>(psi.data(), static_cast<Eigen::Index>(psi.size()));
    return B;
}

static uint32_t swap_bits(uint32_t m, int i, int j) { return m ^ ((1u << i) | (1u << j)); }

template <class T, class BT>
static Vec<T> apply_H(const Heisenberg &H, const Basis<BT> &B, const Vec<T> &x)
{
    Vec<T> y = Vec<T>::Zero(x.size());
    for (size_t a = 0; a < B.masks.size(); ++a)
        for (const auto &t : H.terms)
        {
            const Config &c = B.cfgs[a];
            y(a) += 0.25 * t.J * c.sigma(t.i) * c.sigma(t.j) * x(a);
            if (c.sigma(t.i) != c.sigma(t.j))
                y(B.index.at(swap_bits(B.masks[a], t.i, t.j))) += 0.5 * t.J * x(a);
        }
    return y;
}

template <class BT>
static double lanczos_gs(const Heisenberg &H, const Basis<BT> &B, int n_iter = 150)
{
    const int D = static_cast<int>(B.masks.size());
    Random rng(7);
    Vec<double> v(D), v_prev = Vec<double>::Zero(D);
    for (int a = 0; a < D; ++a)
        v(a) = rng.uniform() - 0.5;
    v.normalize();
    std::vector<double> alpha, beta;
    double b = 0;
    for (int it = 0; it < n_iter; ++it)
    {
        Vec<double> w = apply_H(H, B, v) - b * v_prev;
        const double a = w.dot(v);
        w -= a * v;
        alpha.push_back(a);
        b = w.norm();
        if (b < 1e-12)
            break;
        beta.push_back(b);
        v_prev = v;
        v = w / b;
    }
    const int m = static_cast<int>(alpha.size());
    Mat<double> Tm = Mat<double>::Zero(m, m);
    for (int k = 0; k < m; ++k)
    {
        Tm(k, k) = alpha[k];
        if (k + 1 < m)
            Tm(k, k + 1) = Tm(k + 1, k) = beta[k];
    }
    return Eigen::SelfAdjointEigenSolver<Mat<double>>(Tm).eigenvalues()[0];
}

// Runs checks 1-3 (and 5 if e_gs given); returns the exact variational energy per site.
template <class T>
static double run_checks(const char *name, const TriangularLattice &lat, const Coplanar<T> &wf,
                         const Heisenberg &H, double e_gs_per_site = NAN)
{
    const int N = lat.num_sites();
    std::printf("%s  (h = %g, q = (%d, %d), gap %.3e)\n", name, wf.field(), wf.q().n1, wf.q().n2, wf.gap());
    const Basis<T> B = build_basis(wf, N);
    const double norm2 = B.psi.squaredNorm();

    // 1. ratios vs exact, all antiparallel pairs of a subset of configurations
    Random rng(11);
    double max_rel = 0.0;
    int n_tested = 0;
    for (int s = 0; s < 200; ++s)
    {
        const int a = rng.uniform_int(static_cast<int>(B.masks.size()));
        if (std::abs(B.psi(a)) < 1e-8 * std::sqrt(norm2 / B.psi.size()))
            continue;
        const Config &c = B.cfgs[a];
        const auto st = wf.init_state(c);
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j)
                if (c.sigma(i) != c.sigma(j))
                {
                    const T exact = B.psi(B.index.at(swap_bits(B.masks[a], i, j))) / B.psi(a);
                    const T r = wf.ratio(st, c, Move{i, j});
                    max_rel = std::max(max_rel, std::abs(r - exact) / std::max(1.0, std::abs(exact)));
                    ++n_tested;
                }
    }
    std::printf("  %d exchange ratios tested\n", n_tested);
    check(max_rel < 1e-9, "ratio vs exact determinant ratio", max_rel);

    // 2. exact <H> two ways
    const T eH = B.psi.dot(apply_H(H, B, B.psi)) / norm2; // dot conjugates the first argument
    T eloc_avg(0);
    for (size_t a = 0; a < B.masks.size(); ++a)
    {
        const double w = std::norm(B.psi(a));
        if (w < 1e-30 * norm2)
            continue;
        eloc_avg += w * local_energy(H, wf, wf.init_state(B.cfgs[a]), B.cfgs[a]);
    }
    eloc_avg /= norm2;
    check(std::abs(eH - eloc_avg) < 1e-9 * N, "<H> exact vs sum |psi|^2 E_loc", std::abs(eH - eloc_avg));
    check(std::abs(std::imag(eH)) < 1e-10 * N, "<H> real", std::abs(std::imag(eH)));
    const double e = std::real(eH) / N;
    std::printf("  E_var/N = %.10f\n", e);

    // 3. Woodbury drift: 1e4 accepted random exchanges
    {
        Config c = B.cfgs[0];
        int a0 = 0;
        while (std::abs(B.psi(a0)) < 1e-6 * std::sqrt(norm2 / B.psi.size()))
            c = B.cfgs[++a0];
        auto st = wf.init_state(c);
        int done = 0;
        while (done < 10000)
        {
            const Move m{rng.uniform_int(N), rng.uniform_int(N)};
            if (c.sigma(m.i) == c.sigma(m.j))
                continue;
            if (std::abs(wf.ratio(st, c, m)) < 1e-3) // keep away from nodes (as Metropolis does)
                continue;
            wf.update(st, c, m);
            apply_move(c, m);
            ++done;
        }
        Mat<T> A(N, N);
        for (int i = 0; i < N; ++i)
            A.row(i) = wf.orbitals().row(c.sigma(i) > 0 ? i : N + i);
        const double drift = (A * st.Ainv - Mat<T>::Identity(N, N)).cwiseAbs().maxCoeff();
        const auto fresh = wf.init_state(c);
        double dr = 0.0;
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j)
                if (c.sigma(i) != c.sigma(j))
                    dr = std::max(dr, std::abs(wf.ratio(st, c, Move{i, j}) - wf.ratio(fresh, c, Move{i, j})));
        check(drift < 1e-8 && dr < 1e-8, "drift after 1e4 Woodbury updates (|A Ainv - 1|, ratios)",
              std::max(drift, dr));
    }

    // 5. variational principle
    if (!std::isnan(e_gs_per_site))
        check(e > e_gs_per_site - 1e-10, "E_var >= E_GS (variational principle)", e - e_gs_per_site);
    return e;
}

int main()
{
    { // 4x4, stripe (q = M), real orbitals
        const TriangularLattice lat(4, 4);
        const FermionBC bc = dsl_closed_shell_bc(lat);
        const Heisenberg H = j1j2j3_triangular(lat, 1.0, 0.0, 0.0);
        const Mat<cplx> t = dsl_hopping(lat, bc);

        const Coplanar<double> wf0(lat, t, "DSL", bc, 0.0, q_stripe(lat));
        const double e0 = run_checks("4x4 J1, stripe, h = 0", lat, wf0, H);
        check(std::abs(e0 - (-0.5216065631)) < 1e-9, "h = 0 reproduces the DSL energy", std::abs(e0 + 0.5216065631));

        const Basis<double> B = build_basis(wf0, lat.num_sites());
        const double e_gs = lanczos_gs(H, B) / lat.num_sites();
        std::printf("  E_GS/N  = %.10f (Lanczos)\n", e_gs);
        run_checks("4x4 J1, stripe, h = 0.3", lat, Coplanar<double>(lat, t, "DSL", bc, 0.3, q_stripe(lat)), H, e_gs);

        const Heisenberg H2 = j1j2j3_triangular(lat, 1.0, 0.5, 0.0);
        run_checks("4x4 J1-J2 (J2 = 0.5), stripe, h = 0.5", lat,
                   Coplanar<double>(lat, t, "DSL", bc, 0.5, q_stripe(lat)), H2);
    }
    { // 6x3, 120 degrees (q = K), complex orbitals
        const TriangularLattice lat(6, 3);
        const Heisenberg H = j1j2j3_triangular(lat, 1.0, 0.0, 0.0);
        FermionBC bc{1.0, 1.0};
        double e_gs = NAN;
        bool first = true;
        for (double h : {0.1, 0.3, 0.6})
        {
            // first closed-shell BC for this h
            bool built = false;
            for (double b1 : {1.0, -1.0})
                for (double b2 : {1.0, -1.0})
                    if (!built)
                        try
                        {
                            bc = FermionBC{b1, b2};
                            const Coplanar<cplx> wf(lat, dsl_hopping(lat, bc), "DSL", bc, h, q_120(lat));
                            if (first)
                            {
                                e_gs = lanczos_gs(H, build_basis(wf, lat.num_sites())) / lat.num_sites();
                                std::printf("6x3 J1: E_GS/N = %.10f (Lanczos)\n", e_gs);
                                first = false;
                            }
                            char name[64];
                            std::snprintf(name, sizeof name, "6x3 J1, 120 deg, bc %s", bc_tag(bc).c_str());
                            run_checks(name, lat, wf, H, e_gs);
                            built = true;
                        }
                        catch (const std::runtime_error &)
                        {
                        }
            check(built, "6x3: some BC gives a closed shell", h);
        }
    }

    std::printf("\n%s (%d failure%s)\n", n_fail ? "FAILED" : "ALL CHECKS PASSED", n_fail, n_fail == 1 ? "" : "s");
    return n_fail ? 1 : 0;
}

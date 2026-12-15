// Exact-enumeration checks of the DSL wave function on small clusters.
//
//  1. wf.ratio == psi(x')/psi(x), with psi(x) = <x|MF> built independently as an N x N determinant
//     in the site-ordered basis (this fixes the fermionic sign convention).
//  2. <psi|H|psi>/<psi|psi> from the spin-basis action of H == sum_x |psi|^2 E_loc / sum |psi|^2.
//  3. After many Sherman-Morrison updates, ratios agree with a freshly built State.
//  4. The variational energy lies above the exact ground state (Lanczos).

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

template <class T>
struct Basis
{
    std::vector<uint32_t> masks; // bit i set <=> spin up on site i
    std::unordered_map<uint32_t, int> index;
    std::vector<Config> cfgs;
    Vec<T> psi; // exact amplitudes
};

static Config config_of(uint32_t mask, int N)
{
    Config c;
    c.sigma.resize(N);
    for (int i = 0; i < N; ++i)
        c.sigma(i) = (mask >> i & 1u) ? 1 : -1;
    return c;
}

// psi(x) = <x|MF>, |x> = c^dag_{1 s1} ... c^dag_{N sN}|0>, |MF> = prod_k a^dag_{k up} prod_k a^dag_{k dn}|0>
// -> psi(x) = det M (up to a global constant), M(r, (k,s)) = U(r,k) delta(s, s_r).
template <class T>
static T psi_exact(const Mat<T> &U, const Config &c)
{
    const int N = c.size(), n = N / 2;
    Mat<T> M = Mat<T>::Zero(N, N);
    for (int r = 0; r < N; ++r)
        M.block(r, c.sigma(r) > 0 ? 0 : n, 1, n) = U.row(r);
    return M.partialPivLu().determinant();
}

template <class T>
static Basis<T> build_basis(const DSL<T> &wf, int N)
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

// y = H x in the S^z = 0 sector, site-ordered basis (standard spin matrix elements).
template <class T>
static Vec<T> apply_H(const Heisenberg &H, const Basis<T> &B, const Vec<T> &x)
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

// Ground-state energy by plain Lanczos (no reorthogonalization; fine for the lowest eigenvalue).
static double lanczos_gs(const Heisenberg &H, const Basis<double> &B, int n_iter = 150)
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

template <class T>
static double run_checks(const TriangularLattice &lat, const FermionBC &bc, const Heisenberg &H)
{
    const int N = lat.num_sites();
    const DSL<T> wf(lat, bc);
    std::printf("L = %lld x %lld, BC (%+.3f%+.3fi, %+.3f%+.3fi), gap %.3e\n", (long long)lat.L1(), (long long)lat.L2(), bc.b1.real(),
                bc.b1.imag(), bc.b2.real(), bc.b2.imag(), wf.gap());

    const Basis<T> B = build_basis(wf, N);
    const double psi_max = B.psi.cwiseAbs().maxCoeff();

    // 1 + 2
    double max_ratio_err = 0, norm = 0;
    T e_loc_sum(0);
    for (size_t a = 0; a < B.masks.size(); ++a)
    {
        if (std::abs(B.psi(a)) < 1e-8 * psi_max)
            continue;
        const Config &c = B.cfgs[a];
        const auto st = wf.init_state(c);
        for (const auto &t : H.terms)
            if (c.sigma(t.i) != c.sigma(t.j))
            {
                const T exact = B.psi(B.index.at(swap_bits(B.masks[a], t.i, t.j))) / B.psi(a);
                max_ratio_err = std::max(max_ratio_err, std::abs(wf.ratio(st, c, Move{t.i, t.j}) - exact) /
                                                            std::max(1.0, std::abs(exact)));
            }
        const double w = std::norm(B.psi(a));
        norm += w;
        e_loc_sum += w * heisenberg_local_energy(H, wf, st, c);
    }
    check(max_ratio_err < 1e-9, "ratio vs exact determinant ratio", max_ratio_err);

    const Vec<T> &psi = B.psi;
    const T e_exact = psi.dot(apply_H(H, B, psi)) / psi.squaredNorm(); // dot conjugates psi
    const T e_loc = e_loc_sum / norm;
    check(std::abs(e_exact - e_loc) < 1e-10 * N, "<H> exact vs sum |psi|^2 E_loc", std::abs(e_exact - e_loc));
    std::printf("  E_DSL/N = %.10f\n", std::real(e_exact) / N);

    // 3: random walk with Sherman-Morrison updates, then compare with a fresh State
    Random rng(123);
    Config c = B.cfgs[0];
    for (Eigen::Index a = 0; a < B.psi.size(); ++a)
        if (std::abs(B.psi(a)) > 0.1 * psi_max)
        {
            c = B.cfgs[a];
            break;
        }
    auto st = wf.init_state(c);
    int accepted = 0;
    for (int step = 0; accepted < 10000 && step < 1000000; ++step)
    {
        const Move m{rng.uniform_int(N), rng.uniform_int(N)};
        if (c.sigma(m.i) == c.sigma(m.j))
            continue;
        if (rng.uniform() < std::norm(wf.ratio(st, c, m))) // Metropolis
        {
            wf.update(st, c, m);
            apply_move(c, m);
            ++accepted;
        }
    }
    const auto fresh = wf.init_state(c);
    double max_drift = 0;
    for (const auto &t : H.terms)
        if (c.sigma(t.i) != c.sigma(t.j))
            max_drift = std::max(max_drift, std::abs(wf.ratio(st, c, Move{t.i, t.j}) -
                                                     wf.ratio(fresh, c, Move{t.i, t.j})));
    check(max_drift < 1e-8, "drift after 1e4 Sherman-Morrison updates", max_drift);
    return std::real(e_exact);
}

int main()
{
    {
        const TriangularLattice lat(4, 4);
        const Heisenberg H = j1j2j3(lat, 1.0, 0.0, 0.0);
        const double e_dsl = run_checks<double>(lat, dsl_closed_shell_bc(lat), H);
        Basis<double> B;
        { // GS energy needs only the basis, not psi
            const DSL<double> wf(lat, dsl_closed_shell_bc(lat));
            B = build_basis(wf, lat.num_sites());
        }
        const double e_gs = lanczos_gs(H, B);
        std::printf("  E_GS/N  = %.10f (Lanczos)\n", e_gs / lat.num_sites());
        check(e_dsl > e_gs - 1e-8, "E_DSL >= E_GS (variational principle)", e_dsl - e_gs);
    }
    {
        const TriangularLattice lat(4, 4);
        run_checks<double>(lat, dsl_closed_shell_bc(lat), j1j2j3(lat, 1.0, 0.5, 0.0));
    }
    {
        const TriangularLattice lat(4, 3);
        run_checks<double>(lat, dsl_closed_shell_bc(lat), j1j2j3(lat, 1.0, 0.0, 0.0));
    }
    { // complex orbitals: twisted fermion boundary conditions
        const TriangularLattice lat(4, 3);
        run_checks<cplx>(lat, FermionBC{std::polar(1.0, 0.7), std::polar(1.0, 0.3)},
                         j1j2j3(lat, 1.0, 0.0, 0.0));
    }
    { // dsl_twist_bc: gapped and C3-symmetric (equal mean-field bond energy along a1, a2, a2-a1)
        std::printf("dsl_twist_bc\n");
        for (int L : {4, 6, 8, 10})
        {
            const TriangularLattice lat(L, L);
            const DSL<cplx> wf(lat, dsl_twist_bc(lat));
            const Mat<cplx> U = wf.orbitals();
            const Mat<cplx> G = U.conjugate() * U.transpose(); // G(i,j) = <c^dag_i c_j>
            const Mat<cplx> Hmf = dsl_hopping(lat, dsl_twist_bc(lat));
            double e[3] = {0, 0, 0};
            for (const Bond &b : lat.nn_bonds())
                e[b.dir] += 2 * std::real(Hmf(b.i, b.j) * G(b.i, b.j));
            const double asym = std::max(std::abs(e[0] - e[1]), std::abs(e[1] - e[2]));
            check(wf.gap() > 1e-3 && asym < 1e-10, ("L = " + std::to_string(L) + ": gap > 0, C3 bond energies").c_str(), asym);
        }
        const TriangularLattice lat(4, 4);
        const double e = run_checks<cplx>(lat, dsl_twist_bc(lat), j1j2j3(lat, 1.0, 0.0, 0.0)) / lat.num_sites();
        check(std::abs(e - (-0.523832)) < 1e-6, "4x4 twisted E/N = -0.523832", std::abs(e + 0.523832));
    }
    { // J3 on L = 4 double-counts 3rd-neighbor pairs and must be rejected
        bool threw = false;
        try
        {
            j1j2j3(TriangularLattice(4, 4), 1.0, 0.0, 0.1);
        }
        catch (const std::invalid_argument &)
        {
            threw = true;
        }
        std::printf("Lattice checks\n");
        check(threw, "J3 on 4x4 rejected (repeated pairs)", 0.0);
    }

    std::printf(n_fail ? "\n%d CHECK(S) FAILED\n" : "\nALL CHECKS PASSED\n", n_fail);
    return n_fail ? 1 : 0;
}

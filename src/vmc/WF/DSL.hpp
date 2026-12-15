///// Rafael D. Soares @ 2026
///// Gutzwiller-projected Dirac spin liquid (staggered 0/pi flux) on the triangular lattice.
/////
/////   psi(x) = <x| P_G |MF>,   |MF> = prod_{k occ} a^dag_{k up} a^dag_{k dn} |0>
/////
///// In the "labelled particle" representation psi = det(A_up) det(A_dn), with
/////   A_s(k, n) = U(site of k-th particle of spin s, n),   U = N x N/2 occupied orbitals.
///// An exchange move replaces one row of A_up and one row of A_dn in place (the particle keeps
///// its label), so the ratio is O(N) and the inverse update O(N^2) (Sherman-Morrison).
///// Converting to the site-ordered S^z basis of types.hpp gives an extra factor -1 per exchange.
/////
///// Variational parameters: none (num_params() == 0).

#pragma once
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#include "vmc/WF/dpp.hpp"
#include "vmc/errors.hpp"
#include "vmc/lattice.hpp"
#include "vmc/random.hpp"
#include "vmc/types.hpp"

namespace vmc
{
    // Mean-field hopping matrix  H_MF = sum_<ij> t_ij c^dag_i c_j  of the staggered flux state:
    // 0 flux through up triangles, pi flux through down triangles. Gauge: t = +1 along a1,
    // t = p(x) along a2, t = -p(x) along a2-a1, with p(x) = (-1)^x  -> needs L1 even.
    inline Mat<cplx> dsl_hopping(const TriangularLattice &lat, const FermionBC &bc)
    {
        if (lat.L1() % 2 != 0)
            throw std::invalid_argument("dsl_hopping: the DSL gauge needs L1 even");

        const int64_t N = lat.num_sites();
        Mat<cplx> H = Mat<cplx>::Zero(N, N);
        for (const Bond &b : lat.nn_bonds())
        {
            const double px = (lat.x(b.i) % 2 == 0) ? 1.0 : -1.0; //parity factor to change the 0 or pi flux
            const double s = (b.dir == 0) ? 1.0 : (b.dir == 1 ? px : -px);
            const cplx t = s * bc.factor(b); // it affects the boudaries
            H(b.i, b.j) += t;
            H(b.j, b.i) += std::conj(t);
        }
        return H;
    }

    // Single-particle gap at half filling (N/2 fermions per spin).
    inline double half_filling_gap(const Mat<cplx> &H)
    {
        Eigen::SelfAdjointEigenSolver<Mat<cplx>> es(H, Eigen::EigenvaluesOnly);
        const int64_t n_occ = static_cast<int64_t>(H.rows()) / 2;             // we want exactly half
        return es.eigenvalues()[n_occ] - es.eigenvalues()[n_occ - 1]; // gap
    }

    // First of PP, PA, AP, AA (P = periodic, A = antiperiodic) giving a closed shell. // only use this for debugging
    inline FermionBC dsl_closed_shell_bc(const TriangularLattice &lat, double tol = 1e-8)
    {
        for (double b1 : {1.0, -1.0})
            for (double b2 : {1.0, -1.0})
            {
                const FermionBC bc{b1, b2};
                if (half_filling_gap(dsl_hopping(lat, bc)) > tol)
                    return bc;
            }
        throw std::runtime_error("dsl_closed_shell_bc: no closed-shell boundary condition on this cluster");
    }

    // Twisted spinon BC that moves the Dirac nodes off the k-grid while keeping C3 (equal bond
    // energies along a1, a2, a2-a1). On L x L these are the only gapped C3-symmetric twists:
    //   L = 4n+2: (e^{i pi/3}, e^{-i pi/3}),   L = 4n: (e^{2i pi/3}, e^{-2i pi/3}).
    // Complex: needs DSL<cplx>.
    inline FermionBC dsl_twist_bc(const TriangularLattice &lat)
    {
        if (lat.L1() != lat.L2() || lat.L1() % 2 != 0)
            throw std::invalid_argument("dsl_twist_bc: needs an L x L cluster with L even");
        const double theta = (lat.L1() % 4 == 0) ? 2.0 * M_PI / 3.0 : M_PI / 3.0;
        const cplx b = std::polar(1.0, theta);
        return FermionBC{b, std::conj(b)};
    }

    template <class T = double>
    class DSL
    {
    private:
        int64_t N_, n_occ_; /// Number of sites and number occupations
        Mat<T> U_;        // N x N/2 occupied orbitals, this is the same for different multiple walkers
        Vec<double> eps_; // mean-field spectrum
        double gap_ = 0;
        FermionBC bc_;    // spinon boundary condition (enters tag / meta)

    public:
        using scalar = T;

        // Per-walker data.
        struct State
        {
            IVec site_up, site_dn;   // site of the k-th up / down particle (size N/2)
            IVec label;              // label(i): index k of the particle on site i in its own list
            Mat<T> Ainv_up, Ainv_dn; // inverses of A_up, A_dn
            RowVec<T> w;             // Sherman-Morrison workspace (no allocation per move)
            Vec<T> c;
        };

        DSL(const TriangularLattice &lat, const FermionBC &bc)
            : N_(lat.num_sites()), n_occ_(lat.num_sites() / 2), bc_(bc)
        {
            const Mat<cplx> Hc = dsl_hopping(lat, bc);
            Mat<T> H;
            if constexpr (is_complex_v<T>)
                H = Hc;
            else
            {
                if (Hc.imag().cwiseAbs().maxCoeff() > 1e-12)
                    throw std::invalid_argument("DSL<double>: hopping matrix is complex; use DSL<cplx>");
                H = Hc.real();
            }

            Eigen::SelfAdjointEigenSolver<Mat<T>> es(H);
            if (es.info() != Eigen::Success)
                throw std::runtime_error("DSL: diagonalization failed");

            eps_ = es.eigenvalues();
            U_ = es.eigenvectors().leftCols(n_occ_);
            gap_ = eps_(n_occ_) - eps_(n_occ_ - 1);
            if (gap_ < 1e-8)
                throw std::runtime_error("DSL: open shell (gap = " + std::to_string(gap_) +
                                         "); choose another FermionBC, e.g. dsl_closed_shell_bc(lat)");
        }

        // ---- interface used by the generic code (local_energy, sampler) ----

        // Starting configuration for a Markov chain: up sites drawn exactly from |det A_up|^2
        // (projection DPP on the occupied orbitals), down spins on the remaining sites.
        Config initial_config(Random &rng) const
        {
            const IVec up = sample_projection_dpp(U_, rng);
            Config cfg;
            cfg.sigma = SpinVec::Constant(N_, -1);
            for (int64_t k = 0; k < up.size(); ++k)
            {
                cfg.sigma(up(k)) = 1;
            }
            return cfg;
        }

        State init_state(const Config &cfg) const
        {
            if (cfg.size() != N_)
                throw std::invalid_argument("DSL::init_state: wrong config size");

            const int64_t n_up = static_cast<int64_t>((cfg.sigma.array() > 0).count());
            
            if (n_up != n_occ_ || N_ - n_up != n_occ_)
                throw std::invalid_argument("DSL::init_state: config must have S^z_tot = 0");

            State st;
            st.site_up.resize(n_occ_);
            st.site_dn.resize(n_occ_);
            st.label.resize(N_);

            for (int64_t i = 0, ku = 0, kd = 0; i < N_; i++)
            {
                if (cfg.sigma(i) > 0)
                {

                    st.label(i) = ku;     // local position of site i in the matrix
                    st.site_up(ku++) = i; /// List of site up
                }
                else
                {
                    st.label(i) = kd;     // local position of site i in the matrix
                    st.site_dn(kd++) = i; /// List of site dn
                }
            }

            /// Get inverse to do Sherman-Morrison:
            st.Ainv_up = inverse_or_throw(U_(st.site_up, Eigen::placeholders::all));
            st.Ainv_dn = inverse_or_throw(U_(st.site_dn, Eigen::placeholders::all));
            st.w.resize(n_occ_); // sherman-morrison vector 1
            st.c.resize(n_occ_); // sherman-morrison vector 2
            return st;
        }

        // psi(x')/psi(x) in the site-ordered basis, x' = x with spins on m.i, m.j exchanged.
        T ratio(const State &st, const Config &cfg, const Move &m) const
        {
            const auto [a, b] = up_down(cfg, m);
            return -ratio_up(st, a, b) * ratio_dn(st, a, b);
        }

        // Update st for the move m. Call with cfg BEFORE apply_move(cfg, m).
        void update(State &st, const Config &cfg, const Move &m) const
        {
            const auto [a, b] = up_down(cfg, m);
            const int64_t ku = st.label(a), kd = st.label(b);
            const T Ru = ratio_up(st, a, b), Rd = ratio_dn(st, a, b);
            replace_row(st.Ainv_up, ku, b, Ru, st.w, st.c); // up particle ku: a -> b
            replace_row(st.Ainv_dn, kd, a, Rd, st.w, st.c); // dn particle kd: b -> a
            st.site_up(ku) = b;
            st.site_dn(kd) = a;
            st.label(b) = ku;
            st.label(a) = kd;
        }

        // ---- variational parameters (SR): none for the plain DSL ----
        int64_t num_params() const { return 0; }
        Vec<double> params() const { return Vec<double>(0); }

        void set_params(const Vec<double> &p)
        {
            if (p.size() != 0)
                throw std::invalid_argument("DSL::set_params: the DSL has no variational parameters");
        }
        // O_k(x) = d ln psi(x) / d alpha_k: empty
        Vec<T> log_derivs(const State &, const Config &) const { return Vec<T>(0); }

        // ---- output: file name part and header entries (see io.hpp) ----
        // "DSL_bc" + one letter per direction: P (+1), A (-1), T<angle/pi> (general twist).
        std::string tag() const { return "DSL_bc" + bc_tag(bc_); }
        Meta meta() const
        {
            return {{"wf", "DSL"},
                    {"bc", to_str(bc_.b1) + " " + to_str(bc_.b2)},
                    {"gap", to_str(gap_)},
                    {"num_params", "0"},
                    {"params", ""}}; // variational parameters (none for the plain DSL)
        }

        // ---- info ----
        double gap() const { return gap_; }
        int64_t n_sites() const { return N_; }
        int64_t n_occupied() const { return n_occ_; }
        const Vec<double> &energies() const { return eps_; }
        const Mat<T> &orbitals() const { return U_; }

    private:
        static Mat<T> inverse_or_throw(const Mat<T> &A)
        {
            Eigen::FullPivLU<Mat<T>> lu(A);
            lu.setThreshold(1e-12); // pivots below 1e-12 * (largest pivot) count as zero
            if (!lu.isInvertible())
                throw ZeroAmplitude("DSL::init_state: psi(config) = 0");
            return lu.inverse();
        }

        // (site holding the up spin, site holding the down spin)
        static std::pair<int64_t, int64_t> up_down(const Config &cfg, const Move &m)
        {
            if (cfg.sigma(m.i) == cfg.sigma(m.j))
                throw std::logic_error("DSL: move between parallel spins");
            return cfg.sigma(m.i) > 0 ? std::pair{m.i, m.j} : std::pair{m.j, m.i};
        }

        // det ratio for the up particle on a moving to b (row label(a) of A_up -> U(b,:))
        T ratio_up(const State &st, int64_t a, int64_t b) const { return (U_.row(b) * st.Ainv_up.col(st.label(a))).value(); }
        // det ratio for the down particle on b moving to a
        T ratio_dn(const State &st, int64_t a, int64_t b) const { return (U_.row(a) * st.Ainv_dn.col(st.label(b))).value(); }

        // Sherman-Morrison: row k of A replaced by U(site,:), R = det(A')/det(A).
        //   Ainv' = Ainv - Ainv(:,k) (U(site,:) Ainv - e_k) / R
        void replace_row(Mat<T> &Ainv, int64_t k, int64_t site, T R, RowVec<T> &w, Vec<T> &c) const
        {
            w.noalias() = U_.row(site) * Ainv;
            w(k) -= T(1);
            c = Ainv.col(k) / R;
            Ainv.noalias() -= c * w;
        }
    };

} // namespace vmc

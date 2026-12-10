///// Rafael D. Soares @ 2026
///// Gutzwiller-projected coplanar magnetic state (120 deg, stripe, spirals) on the triangular lattice.
/////
/////   psi(x) = <x| P_G |MF>,   |MF> = ground state of N fermions (half filling) of
/////   H_MF = sum_ij t_ij c^dag_{i s} c_{j s} + h sum_i M_i . S_i,   M_i = (cos th_i, sin th_i, 0)
///// [Iqbal, Hu, Thomale, Poilblanc, Becca, PRB 93, 144411 (2016), Eq. 9; Jastrow not yet included]
/////
///// Spiral angle, commensurate with the cluster by construction:
/////   th_i = 2 pi (n1 x_i / L1 + n2 y_i / L2)          (q_120(lat), q_stripe(lat) give the usual ones)
///// With M_i . S_i = 1/2 (e^{-i th} c^dag_up c_dn + h.c.) the 2N x 2N mean-field matrix is
/////   [ t                     (h/2) diag(e^{-i th}) ]     row/col (i, up) = i, (i, dn) = N + i
/////   [ (h/2) diag(e^{i th})  t                     ]
///// and U (2N x N) = its N lowest eigenvectors (spinor orbitals mixing up and down).
/////
///// No Pfaffian is needed: without pairing, the projected state is ONE N x N determinant,
/////   psi(x) = det A,   A(i, n) = U(row(i, sigma_i), n),   sites i in increasing order,
///// which is directly the amplitude in the site-ordered basis of types.hpp (no extra sign).
///// An exchange i <-> j changes rows i and j of A: rank-2 ratio O(N), Woodbury update O(N^2).
/////
///// The state is not an S^z eigenstate; exchange moves sample its S^z_tot = 0 component, which is
///// itself a valid variational state (the finite-cluster ground state is a singlet).
/////
///// Variational parameters: none yet (h fixed by the user; SR later).

#pragma once
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "vmc/lattice.hpp"
#include "vmc/random.hpp"
#include "vmc/types.hpp"

namespace vmc
{
    // Spiral wave vector in units of the cluster's reciprocal grid: th_i = 2 pi (n1 x/L1 + n2 y/L2).
    struct SpiralQ
    {
        int n1 = 0, n2 = 0;
    };

    // 120 deg order (K point): k = (1/3, -1/3) -> +-120 deg on every NN bond. Needs 3 | L1, 3 | L2.
    inline SpiralQ q_120(const TriangularLattice &lat)
    {
        if (lat.L1() % 3 != 0 || lat.L2() % 3 != 0)
            throw std::invalid_argument("q_120: 120-degree order needs L1, L2 multiples of 3");
        return {lat.L1() / 3, pmod(-lat.L2() / 3, lat.L2())};
    }

    // Stripe order (M point): k = (1/2, 0) -> spins alternate along a1. Needs L1 even.
    inline SpiralQ q_stripe(const TriangularLattice &lat)
    {
        if (lat.L1() % 2 != 0)
            throw std::invalid_argument("q_stripe: stripe order needs L1 even");
        return {lat.L1() / 2, 0};
    }

    template <class T = cplx>
    class Coplanar
    {
    private:
        int N_;
        Mat<T> U_;        // 2N x N occupied spinor orbitals, row (i, up) = i, (i, dn) = N + i
        Vec<double> eps_; // mean-field spectrum (2N levels)
        double gap_ = 0;
        double h_;
        SpiralQ q_;
        FermionBC bc_;
        std::string hop_;

    public:
        using scalar = T;

        // Per-walker data.
        struct State
        {
            Mat<T> Ainv; // inverse of A (N x N), A(i, :) = U(row(i, sigma_i), :)
            Mat<T> W;    // 2 x N workspace (rank-2 update, no allocation per move)
            Mat<T> C;    // N x 2 workspace
        };

        // hopping: N x N matrix t_ij (already including the boundary phases of bc, e.g.
        // dsl_hopping(lat, bc)); hop_name: short name for files ("DSL", ...); bc only for tag / meta.
        Coplanar(const TriangularLattice &lat, const Mat<cplx> &hopping, const std::string &hop_name,
                 const FermionBC &bc, double h, SpiralQ q)
            : N_(lat.num_sites()), h_(h), q_{pmod(q.n1, lat.L1()), pmod(q.n2, lat.L2())}, bc_(bc), hop_(hop_name)
        {
            if (hopping.rows() != N_ || hopping.cols() != N_)
                throw std::invalid_argument("Coplanar: hopping must be N x N");

            const double two_pi = 2.0 * std::acos(-1.0);
            Mat<cplx> Hc = Mat<cplx>::Zero(2 * N_, 2 * N_);
            Hc.topLeftCorner(N_, N_) = hopping;
            Hc.bottomRightCorner(N_, N_) = hopping;
            for (int i = 0; i < N_; ++i)
            {
                const double th = two_pi * (double(q_.n1) * lat.x(i) / lat.L1() + double(q_.n2) * lat.y(i) / lat.L2());
                const cplx f = 0.5 * h_ * std::polar(1.0, -th); // (h/2) e^{-i th} c^dag_{i up} c_{i dn}
                Hc(i, N_ + i) = f;
                Hc(N_ + i, i) = std::conj(f);
            }

            Mat<T> H;
            if constexpr (is_complex_v<T>)
                H = Hc;
            else
            {
                if (Hc.imag().cwiseAbs().maxCoeff() > 1e-12)
                    throw std::invalid_argument("Coplanar<double>: mean-field matrix is complex; use Coplanar<cplx>");
                H = Hc.real();
            }

            Eigen::SelfAdjointEigenSolver<Mat<T>> es(H);
            if (es.info() != Eigen::Success)
                throw std::runtime_error("Coplanar: diagonalization failed");
            eps_ = es.eigenvalues();
            U_ = es.eigenvectors().leftCols(N_);
            gap_ = eps_(N_) - eps_(N_ - 1);
            if (gap_ < 1e-8)
                throw std::runtime_error("Coplanar: open shell (gap = " + std::to_string(gap_) +
                                         "); choose another FermionBC or h");
        }

        // ---- interface used by the generic code (local_energy, sampler) ----

        // Random S^z_tot = 0 configuration (the DSL's projection DPP does not apply to spinor
        // orbitals: it would not enforce one fermion per site). The Walker retries if psi = 0.
        Config initial_config(Random &rng) const
        {
            Config cfg;
            cfg.sigma = SpinVec::Constant(N_, -1);
            cfg.sigma.head(N_ / 2).setConstant(1);
            for (int i = N_ - 1; i > 0; --i)
                std::swap(cfg.sigma(i), cfg.sigma(rng.uniform_int(i + 1)));
            return cfg;
        }

        State init_state(const Config &cfg) const
        {
            if (cfg.size() != N_)
                throw std::invalid_argument("Coplanar::init_state: wrong config size");
            Mat<T> A(N_, N_);
            for (int i = 0; i < N_; ++i)
                A.row(i) = U_.row(row(i, cfg.sigma(i)));
            Eigen::FullPivLU<Mat<T>> lu(A);
            if (!lu.isInvertible())
                throw std::runtime_error("Coplanar::init_state: psi(config) = 0");

            State st;
            st.Ainv = lu.inverse();
            st.W.resize(2, N_);
            st.C.resize(N_, 2);
            return st;
        }

        // psi(x')/psi(x) in the site-ordered basis, x' = x with spins on m.i, m.j exchanged.
        // Rows i, j of A become r'_i = U(row(i, sigma_j)), r'_j = U(row(j, sigma_i));
        //   R = det [[r'_i Ainv(:,i), r'_i Ainv(:,j)], [r'_j Ainv(:,i), r'_j Ainv(:,j)]].
        T ratio(const State &st, const Config &cfg, const Move &m) const
        {
            check_antiparallel(cfg, m);
            const auto ri = U_.row(row(m.i, cfg.sigma(m.j)));
            const auto rj = U_.row(row(m.j, cfg.sigma(m.i)));
            const T a = (ri * st.Ainv.col(m.i)).value(), b = (ri * st.Ainv.col(m.j)).value();
            const T c = (rj * st.Ainv.col(m.i)).value(), d = (rj * st.Ainv.col(m.j)).value();
            return a * d - b * c;
        }

        // Update st for the move m. Call with cfg BEFORE apply_move(cfg, m).
        // Woodbury: A' = A + E D (E = [e_i e_j], D = new rows - old rows) gives
        //   Ainv' = Ainv - Ainv(:, [i j]) G^{-1} W,   W = [r'_i; r'_j] Ainv - E^T,   G = 1 + W(:, [i j]).
        void update(State &st, const Config &cfg, const Move &m) const
        {
            check_antiparallel(cfg, m);
            st.W.row(0).noalias() = U_.row(row(m.i, cfg.sigma(m.j))) * st.Ainv;
            st.W.row(1).noalias() = U_.row(row(m.j, cfg.sigma(m.i))) * st.Ainv;
            st.W(0, m.i) -= T(1);
            st.W(1, m.j) -= T(1);

            Eigen::Matrix<T, 2, 2> G;
            G << st.W(0, m.i) + T(1), st.W(0, m.j), st.W(1, m.i), st.W(1, m.j) + T(1);
            const Eigen::Matrix<T, 2, 2> Ginv = G.inverse();

            st.C.col(0) = st.Ainv.col(m.i) * Ginv(0, 0) + st.Ainv.col(m.j) * Ginv(1, 0);
            st.C.col(1) = st.Ainv.col(m.i) * Ginv(0, 1) + st.Ainv.col(m.j) * Ginv(1, 1);
            st.Ainv.noalias() -= st.C * st.W;
        }

        int num_params() const { return 0; }

        // ---- output: file name part and header entries (see io.hpp) ----

        // e.g. "Coplanar_DSL_k2-4_h0.30000_bcPA" (k = (n1/L1, n2/L2) of the spiral).
        std::string tag() const
        {
            return "Coplanar_" + hop_ + "_k" + std::to_string(q_.n1) + "-" + std::to_string(q_.n2) + "_h" +
                   coupling_str(h_) + "_bc" + bc_tag(bc_);
        }

        Meta meta() const
        {
            return {{"wf", "Coplanar"},
                    {"hopping", hop_},
                    {"h", to_str(h_)},
                    {"q", std::to_string(q_.n1) + " " + std::to_string(q_.n2)},
                    {"bc", to_str(bc_.b1) + " " + to_str(bc_.b2)},
                    {"gap", to_str(gap_)},
                    {"num_params", "0"},
                    {"params", ""}};
        }

        // ---- info ----
        double gap() const { return gap_; }
        double field() const { return h_; }
        SpiralQ q() const { return q_; }
        int n_sites() const { return N_; }
        const Vec<double> &energies() const { return eps_; }
        const Mat<T> &orbitals() const { return U_; } // 2N x N

    private:
        int row(int i, int sigma) const { return sigma > 0 ? i : N_ + i; }

        static void check_antiparallel(const Config &cfg, const Move &m)
        {
            if (cfg.sigma(m.i) == cfg.sigma(m.j))
                throw std::logic_error("Coplanar: move between parallel spins");
        }
    };

} // namespace vmc

///// Rafael D. Soares @ 2026
///// Lattice geometry and bonds. For now only the triangular lattice.

#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vmc/types.hpp"

// Triangular lattice with periodic boundaries, L1 x L2 sites.
//   r = x a1 + y a2,  a1 = (1, 0),  a2 = (1/2, sqrt(3)/2)
//   site index i = x + L1 * y
// 1st-neighbor directions: (1,0), (0,1), (-1,1)     [a1, a2, a2-a1]
// 2nd-neighbor directions: (1,1), (-1,2), (2,-1)    [a1+a2, 2a2-a1, 2a1-a2]
// 3rd-neighbor directions: (2,0), (0,2), (-2,2)     [2a1, 2a2, 2a2-2a1]
namespace vmc
{
    struct Bond
    {
        int i, j;   // j = i + d (with wrapping)
        int dir;    // index into the direction list it came from
        int wx, wy; // times the bond crosses the x / y boundary (+1, 0, -1)
    };

    // Boundary condition seen by the fermions (spinons). A fermion hopping across the
    // boundary along a1 (a2) picks up the phase b1 (b2). +1: periodic, -1: antiperiodic.
    // The spin wave function is periodic in all cases (one fermion per site).
    // b1, b2 must be pure phases (|b| = 1).
    struct FermionBC
    {
        cplx b1 = 1.0, b2 = 1.0;

        // b1^wx * b2^wy for wx, wy in {-1, 0, +1}. Written explicitly (not std::pow, which goes
        // through exp(w log z) and gives e.g. -1 - 1.2e-16i for b = -1). b^{-1} = conj(b) as |b| = 1.
        cplx factor(const Bond &b) const { return phase(b1, b.wx) * phase(b2, b.wy); }

    private:
        static cplx phase(cplx z, int w) { return w == 0 ? cplx(1.0) : (w > 0 ? z : std::conj(z)); }
    };

    // File-name tag of a boundary condition, one letter per direction:
    // P (+1), A (-1), T<angle/pi> (general twist). E.g. "PA", "T0.2228T0.09549".
    inline std::string bc_tag(const FermionBC &bc)
    {
        auto letter = [](cplx b) -> std::string
        {
            if (std::abs(b - cplx(1.0)) < 1e-12)
                return "P";
            if (std::abs(b + cplx(1.0)) < 1e-12)
                return "A";
            char s[32];
            std::snprintf(s, sizeof s, "T%.4g", std::arg(b) / std::acos(-1.0));
            return s;
        };
        return letter(bc.b1) + letter(bc.b2);
    }

    inline int floordiv(int a, int b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }
    inline int pmod(int a, int b) { return ((a % b) + b) % b; }

    // True if some bond is a self-loop or if the same (unordered) pair appears twice.
    // Happens on clusters too small for the bond range (e.g. 3rd neighbors with L = 4).
    inline bool has_repeated_pairs(const std::vector<Bond> &bonds)
    {
        std::set<std::pair<int, int>> seen;
        for (const Bond &b : bonds)
            if (b.i == b.j || !seen.insert(std::minmax(b.i, b.j)).second)
                return true;
        return false;
    }

    class TriangularLattice
    {
    public:
        static constexpr std::array<std::array<int, 2>, 3> nn_dirs{{{1, 0}, {0, 1}, {-1, 1}}};
        static constexpr std::array<std::array<int, 2>, 3> nnn_dirs{{{1, 1}, {-1, 2}, {2, -1}}};
        static constexpr std::array<std::array<int, 2>, 3> nnnn_dirs{{{2, 0}, {0, 2}, {-2, 2}}};

        TriangularLattice(int L1, int L2) : L1_(L1), L2_(L2)
        {
            if (L1 < 3 || L2 < 3)
                throw std::invalid_argument("TriangularLattice: need L1, L2 >= 3"); //otherwise we have repeated bounds

            const int N = num_sites();
            for (int i = 0; i < N; ++i)
                for (int d = 0; d < 3; ++d)
                {
                    nn_.push_back(neighbor(i, nn_dirs[d][0], nn_dirs[d][1], d));
                    nnn_.push_back(neighbor(i, nnn_dirs[d][0], nnn_dirs[d][1], d));
                    nnnn_.push_back(neighbor(i, nnnn_dirs[d][0], nnnn_dirs[d][1], d));
                }
        }

        int L1() const { return L1_; }
        int L2() const { return L2_; }
        int num_sites() const { return L1_ * L2_; }
        int x(int i) const { return i % L1_; }
        int y(int i) const { return i / L1_; }
        int index(int x, int y) const { return pmod(x, L1_) + L1_ * pmod(y, L2_); }

        // Neighbor of site i displaced by (dx, dy); fills the wrap counts.
        Bond neighbor(int i, int dx, int dy, int dir = -1) const
        {
            const int xn = x(i) + dx, yn = y(i) + dy;
            return Bond{i, index(xn, yn), dir, floordiv(xn, L1_), floordiv(yn, L2_)};
        }

        // 3N bonds each, every bond listed once (i -> i + d).
        const std::vector<Bond> &nn_bonds() const { return nn_; }
        const std::vector<Bond> &nnn_bonds() const { return nnn_; }
        const std::vector<Bond> &nnnn_bonds() const { return nnnn_; }

    private:
        int L1_, L2_;
        std::vector<Bond> nn_, nnn_, nnnn_;
    };

} // namespace vmc

#pragma once
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "vmc/lattice.hpp"
#include "vmc/types.hpp"

namespace vmc
{
    // H = sum_terms J S_i . S_j
    struct Heisenberg
    {
        struct Term
        {
            int64_t i, j;
            double J;
        };
        std::vector<Term> terms;
        int64_t num_sites = 0;
    };

    inline Heisenberg j1j2j3_triangular(const TriangularLattice &lat, double J1, double J2, double J3)
    {
        Heisenberg H;
        H.num_sites = lat.num_sites();

        auto add_shell = [&](const std::vector<Bond> &bonds, double J, const char *name)
        {
            if (J == 0.0)
                return;
            if (has_repeated_pairs(bonds))
                throw std::invalid_argument(std::string("j1j2j3_triangular: cluster too small for ") + name +
                                            " bonds (a pair would be counted twice)");
            for (const Bond &b : bonds)
                H.terms.push_back({b.i, b.j, J});
        };
        add_shell(lat.nn_bonds(), J1, "J1");
        add_shell(lat.nnn_bonds(), J2, "J2");
        add_shell(lat.nnnn_bonds(), J3, "J3");
        return H;
    }

    // E_loc(x) = sum_x' <x|H|x'> psi(x')/psi(x)
    //          = sum_b J_b [ sigma_i sigma_j / 4 + (sigma_i != sigma_j) * 1/2 * psi(x with i<->j)/psi(x) ]
    // The 1/2 matrix element is the one of the site-ordered S^z basis (see types.hpp);
    // wf.ratio must therefore return the amplitude ratio in that basis.
    template <class WF>
    typename WF::scalar local_energy(const Heisenberg &H, const WF &wf,
                                     const typename WF::State &st, const Config &cfg)
    {
        using T = typename WF::scalar;
        T e(0);
        for (const auto &t : H.terms)
        {
            const int64_t si = cfg.sigma(t.i), sj = cfg.sigma(t.j);
            e += T(0.25 * t.J * si * sj); // diagonal part
            if (si != sj)
                e += T(0.5 * t.J) * wf.ratio(st, cfg, Move{t.i, t.j}); // spin flip i <-> j
        }
        return e;
    }

    // The energy as a measurement for Walker::run / run_chains: a single value, E_loc (total, not
    // per site). Holds a reference to H, which must outlive the returned function.
    inline auto energy_observable(const Heisenberg &H)
    {
        return [&H](const auto &wf, const auto &st, const Config &cfg)
        {
            using T = typename std::decay_t<decltype(wf)>::scalar;
            return Vec<T>::Constant(1, local_energy(H, wf, st, cfg));
        };
    }

} // namespace vmc

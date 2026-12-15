#pragma once
#include <stdexcept>
#include <string>
#include <string_view>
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

    inline void add_shell(Heisenberg &H, const std::vector<Bond> &bonds, const double J, std::string_view label)
    {
        if (J == 0.0)
            return;
        if (has_invalid_bonds(bonds))
        {
            throw std::invalid_argument(std::string(label) + ": cluster too small for these bonds (a pair would be counted twice or a site bonded to itself)");
        }

        H.terms.reserve(H.terms.size() + bonds.size());
        for (const Bond &b : bonds)
            H.terms.push_back({b.i, b.j, J});
    }

    template <class Lattice>
    inline Heisenberg j1j2j3(const Lattice &lat, const double J1, const double J2, const double J3)
    {
        Heisenberg H;
        H.num_sites = lat.num_sites();
        add_shell(H, lat.nn_bonds(), J1, "j1j2j3: J1");
        add_shell(H, lat.nnn_bonds(), J2, "j1j2j3: J2");
        add_shell(H, lat.nnnn_bonds(), J3, "j1j2j3: J3");
        return H;
    }

    // E_loc(x) = sum_x' <x|H|x'> psi(x')/psi(x)
    //          = sum_b J_b [ sigma_i sigma_j / 4 + (sigma_i != sigma_j) * 1/2 * psi(x with i<->j)/psi(x) ]
    // This assumes an Heisenberg coupling;
    // The 1/2 matrix element is the one of the site-ordered S^z basis (see types.hpp);
    // wf.ratio must therefore return the amplitude ratio in that basis.
    template <class WF>
    typename WF::scalar heisenberg_local_energy(const Heisenberg &H, const WF &wf, const typename WF::State &st, const Config &cfg)
    {
        using T = typename WF::scalar; // if Wave-function is real we avoid using complex numbers;
        T e(0);
        for (const auto &t : H.terms)
        {
            // get couplings and cast them to int64_t
            const int64_t si = cfg.sigma(t.i);
            const int64_t sj = cfg.sigma(t.j);

            e += T(0.25 * t.J * si * sj); // diagonal part
            if (si != sj)
                e += T(0.5 * t.J) * wf.ratio(st, cfg, Move{t.i, t.j}); // spin flip i <-> j
        }
        return e;
    }

    // The energy as a measurement for Walker::run / run_chains: a single value, E_loc (total, not
    // per site). The function keeps its own copy of H (a list of bonds, cheap to copy), so a
    // temporary such as energy_observable(j1j2j3(lat, ...)) is safe.
    inline auto energy_observable(const Heisenberg &H)
    {
        return [H](const auto &wf, const auto &st, const Config &cfg)
        {
            using T = typename std::decay_t<decltype(wf)>::scalar;
            return Vec<T>::Constant(1, heisenberg_local_energy(H, wf, st, cfg));
        };
    }

} // namespace vmc

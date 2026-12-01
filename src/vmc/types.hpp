#pragma once

#include <Eigen/Dense>
#include <complex>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace vmc
{
    using cplx = std::complex<double>;

    // Eigen shorthands
    template <class T>
    using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    template <class T>
    using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    template <class T>
    using RowVec = Eigen::Matrix<T, 1, Eigen::Dynamic>;
    using IVec = Eigen::VectorXi;                               // site / particle indices
    using SpinVec = Eigen::Matrix<int8_t, Eigen::Dynamic, 1>; // spin configuration (+1 / -1)

    template <class T>
    struct is_complex : std::false_type
    {
    };
    template <class T>
    struct is_complex<std::complex<T>> : std::true_type
    {
    };
    template <class T>
    inline constexpr bool is_complex_v = is_complex<T>::value;

    // Spin configuration in the S^z basis: sigma[i] = +1 (up) or -1 (down), S^z_i = sigma[i]/2.
    // Basis convention (used by every wave function and by the Hamiltonian):
    //   |sigma> = c^dag_{1,sigma_1} c^dag_{2,sigma_2} ... c^dag_{N,sigma_N} |0>   (sites in increasing order)
    // so spin operators have their usual (sign-free) matrix elements in this basis.
    struct Config
    {
        SpinVec sigma;
        int size() const { return static_cast<int>(sigma.size()); }
    };

    // Exchange of the (antiparallel) spins on sites i and j. Preserves S^z_tot.
    struct Move
    {
        int i, j;
    };

    inline void apply_move(Config &cfg, const Move &m) { std::swap(cfg.sigma(m.i), cfg.sigma(m.j)); }

} // namespace vmc

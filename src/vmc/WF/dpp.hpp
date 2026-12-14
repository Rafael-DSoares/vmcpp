///// Rafael D. Soares @ 2026
///// Exact sampling of a projection determinantal point process (DPP).
/////
///// Given U (N x M, orthonormal columns), draws M distinct sites S with probability
/////   P(S) = |det U(S,:)|^2        (sums to 1 by Cauchy-Binet).
///// For a Slater determinant this is exactly |psi|^2 of the M particles, so it gives an
///// uncorrelated, psi != 0 starting configuration (no thermalization from a bad start).
/////
///// Sequential algorithm, O(N M^2):  K = U U^dag,  d_i = K_ii - (part already explained)
/////   for t = 0..M-1:
/////     draw i with probability d_i / (M - t)
/////     q_t = residual of U(i,:) orthogonal to q_0..q_{t-1}, normalized (|residual|^2 = d_i)
/////     d_j -= |U(j,:) q_t^dag|^2
///// Uses only the orbitals: any determinant-type ansatz can call it from initial_config().

#pragma once
#include <cmath>

#include "vmc/random.hpp"
#include "vmc/types.hpp"

namespace vmc
{
    template <class T>
    IVec sample_projection_dpp(const Mat<T> &U, Random &rng)
    {
        const int64_t M = static_cast<int64_t>(U.cols());

        Vec<double> d = U.rowwise().squaredNorm(); // d_i = K_ii, sum = M
        Mat<T> Q(M, M);                             // row t = q_t, orthonormal basis of chosen rows
        IVec sites(M);

        for (int64_t t = 0; t < M; ++t)
        {
            // 1. site i with probability d_i / sum(d)   (sum(d) = M - t up to round-off)
            const int64_t i = rng.sample_discrete(d);
            sites(t) = i;

            // 2. Gram-Schmidt: residual of row i against q_0..q_{t-1}
            RowVec<T> v = U.row(i);
            if (t > 0)
            {
                const RowVec<T> coef = v * Q.topRows(t).adjoint(); // coef_s = r_i . q_s^dag
                v -= coef * Q.topRows(t);
            }
            v /= std::sqrt(v.squaredNorm()); // |residual|^2 = d(i); recomputed for stability
            Q.row(t) = v;

            // 3. remove the new direction from every site
            const Vec<T> c = U * v.adjoint(); // c_j = r_j . q_t^dag
            d -= c.cwiseAbs2();
            d = d.cwiseMax(0.0); // clamp round-off negatives
            d(i) = 0.0;          // site i is taken
        }
        return sites;
    }

} // namespace vmc

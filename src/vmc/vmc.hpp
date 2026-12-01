///// Rafael D. Soares @ 2026
///// Umbrella header.
/////
///// ---------------------------------------------------------------------------------------
///// Wave-function interface. Every ansatz in vmc/WF/ is a class providing:
/////
/////   using scalar = T;                                    // double or cplx
/////   struct State;                                        // per-walker data (inverses, fields, ...)
/////   State  init_state(const Config&) const;              // from scratch; throw if psi(cfg) = 0
/////   scalar ratio(const State&, const Config&, const Move&) const;
/////                                                        // psi(x')/psi(x) in the SITE-ORDERED S^z
/////                                                        // basis of types.hpp (sign matters!)
/////   void   update(State&, const Config&, const Move&) const;
/////                                                        // fast update; called with cfg BEFORE
/////                                                        // apply_move(cfg, move)
/////   int    num_params() const;                           // variational parameters (SR, later)
/////
///// The WF object holds orbitals/parameters and is not modified by sampling; all walker data
///// lives in State, so several Markov chains can share one WF. Generic code (local_energy,
///// the sampler) only uses this interface and never knows whether the ansatz is a
///// determinant, a Pfaffian, has a Jastrow factor, etc.
///// ---------------------------------------------------------------------------------------

#pragma once

#include "vmc/types.hpp"
#include "vmc/random.hpp"
#include "vmc/lattice.hpp"
#include "vmc/hamiltonian.hpp"

#include "vmc/WF/DSL.hpp"

///// Rafael D. Soares @ 2026
///// Umbrella header.
/////
///// ---------------------------------------------------------------------------------------
///// Wave-function interface. Every ansatz in vmc/WF/ is a class providing:
/////
/////   using scalar = T;                                    // double or cplx
/////   struct State;                                        // per-walker data (inverses, fields, ...)
/////   Config initial_config(Random&) const;                // starting config of a Markov chain
/////                                                        // (S^z_tot = 0; psi != 0 preferably)
/////   State  init_state(const Config&) const;              // from scratch; throw if psi(cfg) = 0
/////   scalar ratio(const State&, const Config&, const Move&) const;
/////                                                        // psi(x')/psi(x) in the SITE-ORDERED S^z
/////                                                        // basis of types.hpp (sign matters!)
/////   void   update(State&, const Config&, const Move&) const;
/////                                                        // fast update; called with cfg BEFORE
/////                                                        // apply_move(cfg, move)
/////   int    num_params() const;                           // variational parameters (SR, later)
/////   std::string tag() const;                             // file-name part: ansatz name + own
/////                                                        // parameters, filename-safe (io.hpp)
/////   Meta   meta() const;                                 // header (key, value) entries: its
/////                                                        // parameters, so a run can be restarted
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
#include "vmc/dpp.hpp"
#include "vmc/walker.hpp"
#include "vmc/io.hpp"

#include "vmc/WF/DSL.hpp"
#include "vmc/WF/Coplanar.hpp"

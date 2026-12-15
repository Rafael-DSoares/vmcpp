#pragma once

#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "vmc/types.hpp"
#include "vmc/random.hpp"

namespace vmc
{
    // Thrown by WF::init_state when psi(config) = 0.
    struct ZeroAmplitude : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };
}
CXX      ?= c++
PREFIX   ?= $(shell brew --prefix 2>/dev/null || echo /usr/local)
WARN     := -Wall -Wextra
# -DNDEBUG removes Eigen's range checks (eigen_assert) on every access: essential for speed.
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG $(WARN)
DBGFLAGS ?= -std=c++17 -O0 -g $(WARN)
INCLUDES := -Isrc -I$(PREFIX)/include -I$(PREFIX)/include/eigen3

# OpenMP over Markov chains (run_chains). `make OMP=0` builds serially (pragmas ignored).
# Apple clang needs libomp from brew (keg-only); GCC/Linux: OMPFLAGS=-fopenmp OMPLIBS=-fopenmp.
OMP      ?= 0
ifeq ($(OMP),1)
  ifeq ($(shell uname),Darwin)
    OMPFLAGS ?= -Xpreprocessor -fopenmp -I$(PREFIX)/opt/libomp/include
    OMPLIBS  ?= -L$(PREFIX)/opt/libomp/lib -lomp
  else
    OMPFLAGS ?= -fopenmp
    OMPLIBS  ?= -fopenmp
  endif
endif
CXXFLAGS += $(OMPFLAGS)
DBGFLAGS += $(OMPFLAGS)
LDLIBS   += $(OMPLIBS)

HEADERS  := $(shell find src -name '*.hpp')

all: example test

build/%: examples/%.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@ $(LDLIBS)

build/test_%: tests/test_%.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@ $(LDLIBS)

# Same tests with asserts (Eigen bounds checks) on and no optimization.
build/debug_test_%: tests/test_%.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(DBGFLAGS) $(INCLUDES) $< -o $@ $(LDLIBS)

example: build/dsl build/coplanar

test: build/test_dsl_exact build/test_coplanar_exact build/test_dpp build/test_vmc build/test_io
	./build/test_dsl_exact
	./build/test_coplanar_exact
	./build/test_dpp
	./build/test_vmc
	./build/test_io

debug: build/debug_test_dsl_exact build/debug_test_coplanar_exact build/debug_test_dpp build/debug_test_vmc build/debug_test_io
	./build/debug_test_dsl_exact
	./build/debug_test_coplanar_exact
	./build/debug_test_dpp
	./build/debug_test_vmc
	./build/debug_test_io

clean:
	rm -rf build

.PHONY: all example test debug clean

CXX      ?= c++
PREFIX   ?= $(shell brew --prefix 2>/dev/null || echo /usr/local)
WARN     := -Wall -Wextra
# -DNDEBUG removes Eigen's range checks (eigen_assert) on every access: essential for speed.
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG $(WARN)
DBGFLAGS ?= -std=c++17 -O0 -g $(WARN)
INCLUDES := -Isrc -I$(PREFIX)/include -I$(PREFIX)/include/eigen3

HEADERS  := $(shell find src -name '*.hpp')

all: example test

build/%: examples/%.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

build/test_%: tests/test_%.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

# Same tests with asserts (Eigen bounds checks) on and no optimization.
build/debug_test_%: tests/test_%.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(DBGFLAGS) $(INCLUDES) $< -o $@

example: build/dsl

test: build/test_dsl_exact
	./build/test_dsl_exact

debug: build/debug_test_dsl_exact
	./build/debug_test_dsl_exact

clean:
	rm -rf build

.PHONY: all example test debug clean

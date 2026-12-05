#!/bin/sh
# Builds and runs all CPU tests (every tests/test_*.cpp without the "aic:gpu" marker) with a plain C++20
# compiler. No CMake needed. Works on Linux, macOS and Termux (Android):  sh scripts/run_tests.sh
# Optional: name tests to run only those:  sh scripts/run_tests.sh test_io test_ops
set -e
cd "$(dirname "$0")/.."
CXX="${CXX:-$(command -v clang++ || command -v g++ || command -v c++)}"
[ -n "$CXX" ] || { echo "No C++ compiler found. In Termux run: pkg install clang"; exit 1; }
OUT="${TMPDIR:-/tmp}/aicplus-build"
mkdir -p "$OUT"
. scripts/sources.sh
echo "compiler: $CXX"
aic_compile $CORE_SRC $ENGINE_CPU_SRC
LIBOBJS="$OBJS"
TESTS="${*:-$CPU_TESTS}"
for t in $TESTS; do
  echo "== building $t"
  aic_compile tests/$t.cpp
  $CXX $OBJS $LIBOBJS -o "$OUT/$t" -pthread
  echo "== running $t"
  "$OUT/$t"
done
echo; echo "ALL TESTS PASSED"

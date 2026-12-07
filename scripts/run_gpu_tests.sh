#!/bin/sh
# Builds and runs the GPU (OpenCL/Adreno) tests (every tests/test_*.cpp with the "aic:gpu" marker): op parity
# with the CPU executor, training, a small benchmark, the transformer/LoRA tests and the engine / C API tests.
# Works on a PC with any OpenCL runtime and in Termux on a Snapdragon phone:  sh scripts/run_gpu_tests.sh
# Optional: name tests to run only those (test_gpu always runs first):  sh scripts/run_gpu_tests.sh test_gpu test_engine
# Every test runs even when one fails and the failing names are listed at the end; FAIL_FAST=1 stops at the first failure.
set -e
cd "$(dirname "$0")/.."
CXX="${CXX:-$(command -v clang++ || command -v g++)}"
OUT="${TMPDIR:-/tmp}/aicplus-build"; mkdir -p "$OUT"
. scripts/sources.sh
aic_compile $CORE_SRC $ADRENO_SRC $ENGINE_SRC
LIBOBJS="$OBJS"
TESTS="${*:-$GPU_TESTS}"
# test_gpu is the probe that decides whether an OpenCL device can be opened: build it even when only other tests were named
case " $TESTS " in *" test_gpu "*) ;; *) TESTS="test_gpu $TESTS" ;; esac
for t in $TESTS; do
  echo "== building $t"
  aic_compile tests/$t.cpp
  $CXX $OBJS $LIBOBJS -o "$OUT/$t" -ldl -pthread
done
# Android hides /vendor from apps like Termux: list it in LD_LIBRARY_PATH (for the tests only), with
# /system/lib64 first so the vendor's older libc++ does not shadow the system one. Exit code 2 = no OpenCL.
found=""
for path in "/system/lib64:/vendor/lib64:/system/vendor/lib64" "/vendor/lib64:/system/vendor/lib64"; do
  code=0
  LD_LIBRARY_PATH="$path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$OUT/test_gpu" || code=$?
  if [ "$code" -ne 2 ]; then found="$path"; break; fi
done
[ -n "$found" ] || { echo "No OpenCL device could be opened."; exit 2; }
[ "$code" -eq 0 ] || exit "$code"
# A failing test does not hide the ones after it (a phone run is slow: one pass should show everything that fails);
# FAIL_FAST=1 stops at the first failure instead.
failed=""
for t in $TESTS; do
  [ "$t" = test_gpu ] && continue
  echo; echo "== $t"
  if ! LD_LIBRARY_PATH="$found${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$OUT/$t"; then
    failed="$failed $t"
    [ -z "${FAIL_FAST:-}" ] || break
  fi
done
if [ -n "$failed" ]; then echo; echo "FAILED GPU TESTS:$failed"; exit 1; fi
echo; echo "ALL GPU TESTS PASSED"

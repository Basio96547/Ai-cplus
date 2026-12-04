#!/bin/sh
# Builds and runs the GPU (OpenCL/Adreno) tests: parity with the CPU executor, training, and a small benchmark.
# Works on a PC with any OpenCL runtime and in Termux on a Snapdragon phone:  sh scripts/run_gpu_tests.sh
set -e
cd "$(dirname "$0")/.."
CXX="${CXX:-$(command -v clang++ || command -v g++)}"
OUT="${TMPDIR:-/tmp}/aicplus-build"; mkdir -p "$OUT"
SRC="core/tensor.cpp core/graph.cpp backends/cpu/ops.cpp backends/cpu/kernels.cpp compiler/autodiff.cpp \
compiler/memory_planner.cpp runtime/executor.cpp train/optimizer.cpp \
backends/adreno/cl_api.cpp backends/adreno/kernels_src.cpp backends/adreno/adreno_executor.cpp"
echo "== building test_gpu"
$CXX -std=c++20 -O2 -I. $SRC tests/test_gpu.cpp -o "$OUT/test_gpu" -ldl
# Android hides /vendor from apps like Termux: list it in LD_LIBRARY_PATH (for the test only), with
# /system/lib64 first so the vendor's older libc++ does not shadow the system one. Exit code 2 = no OpenCL.
for path in "/system/lib64:/vendor/lib64:/system/vendor/lib64" "/vendor/lib64:/system/vendor/lib64"; do
  code=0
  LD_LIBRARY_PATH="$path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$OUT/test_gpu" || code=$?
  [ "$code" -ne 2 ] && exit "$code"
done
exit 2

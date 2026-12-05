#!/bin/sh
# Builds and runs the GPU (OpenCL/Adreno) tests: op parity with the CPU executor, training, a small
# benchmark, and the transformer/LoRA tests.  Works on a PC with any OpenCL runtime and in Termux on a
# Snapdragon phone:  sh scripts/run_gpu_tests.sh
set -e
cd "$(dirname "$0")/.."
CXX="${CXX:-$(command -v clang++ || command -v g++)}"
OUT="${TMPDIR:-/tmp}/aicplus-build"; mkdir -p "$OUT"
SRC="core/tensor.cpp core/graph.cpp backends/cpu/ops.cpp backends/cpu/kernels.cpp compiler/autodiff.cpp \
compiler/memory_planner.cpp runtime/executor.cpp train/optimizer.cpp nn/llama.cpp nn/lora_io.cpp runtime/thermal.cpp io/json.cpp io/safetensors.cpp io/tokenizer.cpp io/unigram.cpp \
engine/runner.cpp engine/train.cpp engine/generate.cpp engine/capi.cpp \
backends/adreno/cl_api.cpp backends/adreno/kernels_src.cpp backends/adreno/adreno_executor.cpp"
for t in test_gpu test_llama test_engine; do
  echo "== building $t"
  $CXX -std=c++20 -O2 -I. $SRC tests/$t.cpp -o "$OUT/$t" -ldl -pthread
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
echo; echo "== transformer / LoRA tests"
LD_LIBRARY_PATH="$found${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$OUT/test_llama"

echo; echo "== engine / C API tests"
LD_LIBRARY_PATH="$found${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$OUT/test_engine"

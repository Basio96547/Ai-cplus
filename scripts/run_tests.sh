#!/bin/sh
# Builds and runs all tests with a plain C++20 compiler. No CMake needed.
# Works on Linux, macOS and Termux (Android):  sh scripts/run_tests.sh
set -e
cd "$(dirname "$0")/.."
CXX="${CXX:-$(command -v clang++ || command -v g++ || command -v c++)}"
[ -n "$CXX" ] || { echo "No C++ compiler found. In Termux run: pkg install clang"; exit 1; }
OUT="${TMPDIR:-/tmp}/aicplus-build"
mkdir -p "$OUT"
LIB="core/tensor.cpp core/graph.cpp backends/cpu/ops.cpp backends/cpu/kernels.cpp \
compiler/autodiff.cpp compiler/memory_planner.cpp runtime/executor.cpp train/optimizer.cpp \
nn/llama.cpp nn/lora_io.cpp io/json.cpp io/safetensors.cpp io/tokenizer.cpp runtime/thermal.cpp"
echo "compiler: $CXX"
for t in test_ops test_graph test_io test_thermal; do
  echo "== building $t"
  $CXX -std=c++20 -O2 -I. $LIB tests/$t.cpp -o "$OUT/$t"
  echo "== running $t"
  "$OUT/$t"
done
# semantic memory and the safetensors row reader (no GPU, no model)
for t in test_memory test_semantic_memory test_embed; do
  echo "== building $t"
  $CXX -std=c++20 -O2 -I. core/tensor.cpp io/json.cpp io/safetensors.cpp engine/memory.cpp engine/semantic_memory.cpp tests/$t.cpp -o "$OUT/$t"
  echo "== running $t"
  "$OUT/$t"
done
echo; echo "ALL TESTS PASSED"

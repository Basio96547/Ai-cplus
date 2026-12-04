#!/bin/sh
# Builds and runs the OpenCL probe (what OpenCL does this phone expose, and how fast is it).
set -e
cd "$(dirname "$0")/.."
CXX="${CXX:-$(command -v clang++ || command -v g++)}"
OUT="${TMPDIR:-/tmp}/aicplus-build"; mkdir -p "$OUT"
$CXX -std=c++20 -O2 -I. tools/clprobe.cpp backends/cpu/kernels.cpp -o "$OUT/clprobe" -ldl
"$OUT/clprobe"

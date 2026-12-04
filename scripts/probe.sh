#!/bin/sh
# Builds and runs the OpenCL probe (what OpenCL does this phone expose, and how fast is it).
set -e
cd "$(dirname "$0")/.."
CXX="${CXX:-$(command -v clang++ || command -v g++)}"
OUT="${TMPDIR:-/tmp}/aicplus-build"; mkdir -p "$OUT"
$CXX -std=c++20 -O2 -I. tools/clprobe.cpp backends/cpu/kernels.cpp -o "$OUT/clprobe" -ldl
# On Android the linker hides /vendor from apps like Termux; listing it in LD_LIBRARY_PATH
# (for the probe only, not for the compiler) opens it up so libOpenCL.so can be loaded.
LD_LIBRARY_PATH="/vendor/lib64:/system/vendor/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$OUT/clprobe"

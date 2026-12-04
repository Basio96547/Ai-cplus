#!/bin/sh
# Builds and runs the OpenCL probe (what OpenCL does this phone expose, and how fast is it).
set -e
cd "$(dirname "$0")/.."
CXX="${CXX:-$(command -v clang++ || command -v g++)}"
OUT="${TMPDIR:-/tmp}/aicplus-build"; mkdir -p "$OUT"
$CXX -std=c++20 -O2 -I. tools/clprobe.cpp backends/cpu/kernels.cpp -o "$OUT/clprobe" -ldl

# Android's linker hides /vendor from apps such as Termux, so the vendor OpenCL library must be
# listed in LD_LIBRARY_PATH (for the probe only, not for the compiler). Order matters: if the
# vendor's older libc++.so comes first, system libraries fail with "cannot locate symbol
# __hash_memory", so /system/lib64 goes first. Try that, then the plain vendor-first order.
for path in "/system/lib64:/vendor/lib64:/system/vendor/lib64" "/vendor/lib64:/system/vendor/lib64"; do
  echo ">>> LD_LIBRARY_PATH=$path"
  code=0
  LD_LIBRARY_PATH="$path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$OUT/clprobe" || code=$?
  [ "$code" -ne 2 ] && exit "$code"
done
exit 2

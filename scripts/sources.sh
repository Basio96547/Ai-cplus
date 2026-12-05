# Shared by run_tests.sh, run_gpu_tests.sh and aic.sh (sourced, repo root as current directory; needs $CXX and $OUT).
#
# Every .cpp in the library directories is part of the build, so a new source file needs NO script edit.
# Two markers in a file's first lines choose where it belongs:
#   engine/*.cpp with "aic:cpu-only"  -> also linked into the CPU test suite (no OpenCL, no model needed)
#   tests/test_*.cpp with "aic:gpu"   -> built and run by run_gpu_tests.sh (needs an OpenCL device); the rest by run_tests.sh
# Objects are cached in $OUT/obj and rebuilt only when their source or any header changed, in parallel.

CORE_SRC=$(ls core/*.cpp backends/cpu/*.cpp compiler/*.cpp runtime/*.cpp train/*.cpp nn/*.cpp io/*.cpp)
ADRENO_SRC=$(ls backends/adreno/*.cpp)
ENGINE_SRC=$(ls engine/*.cpp | grep -v '/capi_export\.cpp$')
ENGINE_CPU_SRC=""
for f in engine/*.cpp; do
  if head -3 "$f" | grep -q 'aic:cpu-only'; then ENGINE_CPU_SRC="$ENGINE_CPU_SRC $f"; fi
done
# tests/test_*.cpp split by the marker in the first lines
CPU_TESTS=""
GPU_TESTS=""
for f in tests/test_*.cpp; do
  t=$(basename "$f" .cpp)
  if head -3 "$f" | grep -q 'aic:gpu'; then GPU_TESTS="$GPU_TESTS $t"; else CPU_TESTS="$CPU_TESTS $t"; fi
done
JOBS="${AIC_JOBS:-$(nproc 2>/dev/null || echo 2)}"

# aic_compile SRC...   compiles what is out of date and sets OBJS to the object files, in the same order.
aic_compile() {
  OBJS=""
  mkdir -p "$OUT/obj"
  todo="$OUT/obj/.todo.$$"
  : > "$todo"
  for s in "$@"; do
    o="$OUT/obj/$(echo "${s%.cpp}" | tr / _).o"
    OBJS="$OBJS $o"
    if [ ! -f "$o" ] || [ "$s" -nt "$o" ] || \
       [ -n "$(find . \( -path ./.claude -o -path ./build \) -prune -o \( -name '*.h' -o -name '*.inc' \) -newer "$o" -print -quit)" ]; then
      echo "$s $o" >> "$todo"
    fi
  done
  if [ -s "$todo" ]; then
    # one "source object" pair per line; xargs stops with an error when any compile fails
    CXX="$CXX" xargs -P "$JOBS" -L1 sh -c 'echo "  compiling $0"; $CXX -std=c++20 -O2 -I. -c "$0" -o "$1"' < "$todo" || { rm -f "$todo"; return 1; }
  fi
  rm -f "$todo"
}

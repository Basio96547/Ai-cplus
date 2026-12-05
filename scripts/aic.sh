#!/bin/sh
# Builds (when sources changed) and runs the aic_lora tool with the OpenCL library path Termux needs.
#   sh scripts/aic.sh train --model models/SmolLM2-135M --text data.txt --steps 100
#   sh scripts/aic.sh generate --model models/SmolLM2-135M --prompt "Once upon a time"
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CXX="${CXX:-$(command -v clang++ || command -v g++)}"
OUT="${TMPDIR:-/tmp}/aicplus-build"; mkdir -p "$OUT"
BIN="$OUT/aic_lora"
if [ ! -x "$BIN" ] || [ -n "$(find . \( -name '*.cpp' -o -name '*.h' -o -name '*.inc' \) -newer "$BIN" | head -1)" ]; then
  echo "building aic_lora ..."
  $CXX -std=c++20 -O2 -I. core/tensor.cpp core/graph.cpp backends/cpu/ops.cpp backends/cpu/kernels.cpp \
    compiler/autodiff.cpp compiler/memory_planner.cpp runtime/executor.cpp train/optimizer.cpp nn/llama.cpp \
    nn/lora_io.cpp runtime/thermal.cpp io/json.cpp io/safetensors.cpp io/tokenizer.cpp io/unigram.cpp backends/adreno/cl_api.cpp \
    backends/adreno/kernels_src.cpp backends/adreno/adreno_executor.cpp engine/runner.cpp engine/train.cpp engine/generate.cpp tools/aic_lora.cpp -o "$BIN" -ldl
fi
for path in "/system/lib64:/vendor/lib64:/system/vendor/lib64" "/vendor/lib64:/system/vendor/lib64"; do
  code=0
  LD_LIBRARY_PATH="$path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$BIN" "$@" || code=$?
  [ "$code" -ne 2 ] && exit "$code"
done
echo "No OpenCL device could be opened."; exit 2

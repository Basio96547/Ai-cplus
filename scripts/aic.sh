#!/bin/sh
# Builds (only what changed) and runs the aic_lora tool with the OpenCL library path Termux needs.
#   sh scripts/aic.sh train --model models/SmolLM2-135M --text data.txt --steps 100
#   sh scripts/aic.sh generate --model models/SmolLM2-135M --prompt "Once upon a time"
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CXX="${CXX:-$(command -v clang++ || command -v g++)}"
OUT="${TMPDIR:-/tmp}/aicplus-build"; mkdir -p "$OUT"
. scripts/sources.sh
BIN="$OUT/aic_lora"
# A build chatter on stdout would corrupt commands whose output is parsed (tokenize, predict ...): send it to stderr.
aic_compile $CORE_SRC $ADRENO_SRC $ENGINE_SRC tools/aic_lora.cpp >&2
if [ ! -x "$BIN" ] || [ -n "$(for o in $OBJS; do [ "$o" -nt "$BIN" ] && echo "$o"; done | head -1)" ]; then
  echo "linking aic_lora ..." >&2
  $CXX $OBJS -o "$BIN" -ldl -pthread >&2
fi
for path in "/system/lib64:/vendor/lib64:/system/vendor/lib64" "/vendor/lib64:/system/vendor/lib64"; do
  code=0
  LD_LIBRARY_PATH="$path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$BIN" "$@" || code=$?
  [ "$code" -ne 2 ] && exit "$code"
done
echo "No OpenCL device could be opened."; exit 2

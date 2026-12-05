#!/bin/sh
# Trains the text-line recogniser (nn/crnn.h: conv + BatchNorm + BiLSTM + CTC) from scratch on this device, on the built-in 5x7
# bitmap font (io/synth_text.h), and prints what a phone owner wants to know: held-out character error rate, ms per training
# step, peak memory. Plain POSIX sh, works in Termux; it calls only scripts/aic.sh (which builds what changed and sets the OpenCL
# library path). Nothing is downloaded: the network starts from random weights, so scripts/get_model.sh is not needed.
#
#   sh scripts/ocr_phone.sh                 # 500 steps, batch 16, small preset, digits, on the GPU (OpenCL), falling back to the CPU
#   sh scripts/ocr_phone.sh 200             # 200 steps
#   sh scripts/ocr_phone.sh 500 --lr 2e-3 --max-len 8     # more train-ocr flags are passed through (see tools/aic_lora.cpp usage)
# Environment: DEVICE=cpu (skip OpenCL)  PRESET=standard (7.69 M parameters, 32 x 400 input: minutes per step, needs ~0.5-1 GB)
#              FUSED=1 (fused LSTM kernels: far fewer kernel launches per step)  BATCH=16  LR=3e-3  OUT=model folder
# Measured on a PC through PoCL (a CPU standing in for the GPU, NOT an Adreno): 500 steps of the small preset (124 315 parameters)
# on digits end at a held-out CER of 1.2 % (exact match 94.5 %, beam search 1.0 %), 109-134 ms/step with FUSED=1 (about 220 ms unrolled), 98 MB.
# 300 steps are not enough (CER 67 %: CTC first learns "blank only", then the characters). Phone numbers will differ.
# This measures training speed and memory on YOUR device; it says nothing about real documents (that needs your own images:
# sh scripts/aic.sh train-ocr --data FOLDER --charset charset.txt, see io/ocr_dataset.h).
set -e
cd "$(dirname "$0")/.."
STEPS="${1:-500}"
if [ $# -gt 0 ]; then shift; fi
DEVICE="${DEVICE:-gpu}"
OUT="${OUT:-${TMPDIR:-/tmp}/aic_ocr_phone}"
LOG="${OUT}.log"; CODE="${OUT}.code"
mkdir -p "$(dirname "$OUT")"

attempt() {
  echo "== train-ocr on $DEVICE: $STEPS steps, preset ${PRESET:-small}, batch ${BATCH:-16}, fused-rnn ${FUSED:-0}"
  { c=0
    sh scripts/aic.sh train-ocr --device "$DEVICE" --preset "${PRESET:-small}" --steps "$STEPS" --batch "${BATCH:-16}" \
      --lr "${LR:-3e-3}" --fused-rnn "${FUSED:-0}" --out "$OUT" "$@" || c=$?
    echo "$c" > "$CODE"; } 2>&1 | tee "$LOG"
  code=$(cat "$CODE")
}

attempt "$@"
if [ "$code" -eq 2 ] && [ "$DEVICE" = gpu ]; then
  echo "no OpenCL device on this machine: training on the CPU instead"
  DEVICE=cpu
  attempt "$@"
fi
[ "$code" -eq 0 ] || { echo "train-ocr failed (exit $code), log: $LOG"; exit "$code"; }

R="$(grep '^RESULT ' "$LOG" | tail -1)"
[ -n "$R" ] || { echo "no RESULT line in $LOG"; exit 1; }
echo
echo "== summary"
echo "$R" | awk '{
  for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
  num = "^[0-9.eE+-]+$"
  printf "device %s, %d steps, %d parameters, %d frames per line\n", v["device"], v["steps"], v["params"], v["frames"]
  if (v["loss_first"] ~ num && v["loss_last"] ~ num) printf "CTC loss %.3f -> %.3f\n", v["loss_first"], v["loss_last"]
  if (v["cer"] ~ num) printf "held-out CER %.2f %%, exact match %.1f %%", 100 * v["cer"], 100 * v["exact"]; else printf "held-out CER n/a"
  if (v["beam_cer"] ~ num) printf "  (beam search CER %.2f %%)", 100 * v["beam_cer"]
  printf "\n"
  printf "speed %s ms/step, peak memory %s MB, total %s s\n", v["ms_per_step"], v["peak_mb"], v["seconds"]
}'
echo
echo "== reading a freshly drawn line with the saved model ($OUT)"
sh scripts/aic.sh predict-ocr --model "$OUT" --device "$DEVICE" --synth 905137 --seed 7 || true
echo "log: $LOG"

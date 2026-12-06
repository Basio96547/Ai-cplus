#!/bin/sh
# Trains the four image-to-image networks (FSRCNN, ESPCN, DnCNN, U-Net) on the phone with the built-in synthetic data (no download,
# no dataset) and prints, per network, the held-out quality before / after training, the time per step and the peak memory.
#   sh scripts/imgnets_phone.sh                      quick run: a few hundred small steps per network (a minute or two)
#   sh scripts/imgnets_phone.sh --steps 600          more steps
#   sh scripts/imgnets_phone.sh --real               real sizes: FSRCNN x3 on 128x128 LR patches (batch 16), DnCNN-17 on 128x128 (batch 8),
#                                                    U-Net base 16 on 256x256 (batch 4), 3 steps each: time and memory only
#   sh scripts/imgnets_phone.sh --device cpu         the CPU executor instead of the GPU (default: gpu when OpenCL opens, else cpu)
#   sh scripts/imgnets_phone.sh --data DIR           your own photos: DIR (+ DIR/masks for the U-Net) instead of the synthetic images
# Everything goes through scripts/aic.sh (builds only what changed, sets the OpenCL library path Termux needs); the trained models
# land in imgnets_out/<network>/ (model.safetensors with torch state_dict names + imgnet.json), ready for
#   sh scripts/aic.sh apply-sr --model imgnets_out/fsrcnn --image photo.jpg --out photo_x2.png
# Output lines: "RESULT <net> <metric before> -> <after> (<baseline>) | <ms>/step | peak <MB> MB".
set -e
cd "$(dirname "$0")/.."
STEPS=300; REAL=0; DEVICE=auto; DATA=""; OUT="imgnets_out"
while [ $# -gt 0 ]; do
  case "$1" in
    --steps) STEPS="$2"; shift 2 ;;
    --real) REAL=1; shift ;;
    --device) DEVICE="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "usage: sh scripts/imgnets_phone.sh [--steps N] [--real] [--device auto|cpu|gpu] [--data DIR] [--out DIR]"; exit 1 ;;
  esac
done
[ "$REAL" = 1 ] && STEPS=3
DATAARG=""; [ -n "$DATA" ] && DATAARG="--data $DATA"
mkdir -p "$OUT"

# run_net LABEL COMMAND NET-ARGS...: runs one training, prints the log's last lines and one summary line
run_net() {
  label="$1"; cmd="$2"; shift 2
  echo
  echo "== $label"
  log="$OUT/$label.log"
  if sh scripts/aic.sh "$cmd" --device "$DEVICE" --steps "$STEPS" --out "$OUT/$label" $DATAARG "$@" > "$log" 2>&1; then :; else
    echo "FAILED, see $log:"; tail -5 "$log"; return 1
  fi
  grep -E "^(backend|held-out|IoU per class|[0-9]+ steps in)" "$log"
  res=$(grep "^result:" "$log" | tail -1)
  case "$cmd" in
    train-seg)
      b=$(echo "$res" | sed -n 's/.*miou_before=\([0-9.]*\).*/\1/p'); a=$(echo "$res" | sed -n 's/.*miou_after=\([0-9.]*\).*/\1/p'); base=$(echo "$res" | sed -n 's/.*miou_baseline=\([0-9.]*\).*/\1/p'); unit="mIoU (all-background $base)" ;;
    *)
      b=$(echo "$res" | sed -n 's/.*psnr_before=\([0-9.]*\).*/\1/p'); a=$(echo "$res" | sed -n 's/.*psnr_after=\([0-9.]*\).*/\1/p'); base=$(echo "$res" | sed -n 's/.*psnr_baseline=\([0-9.]*\).*/\1/p')
      if [ "$cmd" = train-sr ]; then unit="dB PSNR (bicubic $base)"; else unit="dB PSNR (noisy input $base)"; fi ;;
  esac
  ms=$(echo "$res" | sed -n 's/.*ms_per_step=\([0-9.]*\).*/\1/p'); mb=$(echo "$res" | sed -n 's/.*peak_mb=\([0-9]*\).*/\1/p')
  echo "RESULT $label $b -> $a $unit | $ms ms/step | peak $mb MB" | tee -a "$OUT/summary.txt"
}

: > "$OUT/summary.txt"
if [ "$REAL" = 1 ]; then
  run_net fsrcnn train-sr --net fsrcnn --scale 3 --channels 1 --patch 128 --batch 16 --eval-patches 2 --synthetic-size 400 --synthetic-images 6
  run_net dncnn train-denoise --net dncnn --depth 17 --channels 1 --patch 128 --batch 8 --eval-patches 2 --synthetic-size 256 --synthetic-images 6
  run_net unet train-seg --net unet-small --base 16 --levels 4 --classes 4 --channels 3 --patch 256 --batch 4 --eval-patches 2 --synthetic-size 320 --synthetic-images 6
else
  run_net fsrcnn train-sr --net fsrcnn-s --scale 2 --residual 1 --patch 16 --batch 16 --lr 0.002
  run_net espcn train-sr --net espcn --scale 3 --patch 16 --batch 16 --lr 0.002
  run_net dncnn train-denoise --net dncnn --depth 6 --features 32 --patch 40 --batch 8 --sigma 25 --lr 0.001
  run_net unet train-seg --net unet-small --base 8 --levels 3 --classes 4 --channels 3 --patch 64 --batch 4 --lr 0.002
fi
echo
echo "== summary"
cat "$OUT/summary.txt"

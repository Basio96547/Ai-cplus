#!/bin/sh
# MobileNetV3 image classifier on the phone (Termux friendly, plain sh): download the pretrained timm model, classify photos,
# fine-tune on your own photos, report accuracy, ms per step and peak memory.
#
#   sh scripts/mobilenetv3_phone.sh                       download timm/mobilenetv3_large_100.ra_in1k, classify the test photos of
#                                                         tests/data, fit a new head on those photos (a plumbing demo, see below)
#   sh scripts/mobilenetv3_phone.sh MODEL_DIR [DATA]      use this timm folder; DATA = TSV "path<TAB>label" or a folder with one
#                                                         sub-folder of photos per class (your own photos: the real use)
# Environment:
#   MODEL_REPO=timm/mobilenetv3_small_100.lamb_in1k   another timm MobileNetV3 repo (large_/small_ 050 075 100)
#   PHOTOS=DIR       classify the photos in DIR (recursively) as well
#   MODE=full        also run full fine-tuning (every weight, frozen BatchNorm, batch 8; Large plans ~415 MB of activations)
#   STEPS=N          fitting iterations of the head (default 300) / optimizer steps of MODE=full (default 120)
#   DEVICE=auto|gpu|cpu   (default auto: OpenCL, exit code 2 -> no device)
#   AIC="sh scripts/aic.sh"   the command that runs imgcls-predict / imgcls-train (tests/test_mobilenetv3_review.cpp puts a stand-in here)
# Exit status: 0 when every step worked; a failed imgcls-predict / imgcls-train stops the script with that command's exit code.
#
# The model files come straight from huggingface.co with curl (scripts/get_model.sh insists on tokenizer.json, which an image model
# does not have). Without network access, copy config.json and model.safetensors of the repo into MODEL_DIR by hand.
# The photos of tests/data are test patterns, not natural images: the predicted ImageNet classes show that the pipeline runs end to end
# (decode -> resize / crop -> network -> softmax), the head-only accuracy that fitting works. Use your own photos for real numbers.
set -e
cd "$(dirname "$0")/.."
REPO="${MODEL_REPO:-timm/mobilenetv3_large_100.ra_in1k}"
DIR="${1:-models/$(basename "$REPO")}"
DATA="$2"
DEVICE="${DEVICE:-auto}"
TMP="${TMPDIR:-/tmp}/aic_mnv3_phone"
mkdir -p "$TMP"
# The command that runs the classifier (a stand-in can be put here: tests/test_mobilenetv3_review.cpp checks the exit codes with one).
AIC="${AIC:-sh scripts/aic.sh}"

# run_logged LOG COMMAND ARGS...: the output goes to the screen and into LOG, and the exit status is COMMAND's. Plain sh has no
# pipefail, so "COMMAND | tee LOG" would report tee's status (always 0) and `set -e` could not stop the script after a failed run.
run_logged() {
  _log="$1"; shift
  rm -f "$_log.status"
  { "$@" 2>&1 || echo "$?" > "$_log.status"; } | tee "$_log"
  if [ -s "$_log.status" ]; then return "$(cat "$_log.status")"; fi
  return 0
}

# ---- 1. model -----------------------------------------------------------------------------------------------------------------
mkdir -p "$DIR"
for f in config.json model.safetensors; do
  if [ -s "$DIR/$f" ]; then echo "have $DIR/$f"; continue; fi
  echo "downloading $f of $REPO ..."
  if ! curl -fL --retry 3 -C - -o "$DIR/$f" "https://huggingface.co/$REPO/resolve/main/$f"; then
    rm -f "$DIR/$f"
    echo "download failed. Put config.json and model.safetensors of https://huggingface.co/$REPO into $DIR and run this again." >&2
    exit 1
  fi
done
grep -q '"architecture"' "$DIR/config.json" || { echo "$DIR/config.json has no \"architecture\": not a timm model folder" >&2; exit 1; }
echo "model: $DIR ($(wc -c < "$DIR/model.safetensors") bytes of weights)"

# ImageNet class names for a stock 1000-class model (a fine-tuned folder carries its own)
LABELS=""
if grep -q '"num_classes": *1000' "$DIR/config.json" && [ -s data/imagenet1k_labels.txt ]; then LABELS="--labels data/imagenet1k_labels.txt"; fi

# ---- 2. classify photos -----------------------------------------------------------------------------------------------------------
LIST="$TMP/photos.txt"
: > "$LIST"
for p in $(ls tests/data/jpeg/*.jpg 2>/dev/null | grep -v '/rej_' | head -6) $(ls tests/data/image/png/*.png 2>/dev/null | awk 'NR % 40 == 1' | head -4); do echo "$p" >> "$LIST"; done
if [ -n "$PHOTOS" ]; then find "$PHOTOS" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' \) | sort | head -100 >> "$LIST"; fi
[ -s "$LIST" ] || { echo "no photos to classify (run from a checkout with tests/data, or set PHOTOS=DIR)" >&2; exit 1; }
echo; echo "== classify $(wc -l < "$LIST") photos (top 3)"
code=0
$AIC imgcls-predict --model "$DIR" $LABELS --list "$LIST" --topk 3 --device "$DEVICE" || code=$?
[ "$code" -eq 0 ] || { echo "imgcls-predict failed (exit code $code)" >&2; exit "$code"; }

# ---- 3. fine-tune ------------------------------------------------------------------------------------------------------------------
if [ -z "$DATA" ]; then
  # demo data: the test photos of three file formats as three classes (jpeg / png / bmp), so the run needs nothing but this checkout
  DATA="$TMP/demo.tsv"
  : > "$DATA"
  # (the rej_*.jpg files are corrupt on purpose: decoder test cases)
  for p in $(ls tests/data/jpeg/*.jpg 2>/dev/null | grep -v '/rej_'); do printf '%s\tjpeg\n' "$PWD/$p" >> "$DATA"; done
  for p in $(ls tests/data/image/png/*17x33*.png 2>/dev/null | head -60); do printf '%s\tpng\n' "$PWD/$p" >> "$DATA"; done
  for p in $(ls tests/data/image/bmp/*17x33*.bmp 2>/dev/null | head -60); do printf '%s\tbmp\n' "$PWD/$p" >> "$DATA"; done
  echo; echo "== demo data: $(wc -l < "$DATA") test photos in classes: $(cut -f2 "$DATA" | sort | uniq -c | tr '\n' ' ')"
fi
OUT="$TMP/head_out"
echo; echo "== head-only fine-tuning: frozen backbone, features cached once, classifier fitted on the phone"
code=0
run_logged "$TMP/head.log" $AIC imgcls-train --model "$DIR" --data "$DATA" --out "$OUT" --mode head --steps "${STEPS:-300}" --device "$DEVICE" --aug-copies 1 --holdout 0.2 || code=$?
[ "$code" -eq 0 ] || { echo "imgcls-train (head-only) failed (exit code $code); see $TMP/head.log" >&2; exit "$code"; }
echo; echo "== head-only summary"
grep -E "held-out accuracy after training|training-set accuracy after training" "$TMP/head.log" | tail -1 || true
awk '/ms per batch of/ { for (i = 1; i <= NF; i++) if ($i == "ms") { v = $(i - 1); n++; s += v } } END { if (n) printf "feature extraction: %.0f ms per batch of 8 images (mean of %d reports) = %.0f ms per image\n", s / n, n, s / n / 8 }' "$TMP/head.log"
awk '/^result:/ { for (i = 1; i <= NF; i++) if ($i == "peak") print "peak memory: " $(i + 1) " MB" }' "$TMP/head.log"
echo "classify with the new head:  $AIC imgcls-predict --model $OUT --image PHOTO.jpg"

if [ "$MODE" = full ]; then
  echo; echo "== full fine-tuning: every weight trains, BatchNorm frozen, batch 8"
  code=0
  run_logged "$TMP/full.log" $AIC imgcls-train --model "$DIR" --data "$DATA" --out "$TMP/full_out" --mode full --freeze-bn 1 --batch 8 --steps "${STEPS:-120}" --device "$DEVICE" || code=$?
  [ "$code" -eq 0 ] || { echo "imgcls-train (full) failed (exit code $code); see $TMP/full.log" >&2; exit "$code"; }
  echo; echo "== full fine-tuning summary"
  grep -E "held-out accuracy after training|training-set accuracy after training" "$TMP/full.log" | tail -1 || true
  awk '/^result:/ { for (i = 1; i <= NF; i++) if ($i == "peak") print "peak memory: " $(i + 1) " MB" }' "$TMP/full.log"
  awk '/ms\/step/ { for (i = 1; i <= NF; i++) if ($i == "ms/step") { s += $(i - 1); n++ } } END { if (n) printf "speed: %.0f ms/step at batch 8 (mean of %d reports)\n", s / n, n }' "$TMP/full.log"
fi
echo; echo "logs: $TMP"

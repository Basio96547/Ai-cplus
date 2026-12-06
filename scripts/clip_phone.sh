#!/bin/sh
# CLIP photo search on the phone (Termux): index photos once, then find them with words, and name what a photo shows.
#   sh scripts/clip_phone.sh                                  # openai/clip-vit-base-patch32, the photos of tests/data
#   CLIP_PHOTOS=/sdcard/DCIM/Camera sh scripts/clip_phone.sh  # your photos (a folder with PNG / BMP / PNM / JPEG files, or one file)
#   CLIP_REPO=laion/CLIP-ViT-B-32-laion2B-s34B-b79K sh scripts/clip_phone.sh
# Settings (environment): CLIP_REPO (Hub repository), CLIP_MODEL_DIR (an already prepared folder: nothing is downloaded),
#   CLIP_PHOTOS, CLIP_QUERIES (file, one text query per line), CLIP_LABELS (comma list for the zero-shot step), CLIP_K (hits per
#   query, 5), CLIP_DEVICE (gpu = OpenCL, the default, or cpu), CLIP_REINDEX=1 (forget the saved index), CLIP_GPU_SHARE,
#   CLIP_LINES (photos listed one by one in the zero-shot step, 20; the best label of every photo is always counted).
#
# It only calls scripts/get_model.sh (download) and scripts/aic.sh (build + run). What the engine reads from the model folder:
#   config.json              required  model_type "clip": sizes, activation, end-of-text id
#   model.safetensors        required  float32, float16 or bfloat16 weights (text_model.*, vision_model.*, visual_projection.weight,
#                                      text_projection.weight, logit_scale). A PyTorch pickle (pytorch_model.bin) is never read.
#   vocab.json + merges.txt  the tokenizer (scripts/get_model.sh fetches them when the weights download worked); tokenizer.json
#                            alone is enough as well
#   preprocessor_config.json optional: scripts/get_model.sh does not fetch it, so the OpenAI settings are used (shorter side to 224
#                            with bicubic, centre crop 224, OpenAI mean / std): the same values every released ViT-B/32 uses.
# openai/clip-vit-base-patch32 has NO model.safetensors on the Hub (pytorch_model.bin, flax_model.msgpack, tf_model.h5): see the
# message below for what is needed. Real pretrained weights have not been run through this engine on the build machine (no
# internet there): the numbers are verified against random-weight transformers models (tests/test_clip.cpp); the first real
# run on your phone is also the first real-weights check, so compare a few rankings with what you expect.
set -e
cd "$(dirname "$0")/.."
REPO="${CLIP_REPO:-openai/clip-vit-base-patch32}"
DIR="${CLIP_MODEL_DIR:-models/$(basename "$REPO")}"
DEVICE="${CLIP_DEVICE:-gpu}"
K="${CLIP_K:-5}"
SHARE="${CLIP_GPU_SHARE:-1}"
WORK="${TMPDIR:-/tmp}/clip_phone"
mkdir -p "$WORK"

say() { printf '\n== %s\n' "$*"; }

say "1. model folder $DIR"
if [ -z "$CLIP_MODEL_DIR" ]; then
  # get_model.sh stops at the first file that cannot be downloaded (config.json, tokenizer.json, model.safetensors, then the
  # optional vocab.json / merges.txt)
  if ! sh scripts/get_model.sh "$REPO"; then
    [ -s "$DIR/model.safetensors" ] || rm -f "$DIR/model.safetensors"
  fi
fi
if [ ! -s "$DIR/model.safetensors" ] && [ ! -s "$DIR/config.json" ]; then
  echo
  echo "Nothing could be downloaded from $REPO (see the curl error above): check the network and the repository name, then run this script again."
  exit 5
fi
if [ ! -s "$DIR/model.safetensors" ]; then
  cat <<EOF

No $DIR/model.safetensors, so there are no weights the engine can read.
The Hub listing of openai/clip-vit-base-patch32 has pytorch_model.bin (a Python pickle: the engine does not read those on purpose),
flax_model.msgpack and tf_model.h5, but no model.safetensors, and scripts/get_model.sh needs that file. (If the curl error above
was a network error rather than "404 Not Found" for model.safetensors, simply run this script again.) You need ONE of these:

  A) Convert once, on a PC with Python (pip install torch transformers):
       python -c "from transformers import CLIPModel; CLIPModel.from_pretrained('$REPO').save_pretrained('clip_st', safe_serialization=True)"
     copy clip_st/model.safetensors to the phone as $DIR/model.safetensors (about 600 MB), then run this script again:
     it downloads the tokenizer files and goes on.
  B) Use a repository that already has model.safetensors, with the same ViT-B/32 architecture and preprocessing (different weights,
     trained on LAION-2B instead of OpenAI's data):
       CLIP_REPO=laion/CLIP-ViT-B-32-laion2B-s34B-b79K sh scripts/clip_phone.sh
EOF
  exit 3
fi
for f in config.json model.safetensors vocab.json merges.txt tokenizer.json preprocessor_config.json; do
  if [ -s "$DIR/$f" ]; then echo "  have $f"; else echo "  missing $f"; fi
done
if [ ! -s "$DIR/tokenizer.json" ] && { [ ! -s "$DIR/vocab.json" ] || [ ! -s "$DIR/merges.txt" ]; }; then
  echo "The tokenizer files are missing: run this script again (scripts/get_model.sh fetches vocab.json and merges.txt after the weights)."
  exit 4
fi

say "2. photos and queries"
LIST="$WORK/photos.txt"
: > "$LIST"
if [ -n "$CLIP_PHOTOS" ]; then
  PHOTO_ARG="$CLIP_PHOTOS"
  echo "photos: $CLIP_PHOTOS"
else
  # the photos of the test data: PNG and JPEG, three shapes (landscape, tall, very wide)
  for f in tests/data/image_processor/*.png tests/data/jpeg/photo_*.jpg tests/data/image/png/pil_photo_*.png; do
    [ -f "$f" ] && echo "$f" >> "$LIST"
  done
  echo "photos: the $(wc -l < "$LIST" | tr -d ' ') photos of tests/data ($LIST)"
fi
QUERIES="$WORK/queries.txt"
if [ -n "$CLIP_QUERIES" ]; then
  QUERIES="$CLIP_QUERIES"
else
  printf '%s\n' "a photo of a landscape" "a portrait of a person" "a black and white photo" "a close-up of a flower" "a very wide panorama" "text on a page" > "$QUERIES"
fi
LABELS="${CLIP_LABELS:-landscape,portrait,flower,animal,building,car,food,document}"
INDEX="$DIR/photos.idx"
[ -z "$CLIP_REINDEX" ] || rm -f "$INDEX"
echo "queries: $QUERIES ($(wc -l < "$QUERIES" | tr -d ' ') lines), index file: $INDEX"

# One step: prints the wall seconds (the first call also includes the incremental build of aic_lora by scripts/aic.sh; the tool
# itself prints its timings and the peak memory of the process: "peak memory: N MB").
timed() {
  t0=$(date +%s)
  if ! "$@"; then
    echo "The step failed. Without an OpenCL device (exit 2 above) try CLIP_DEVICE=cpu: slower, but it needs no GPU."
    exit 1
  fi
  echo "-- wall time of this step: $(( $(date +%s) - t0 )) s (the first step also includes building aic_lora and compiling the OpenCL kernels)"
}

say "3. index the photos and rank them for every query (the model is loaded once for all of it)"
if [ -n "$CLIP_PHOTOS" ]; then
  timed sh scripts/aic.sh clip-search --model "$DIR" --device "$DEVICE" --gpu-share "$SHARE" --index "$INDEX" --add "$CLIP_PHOTOS" --queries-file "$QUERIES" --k "$K"
else
  timed sh scripts/aic.sh clip-search --model "$DIR" --device "$DEVICE" --gpu-share "$SHARE" --index "$INDEX" --add-list "$LIST" --queries-file "$QUERIES" --k "$K"
fi

say "4. the same index again: no photo is decoded or embedded, only the query text goes through the model"
timed sh scripts/aic.sh clip-search --model "$DIR" --device "$DEVICE" --gpu-share "$SHARE" --index "$INDEX" --query "$(head -n 1 "$QUERIES")" --k "$K"

say "5. zero-shot: which of the labels ($LABELS) does each indexed photo show? (from the vectors stored in the index: no photo is decoded or embedded again)"
timed sh scripts/aic.sh clip-search --model "$DIR" --device "$DEVICE" --gpu-share "$SHARE" --index "$INDEX" --classify-index 1 --labels "$LABELS" --topk 3 --classify-lines "${CLIP_LINES:-20}"

echo
echo "done. Rankings are cosine similarities (CLIP scores of matching text and photo are typically 0.2 to 0.35)."
echo "Re-run with CLIP_PHOTOS=/path/to/your/photos to search your own pictures; the index $INDEX is kept, only new photos are embedded."

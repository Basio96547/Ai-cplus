#!/bin/sh
# Downloads a Hugging Face model folder (config + weights + tokenizer) for aic_lora.
#   sh scripts/get_model.sh                         -> models/SmolLM2-135M
#   sh scripts/get_model.sh HuggingFaceTB/SmolLM2-360M
#   sh scripts/get_model.sh Qwen/Qwen2.5-0.5B        (Arabic-capable; needs tokenizer.json, ~1 GB download)
#   sh scripts/get_model.sh intfloat/multilingual-e5-small   (sentence embeddings; SentencePiece models have no vocab.json / merges.txt)
#   AIC_MODEL_FILES="config.json model.safetensors" sh scripts/get_model.sh torch-pointcloud/pointnet.modelnet40.jiawei-ren
#       (repos without a tokenizer: fetch exactly the listed files, no vocab.json / merges.txt probe)
set -e
cd "$(dirname "$0")/.."
REPO="${1:-HuggingFaceTB/SmolLM2-135M}"
DIR="models/$(basename "$REPO")"
mkdir -p "$DIR"
for f in ${AIC_MODEL_FILES:-config.json tokenizer.json model.safetensors}; do
  if [ -s "$DIR/$f" ]; then echo "have $f"; continue; fi
  echo "downloading $f ..."
  curl -fL --retry 3 -C - -o "$DIR/$f" "https://huggingface.co/$REPO/resolve/main/$f"
done
# BPE models (SmolLM2, Qwen) also need these two; Unigram / WordPiece models do not have them
[ -z "${AIC_MODEL_FILES:-}" ] && for f in vocab.json merges.txt; do
  if [ -s "$DIR/$f" ]; then echo "have $f"; continue; fi
  echo "downloading $f (optional) ..."
  curl -fL --retry 3 -C - -o "$DIR/$f" "https://huggingface.co/$REPO/resolve/main/$f" || { rm -f "$DIR/$f"; echo "no $f in this repo (fine for non-BPE models)"; }
done
echo "model ready: $DIR"

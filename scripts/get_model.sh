#!/bin/sh
# Downloads a Hugging Face model folder (config + weights + tokenizer) for aic_lora.
#   sh scripts/get_model.sh                         -> models/SmolLM2-135M
#   sh scripts/get_model.sh HuggingFaceTB/SmolLM2-360M
#   sh scripts/get_model.sh Qwen/Qwen2.5-0.5B        (Arabic-capable; needs tokenizer.json, ~1 GB download)
set -e
cd "$(dirname "$0")/.."
REPO="${1:-HuggingFaceTB/SmolLM2-135M}"
DIR="models/$(basename "$REPO")"
mkdir -p "$DIR"
for f in config.json vocab.json merges.txt tokenizer.json model.safetensors; do
  if [ -s "$DIR/$f" ]; then echo "have $f"; continue; fi
  echo "downloading $f ..."
  curl -fL --retry 3 -C - -o "$DIR/$f" "https://huggingface.co/$REPO/resolve/main/$f"
done
echo "model ready: $DIR"

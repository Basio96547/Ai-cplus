#!/bin/sh
# Downloads a Hugging Face model folder (config + weights + tokenizer) for aic_lora.
#   sh scripts/get_model.sh                         -> models/SmolLM2-135M
#   sh scripts/get_model.sh HuggingFaceTB/SmolLM2-360M
#   sh scripts/get_model.sh Qwen/Qwen2.5-0.5B        (Arabic-capable; needs tokenizer.json, ~1 GB download)
#   sh scripts/get_model.sh intfloat/multilingual-e5-small   (sentence embeddings; SentencePiece models have no vocab.json / merges.txt)
#   sh scripts/get_model.sh openai/whisper-tiny      (speech recognition, ~150 MB; see scripts/whisper_phone.sh)
#   AIC_MODEL_FILES="config.json model.safetensors" sh scripts/get_model.sh torch-pointcloud/pointnet.modelnet40.jiawei-ren
#       (repos without a tokenizer: fetch exactly the listed files, no vocab.json / merges.txt / extras probe)
# Safe to run again after an interrupted download: a file counts as "have" only when its size equals the size the server
# reports; a shorter (truncated) file is resumed from where it stopped. A download goes to NAME.part until it is complete.
# HF_ENDPOINT (default https://huggingface.co) can point at a mirror.
set -e
cd "$(dirname "$0")/.."
REPO="${1:-HuggingFaceTB/SmolLM2-135M}"
BASE="${HF_ENDPOINT:-https://huggingface.co}"
DIR="models/$(basename "$REPO")"
mkdir -p "$DIR"

# size of the file on the server: the Content-Length of the LAST response of the redirect chain, and only when that
# response is a 200; empty when it cannot be told (offline, 404, odd server), in which case an existing file is trusted
remote_size() {
  curl -sIL --retry 3 "$1" 2>/dev/null | tr -d '\r' | awk '
    /^HTTP\// { status = $2; n = "" }
    tolower($1) == "content-length:" { n = $2 }
    END { if (status == 200 && n ~ /^[0-9]+$/ && n > 0) print n }'
}
local_size() { if [ -f "$1" ]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }

# fetch NAME required|optional. Downloads go to NAME.part and are renamed only when complete, so an interrupted download
# can never look like a finished file; a short NAME left by an older version of this script is continued, not trusted.
fetch() {
  name="$1"; kind="$2"
  out="$DIR/$name"; part="$out.part"; url="$BASE/$REPO/resolve/main/$name"
  want="$(remote_size "$url")"
  have="$(local_size "$out")"
  if [ "$have" -gt 0 ] && { [ -z "$want" ] || [ "$have" = "$want" ]; }; then echo "have $name"; return 0; fi
  if [ "$have" -gt 0 ] && [ "$have" -lt "$want" ] && [ ! -e "$part" ]; then mv "$out" "$part"; fi
  have_part="$(local_size "$part")"
  if [ -n "$want" ] && [ "$have_part" -gt "$want" ]; then rm -f "$part"; have_part=0; fi
  if [ -z "$want" ] || [ "$have_part" != "$want" ]; then
    if [ "$have_part" -gt 0 ]; then echo "resuming $name at $have_part of ${want:-?} bytes ..."; else echo "downloading $name ${want:+($want bytes)} ..."; fi
    if [ "$kind" = optional ]; then
      curl -fL --retry 3 -C - -o "$part" "$url" || { rm -f "$part"; echo "no $name in this repo (optional)"; return 0; }
    else
      curl -fL --retry 3 -C - -o "$part" "$url"
    fi
    have_part="$(local_size "$part")"
  fi
  if [ -n "$want" ] && [ "$have_part" != "$want" ]; then
    echo "error: $name is incomplete ($have_part of $want bytes): run this script again to resume" >&2
    exit 1
  fi
  mv "$part" "$out"
}

for f in ${AIC_MODEL_FILES:-config.json tokenizer.json model.safetensors}; do fetch "$f" required; done
if [ -z "${AIC_MODEL_FILES:-}" ]; then
  # BPE models (SmolLM2, Qwen) also need these two; Unigram / WordPiece models do not have them
  for f in vocab.json merges.txt; do fetch "$f" optional; done
  # Optional extras some models use (Whisper: generation_config.json carries the language / task tokens and the suppressed tokens;
  # added_tokens.json, tokenizer_config.json, special_tokens_map.json describe the special tokens). Skipped when the repo has none.
  for f in generation_config.json added_tokens.json tokenizer_config.json special_tokens_map.json; do fetch "$f" optional; done
fi
echo "model ready: $DIR"

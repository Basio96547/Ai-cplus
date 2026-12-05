#!/bin/sh
# Verifies aic_lora's tokenizer against Hugging Face's JavaScript tokenizer for a model folder (no Python packages needed).
#   Termux, once:  pkg install nodejs
#   sh scripts/check_tokenizer.sh models/Qwen2.5-0.5B          (byte-level BPE)
#   sh scripts/check_tokenizer.sh models/bert-base-uncased     (BERT WordPiece: tokenizer.json with a WordPiece model)
set -e
cd "$(dirname "$0")/.."
[ -n "$1" ] || { echo "usage: sh scripts/check_tokenizer.sh MODEL_DIR"; exit 1; }
command -v node >/dev/null || { echo "node is needed: in Termux run  pkg install nodejs"; exit 1; }
JS="${TMPDIR:-/tmp}/aic-js"
if [ ! -f "$JS/node_modules/@huggingface/tokenizers/dist/tokenizers.mjs" ]; then
  echo "installing @huggingface/tokenizers (once) ..."
  mkdir -p "$JS" && (cd "$JS" && { [ -f package.json ] || npm init -y >/dev/null 2>&1; } && npm install --no-audit --no-fund @huggingface/tokenizers@0.2.0 >/dev/null)
fi
AIC_TOKENIZERS_JS="$JS/node_modules/@huggingface/tokenizers/dist/tokenizers.mjs" exec node scripts/check_tokenizer.mjs "$1"

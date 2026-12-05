#!/bin/sh
# How well do a sentence-embedding model's vectors separate the classes of a labelled file, with no training at all?
#   sh scripts/eval_embed.sh MODEL_DIR DATA.tsv [DATA2.tsv ...] [--max-len N] [--knn K] [--prefix "query: "]
# DATA lines are label<TAB>text (the files in data/ work). Prints leave-one-out 1-NN / K-NN accuracy, speed (texts/s) and
# peak memory per file. Compare with scripts/eval_cls.sh (trained head on a causal LM) on the same file.
set -e
cd "$(dirname "$0")/.."
MODEL="$1"
[ -n "$MODEL" ] && [ -d "$MODEL" ] || { echo "usage: sh scripts/eval_embed.sh MODEL_DIR DATA.tsv [DATA2.tsv ...] [--max-len N] [--knn K] [--prefix P]"; exit 1; }
shift
FILES=""
while [ $# -gt 0 ]; do
  case "$1" in --*) break ;; *) FILES="$FILES $1"; shift ;; esac
done
[ -n "$FILES" ] || { echo "no data file given (e.g. data/ar_topic.tsv)"; exit 1; }
for f in $FILES; do
  echo "== $f"
  sh scripts/aic.sh embed-eval --model "$MODEL" --data "$f" "$@" 2>&1 | grep -E "^(examples|prefix|nearest|speed|peak|error)"
done

#!/bin/sh
# Fine-tunes a BERT-family encoder on the phone, all three tasks, and prints what it cost.
#
#   sh scripts/encoder_train_phone.sh                       intfloat/multilingual-e5-small, 5 runs (3 classifications, NER, embeddings)
#   sh scripts/encoder_train_phone.sh --steps 200 --only cls
#   sh scripts/encoder_train_phone.sh --subset all          full fine-tuning (see the memory numbers first: this is the heavy one)
#   sh scripts/encoder_train_phone.sh --lora-rank 8 --subset head     LoRA on query / value of every layer + the head, nothing else
#   sh scripts/encoder_train_phone.sh --model models/some-bert          another BERT-family folder you already have
#   sh scripts/encoder_train_phone.sh --demo                tiny random model, no download: checks the plumbing in a minute, numbers mean nothing
#
# Options: --steps N (100) --batch B (16) --seq S (64) --subset all|last|head|norm (last) --last-layers N (2) --lora-rank R (0)
#          --lr X (by subset) --only cls|ner|embed --cpu (CPU executor instead of OpenCL) --out DIR (encoder_runs) --repo HF_REPO
# Needs: curl (download), awk (data generation), a C++ compiler (scripts/aic.sh builds the tool). Uses only scripts/get_model.sh and
# scripts/aic.sh from this repository.
#
# What it runs, per task (a 10% held-out split is evaluated before and after):
#   cls    data/ar_topic.tsv, data/en_topic.tsv (4 topics), data/ar_sentiment.tsv (3 classes)
#   ner    a synthetic CoNLL file (names, cities, filler words from templates; English and Arabic)
#   embed  synthetic pairs: two different sentences of the same topic of data/en_topic.tsv / ar_topic.tsv (in-batch negatives)
# Memory, measured on a PC with random weights of the e5-small architecture, batch 16 x seq 128 (peak resident, whole process):
#   2 last layers 233 MB (CPU executor) / 336 MB (OpenCL), LoRA 519 / 653 MB, all layers 853 / 985 MB; the contrastive task runs
#   32 sequences per step: 348 / 458 MB (2 layers), 1451 / 1598 MB (all layers). Under 2 GB, but with little room on a phone, so
#   the default is the last 2 layers; --subset all is yours to try (lower --batch / --seq if the system kills the process).
#   The OpenCL numbers are from a CPU OpenCL runtime (PoCL here); Adreno was not measured, the first run on the phone tells.
# The word-embedding table (about 384 MB for e5-small) is never trained and never loaded whole: only the rows of the tokens in the
# data are read. There is no dropout in this engine, so the embedding task is the supervised one (pairs from the data).
# Behaviour with the real pretrained weights was NOT verified by the author (no network where this was written): the numbers this
# script prints on your phone are the first real ones. Sanity check: the "before" accuracy of a classification head is chance level
# and "after" should be clearly higher. If the loss hardly moves, raise --lr (every tensor and the new head share one learning rate,
# so a small default is a compromise: --subset head trains at 2e-3, LoRA / norm at 5e-4, last layers / all at 1e-4); if it jumps
# around or rises, lower it.
set -e
cd "$(dirname "$0")/.."

REPO="intfloat/multilingual-e5-small"
MODEL=""
STEPS=100
BATCH=16
SEQ=64
SUBSET="last"
LAST=2
RANK=0
LR=""
ONLY=""
CPU=""
DEMO=""
OUT="encoder_runs"
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --seq) SEQ="$2"; shift 2 ;;
    --subset) SUBSET="$2"; shift 2 ;;
    --last-layers) LAST="$2"; shift 2 ;;
    --lora-rank) RANK="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --cpu) CPU="--cpu"; shift ;;
    --demo) DEMO=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 1 ;;
  esac
done
case "$ONLY" in ""|cls|ner|embed) ;; *) echo "--only is cls, ner or embed"; exit 1 ;; esac
command -v awk >/dev/null 2>&1 || { echo "awk is needed to generate the synthetic data (Termux: pkg install gawk)"; exit 1; }

mkdir -p "$OUT/data"

# ---- the model ----------------------------------------------------------------------------------------------------------------------
if [ -n "$DEMO" ]; then
  MODEL="$OUT/demo_model"
  mkdir -p "$MODEL"
  cp tests/data/bert_tiny/config.json tests/data/bert_tiny/model.safetensors "$MODEL/"
  { printf '[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n'
    for c in a b c d e f g h i j k l m n o p q r s t u v w x y z; do echo "$c"; done
    for c in a b c d e f g h i j k l m n o p q r s t u v w x y z; do echo "##$c"; done
    printf 'play\n##ing\n##ed\nun\n##able\nhello\nworld\n'; } > "$MODEL/vocab.txt"
  echo "demo: tiny random WordPiece model in $MODEL (only Latin letters are in its vocabulary: Arabic text becomes [UNK], the numbers are meaningless)"
  SEQ=32; BATCH=8
elif [ -z "$MODEL" ]; then
  sh scripts/get_model.sh "$REPO"
  MODEL="models/$(basename "$REPO")"
fi
[ -f "$MODEL/model.safetensors" ] && [ -f "$MODEL/config.json" ] || { echo "$MODEL has no config.json / model.safetensors (a single-file checkpoint is required)"; exit 1; }
PREFIX=""
case "$MODEL" in *e5*) PREFIX="query: " ;; esac   # e5 models are trained with "query: " / "passage: " prefixes; both sides of a pair are queries here

# ---- synthetic data -----------------------------------------------------------------------------------------------------------------
# NER: sentences from templates; names / cities / filler are the tagged words. B-PER, B-LOC and O only (a single token per entity).
awk -v seed=11 'BEGIN { srand(seed);
  np = split("Omar Layla Sara Khalid Maria John Aisha Youssef Nora Peter Hana Tariq محمد فاطمة خالد نورة", per, " ");
  nl = split("Riyadh Cairo Paris London Dubai Amman Berlin Tunis الرياض القاهرة دبي عمان", loc, " ");
  nt = split("%P visited %L last week.|%P and %P1 moved to %L in spring.|The meeting with %P was held in %L.|%P said that %L will host the event.|Yesterday %P flew from %L to %L1.|وصل %P إلى %L صباح اليوم.|التقى %P بالوفد في %L.", tpl, "|");
  for (s = 0; s < 300; s++) {
    t = tpl[1 + int(rand() * nt)];
    n = split(t, w, " ");
    for (i = 1; i <= n; i++) {
      tok = w[i]; punct = "";
      if (tok ~ /[.,]$/) { punct = substr(tok, length(tok), 1); tok = substr(tok, 1, length(tok) - 1) }
      if (tok == "%P" || tok == "%P1") print per[1 + int(rand() * np)] "\tB-PER";
      else if (tok == "%L" || tok == "%L1") print loc[1 + int(rand() * nl)] "\tB-LOC";
      else print tok "\tO";
      if (punct != "") print punct "\tO";
    }
    print "";
  } }' > "$OUT/data/ner.tsv"

# Pairs: two different sentences of the same label (topic) of a labelled file; every sentence is an anchor once per pass, two passes.
make_pairs() {
  awk -F'\t' -v seed="$2" -v prefix="$PREFIX" 'BEGIN { srand(seed) }
    NF >= 2 && $1 != "" && $2 != "" { n[$1]++; txt[$1, n[$1]] = $2 }
    END { for (pass = 0; pass < 2; pass++) for (l in n) {
            m = n[l]; if (m < 2) continue;
            for (i = 1; i <= m; i++) idx[i] = i;
            for (i = m; i > 1; i--) { j = 1 + int(rand() * i); t = idx[i]; idx[i] = idx[j]; idx[j] = t }
            for (i = 1; i + 1 <= m; i += 2) print prefix txt[l, idx[i]] "\t" prefix txt[l, idx[i + 1]] } }' "$1"
}
{ make_pairs data/en_topic.tsv 3; make_pairs data/ar_topic.tsv 4; } > "$OUT/data/pairs.tsv"

# classification files get the e5 prefix too (a copy; the files in data/ stay untouched)
prefixed() {
  if [ -n "$PREFIX" ]; then awk -F'\t' -v OFS='\t' -v prefix="$PREFIX" 'NF >= 2 { $2 = prefix $2; print }' "$1"; else cat "$1"; fi
}
for f in ar_topic en_topic ar_sentiment; do prefixed "data/$f.tsv" > "$OUT/data/$f.tsv"; done
echo "data: $(wc -l < "$OUT/data/ner.tsv") NER lines, $(wc -l < "$OUT/data/pairs.tsv") pairs, classification files in $OUT/data/"

# ---- runs ---------------------------------------------------------------------------------------------------------------------------
COMMON="--model $MODEL --steps $STEPS --batch $BATCH --seq $SEQ --subset $SUBSET --last-layers $LAST --lora-rank $RANK --thermal auto $CPU"
[ -n "$LR" ] && COMMON="$COMMON --lr $LR"
TABLE="$OUT/summary.txt"
: > "$TABLE"

field() { echo "$1" | sed -n "s/.* $2=\([^ ]*\).*/\1/p"; }

# run NAME TASK DATA [extra flags]
run() {
  name="$1"; task="$2"; data="$3"; shift 3
  echo; echo "==== $name ($task on $data)"
  log="$OUT/$name.log"
  set +e
  sh scripts/aic.sh train-encoder $COMMON --task "$task" --data "$data" --out "$OUT/$name" "$@" 2>&1 | tee "$log"
  set -e
  line="$(grep '^RESULT ' "$log" | tail -1)"
  if [ -z "$line" ]; then echo "$name: FAILED (see $log)" | tee -a "$TABLE"; return 0; fi
  case "$task" in cls) m=accuracy ;; ner) m=f1 ;; embed) m=retrieval ;; esac
  printf '%-14s %-6s %-7s loss %s -> %s   %s %s -> %s   %s ms/step   peak %s MB   (%s train / %s held-out examples, %s trainable parameters)\n' \
    "$name" "$task" "$(field "$line" backend)" "$(field "$line" loss_before)" "$(field "$line" loss_after)" "$m" "$(field "$line" "${m}_before")" "$(field "$line" "${m}_after")" \
    "$(field "$line" ms_per_step)" "$(field "$line" peak_mb)" "$(field "$line" train_examples)" "$(field "$line" eval_examples)" "$(field "$line" trainable_params)" | tee -a "$TABLE"
}

want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

if want cls; then
  run ar_topic cls "$OUT/data/ar_topic.tsv"
  run en_topic cls "$OUT/data/en_topic.tsv"
  run ar_sentiment cls "$OUT/data/ar_sentiment.tsv"
fi
if want ner; then run ner_synthetic ner "$OUT/data/ner.tsv"; fi
if want embed; then run pairs_synthetic embed "$OUT/data/pairs.tsv"; fi

echo; echo "================ summary ($MODEL, subset $SUBSET$( [ "$SUBSET" = last ] && echo " ($LAST layers)" ), LoRA rank $RANK, batch $BATCH x seq $SEQ, $STEPS steps) ================"
cat "$TABLE"

# one prediction per trained result, to see the folders are usable
echo
if want cls && [ -d "$OUT/en_topic" ]; then
  sh scripts/aic.sh predict-encoder $CPU --model "$MODEL" --result "$OUT/en_topic" --text "${PREFIX}The central bank raised interest rates again this quarter." 2>&1 | grep -v '^device' || true
fi
if want ner && [ -d "$OUT/ner_synthetic" ]; then
  sh scripts/aic.sh predict-encoder $CPU --model "$MODEL" --result "$OUT/ner_synthetic" --text "Layla visited Cairo last week ." 2>&1 | grep -v '^device' || true
fi
echo
echo "Trained folders are in $OUT/<run>/ : encoder_delta.safetensors (only the changed encoder tensors), adapter_model.safetensors (LoRA, PEFT layout), head.safetensors, encoder_train.json."
echo "Use one for sentence embeddings:  sh scripts/aic.sh embed --model $MODEL --delta $OUT/pairs_synthetic --text \"...\""

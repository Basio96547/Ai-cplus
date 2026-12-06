#!/bin/sh
# ESM-2 protein language models / Nucleotide Transformer on the phone's GPU (or any OpenCL device): embed sequences, train a
# classification / regression head on the cached embeddings, predict, and score point mutations. One command, every step timed.
#
#   sh scripts/esm_phone.sh                          self test with a RANDOM tiny model and synthetic motif data: no download,
#                                                    proves the whole pipeline (GPU kernels, files, head training) on this device
#   sh scripts/esm_phone.sh --real                   REAL weights: downloads facebook/esm2_t6_8M_UR50D (config.json, vocab.txt, model.safetensors; 31 MB
#                                                    safetensors, file list checked on the hub) into models/, embeds a built-in FASTA of 7 proteins,
#                                                    prints the cosine similarity matrix, timing and peak MB, then trains a head on synthetic labels
#   sh scripts/esm_phone.sh --get facebook/esm2_t12_35M_UR50D     any hub repo with config.json, vocab.txt, model.safetensors (35M: 136 MB)
#   sh scripts/esm_phone.sh models/esm2_t12_35M_UR50D [--data FILE.tsv] [--task classify|regress] [--sequence SEQ] [--variants A12G,K45R]
#
# scripts/get_model.sh is NOT used: it insists on a tokenizer.json, which the ESM-2 repos do not have (they ship vocab.txt), so this script
# fetches the three files itself with curl. Model folders are Hugging Face ESM / Nucleotide Transformer folders (config.json, model.safetensors, vocab.txt). The 35M and 8M ESM-2
# models fit a phone easily (35M: about 140 MB of weights). A download that was cut off is continued by running the same command again
# (the size is compared with the hub's, a partial file is never taken for a finished one; scripts/esm_fetch.sh). A Hugging Face repo that only has
# pytorch_model.bin - the four Nucleotide Transformer v1 repos (InstaDeepAI/nucleotide-transformer-500m-human-ref, -500m-1000g, -2.5b-1000g,
# -2.5b-multi-species: hub file lists checked, no safetensors in any) are like that - must be converted to model.safetensors on a computer with torch first:
#   python -c "from transformers import EsmForMaskedLM, AutoTokenizer; r='InstaDeepAI/nucleotide-transformer-500m-human-ref'; d='models/nt500m';
#              EsmForMaskedLM.from_pretrained(r).save_pretrained(d, safe_serialization=True); AutoTokenizer.from_pretrained(r).save_pretrained(d)"
# and the folder copied to the phone; the engine then follows its tokenizer_config.json (the Nucleotide Transformer v1 tokenizer adds no <eos>).
# DATA is "label<TAB>sequence" lines (classification labels are any words, regression labels numbers); the default is synthetic.
# Extra checks on a device:  sh scripts/run_gpu_tests.sh test_esm_gpu     (rope / encoder vs transformers fixtures, real-size 8 x 512 forward)
set -e
cd "$(dirname "$0")/.."
. scripts/esm_fetch.sh
MODEL=""; DATA=""; TASK="classify"; SEQ=""; VARIANTS=""; GET=""; EXTRA=""; FASTA=""
while [ $# -gt 0 ]; do
  case "$1" in
    --get) GET="$2"; shift 2 ;;
    --real) GET="facebook/esm2_t6_8M_UR50D"; shift ;;
    --fasta) FASTA="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --task) TASK="$2"; shift 2 ;;
    --sequence) SEQ="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
    --long|--pool|--max-tokens|--rows|--gpu-share) EXTRA="$EXTRA $1 $2"; shift 2 ;;
    --cpu|--normalize) EXTRA="$EXTRA $1"; shift ;;
    -h|--help) sed -n '2,/^set -e/p' "$0" | sed '$d'; exit 0 ;;
    --*) echo "unknown option $1 (see: sh scripts/esm_phone.sh --help)"; exit 1 ;;
    *) MODEL="$1"; shift ;;
  esac
done
WORK="${TMPDIR:-/tmp}/esm_phone"
mkdir -p "$WORK"
# step PATTERN COMMAND...: runs the command quietly, prints the lines matching PATTERN, or everything it printed if it failed
step() {
  pat="$1"; shift
  if "$@" > "$WORK/last.log" 2>&1; then grep -E "$pat" "$WORK/last.log" || true; else cat "$WORK/last.log"; echo "FAILED: $*"; exit 1; fi
}

if [ -n "$GET" ]; then
  MODEL="models/$(basename "$GET")"
  mkdir -p "$MODEL"
  for f in config.json vocab.txt model.safetensors; do
    rc=0
    esm_fetch "$GET" "$f" "$MODEL/$f" || rc=$?
    [ "$rc" -eq 0 ] && continue
    if [ "$rc" -eq 2 ]; then echo "$GET has no $f (a repo with only pytorch_model.bin must be converted, see the header of this script)"
    else echo "the download of $f failed or was cut off: run the same command again, it continues where it stopped (a partial file is kept)"; fi
    exit 1
  done
  # the tokenizer settings decide whether rows end with <eos> (Nucleotide Transformer v1: no); the ESM-2 repos have special_tokens_map.json only
  for f in tokenizer_config.json special_tokens_map.json; do
    rc=0
    esm_fetch "$GET" "$f" "$MODEL/$f" || rc=$?
    [ "$rc" -eq 0 ] || [ "$rc" -eq 2 ] || { echo "the download of $f failed: run the same command again"; exit 1; }
  done
  echo "model ready: $MODEL"
fi

SELF_TEST=0
if [ -z "$MODEL" ]; then
  SELF_TEST=1
  MODEL="$WORK/tiny_model"
  echo "== random tiny model (self test: the numbers show the pipeline works, not that the model knows biology)"
  sh scripts/aic.sh esm-make-tiny --out "$MODEL" --hidden 64 --layers 2 --heads 4
fi
[ -f "$MODEL/config.json" ] || { echo "$MODEL is not a model folder (no config.json)"; exit 1; }

if [ -z "$DATA" ]; then
  DATA="$WORK/data.tsv"
  echo "== synthetic data ($TASK)"
  sh scripts/aic.sh esm-make-data --out "$DATA" --n 200 --len 60 --task "$TASK"
fi

if [ -z "$FASTA" ]; then
  FASTA="$WORK/builtin.fasta"
  # Illustrative sequences typed from memory (not checked against UniProt): the point is the pattern of the matrix, not the exact residues.
  cat > "$FASTA" <<'EOF_FASTA'
>ubiquitin
MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
>ubiquitin_K48R
MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGRQLEDGRTLSDYNIQKESTLHLVLRLRGG
>ubiquitin_scrambled
TAKVQNMVEFIYLLLKTNSEQIGIEIKDDQDLEGTGRQPTDIDKVQRLPRQLHPGFKIKELKTTVASLGILGTESR
>lysozyme_hen
KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL
>GFP
MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK
>insulin_B
FVNQHLCGSHLVEALYLVCGERGFFYTPKT
>insulin_A
GIVEQCCTSICSLYQLENYCN
EOF_FASTA
fi
echo; echo "== 0. embed $(grep -c '^>' "$FASTA") proteins ($FASTA) and print their cosine similarity (a point mutant should stay near 1; a trained model should put the scrambled copy further away, a random one does not)"
step "^(model|device|[0-9]+ sequences|note|warning|cosine|[ 0-9]+ )" sh scripts/aic.sh esm-embed --model "$MODEL" --input "$FASTA" --similarity $EXTRA

echo; echo "== 1. embed (mean over residues) -> $WORK/embeddings.safetensors"
step "^(model|device|[0-9]+ sequences|note|wrote|warning)" sh scripts/aic.sh esm-embed --model "$MODEL" --input "$DATA" --out "$WORK/embeddings.safetensors" $EXTRA

echo; echo "== 2. train a $TASK head on the embeddings (cached for the next run) -> $WORK/head.safetensors"
step "^(classes|using cached|cached|trained|train |note|wrote|warning|[0-9]+ sequences)" sh scripts/aic.sh esm-train-head --model "$MODEL" --data "$DATA" --task "$TASK" --cache "$WORK/cache.safetensors" --out "$WORK/head.safetensors" $EXTRA

echo; echo "== 3. predict the first 5 sequences with the saved head"
cut -f2 "$DATA" | head -5 > "$WORK/first5.txt"
step "^(seq|warning)" sh scripts/aic.sh esm-predict --model "$MODEL" --head "$WORK/head.safetensors" --input "$WORK/first5.txt" $EXTRA

echo; echo "== 4. variant effect (masked marginals; positive = the model prefers the mutant)"
[ -n "$SEQ" ] || SEQ="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"
[ -n "$VARIANTS" ] || VARIANTS="K2A,T3S,Y5F,A4G:K8R"
if sh scripts/aic.sh esm-score --model "$MODEL" --sequence "$SEQ" --variants "$VARIANTS" $EXTRA > "$WORK/score.log" 2>&1; then grep -vE "^(model|device):" "$WORK/score.log"; else cat "$WORK/score.log"; echo "(variant scoring failed: a checkpoint without a masked-LM head cannot score variants, and every variant must match the sequence)"; fi

echo
if [ "$SELF_TEST" = 1 ]; then echo "ESM self test finished: embeddings, head training, prediction and scoring ran on this device."; else echo "done. Files: $WORK"; fi

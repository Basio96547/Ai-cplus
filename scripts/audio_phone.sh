#!/bin/sh
# Audio classification networks on a phone (Termux, Snapdragon / Adreno via OpenCL), no recordings and no downloads needed:
# writes synthetic WAV data sets, trains the three network families on the device and prints accuracy / EER, ms per step and
# peak memory of each run.
#
#   sh scripts/audio_phone.sh            # kws, tagging and speaker (a few minutes)
#   sh scripts/audio_phone.sh kws        # MatchboxNet-3x1x64 (kws40 features, 1 s): 6 synthetic sound classes, held-out accuracy
#   sh scripts/audio_phone.sh tagging    # PANNs CNN6 (panns64 features): multi-label mixtures of sounds, held-out mAP
#   sh scripts/audio_phone.sh speaker    # ECAPA-TDNN (80-mel fbank): synthetic speakers, accuracy and EER on UNSEEN speakers
#
# Environment (all optional):
#   AUDIO_DEVICE=gpu|cpu|auto   gpu (default) = OpenCL, cpu = the reference executor, auto = GPU when there is one
#   AUDIO_DIR=DIR               working folder for the WAVs, logs and trained models (default $TMPDIR/aic_audio_phone)
#   AUDIO_EPOCHS=N              epochs per run (defaults: kws 15, tagging 12, speaker 15); AUDIO_QUICK=1 = 4 epochs, smaller sets
#   AUDIO_SEED=N                data and training seed (default 1); every run is deterministic for a seed
#   AUDIO_GPU_SHARE=F           fraction of the GPU time to use (0.2 .. 1, default 1 = full speed; 0.75 keeps the screen smooth)
#
# Trained models land in $AUDIO_DIR/<name>_model; try them with
#   sh scripts/aic.sh predict-audio --model $AUDIO_DIR/kws_model --wav $AUDIO_DIR/kws/wav/test/000000.wav
#   sh scripts/aic.sh embed-audio --model $AUDIO_DIR/speaker_model --trials $AUDIO_DIR/speaker/trials.tsv
# The synthetic sounds are tones, chirps, noise bursts and harmonic "voices": they exercise the whole pipeline and have a known
# answer, but say nothing about accuracy on real recordings. Pretrained checkpoints (NeMo / SpeechBrain / PANNs) are not in the
# Hugging Face folder layout scripts/get_model.sh downloads: convert them first (see scripts/audio_convert.py), then
#   sh scripts/aic.sh embed-audio --weights ecapa.safetensors --arch ecapa --width 512 --wav a.wav --list files.txt
# It only calls scripts/aic.sh.
cd "$(dirname "$0")/.." || exit 1
WHAT="${1:-all}"
DEVICE="${AUDIO_DEVICE:-gpu}"
SEED="${AUDIO_SEED:-1}"
SHARE="${AUDIO_GPU_SHARE:-1}"
BASE="${TMPDIR:-/tmp}"
DIR="${AUDIO_DIR:-$BASE/aic_audio_phone}"
QUICK="${AUDIO_QUICK:-0}"
mkdir -p "$DIR" || { echo "cannot create $DIR"; exit 1; }

case "$WHAT" in all|kws|tagging|speaker) ;; *) echo "usage: sh scripts/audio_phone.sh [all|kws|tagging|speaker]"; exit 1 ;; esac
case "$DEVICE" in gpu|cpu|auto) ;; *) echo "AUDIO_DEVICE must be gpu, cpu or auto"; exit 1 ;; esac

# key=value of the last "result:" line of a log
field() { sed -n "s/.* $2=\([^ ]*\).*/\1/p" "$1" | tail -n 1; }

# run NAME ARGS...: runs scripts/aic.sh, keeps the whole output in $DIR/NAME.log, stops on failure
run() {
  name="$1"; shift
  sh scripts/aic.sh "$@" > "$DIR/$name.log" 2>&1
  code=$?
  if [ "$code" -ne 0 ]; then
    tail -n 15 "$DIR/$name.log"
    if [ "$code" -eq 2 ]; then echo "no OpenCL device could be opened: try AUDIO_DEVICE=cpu"; fi
    echo "$name failed (exit code $code); full log: $DIR/$name.log"
    exit "$code"
  fi
}

SUMMARY=""
add_summary() { SUMMARY="$SUMMARY
$1"; }

epochs() { if [ -n "$AUDIO_EPOCHS" ]; then echo "$AUDIO_EPOCHS"; elif [ "$QUICK" = 1 ]; then echo 4; else echo "$1"; fi; }
per() { if [ "$QUICK" = 1 ]; then echo "$2"; else echo "$1"; fi; }

do_kws() {
  echo "== kws: MatchboxNet-3x1x64 on 6 synthetic sound classes (kws40 features, 1 s clips)"
  run kws_data make-synthetic-audio --out "$DIR/kws" --kind events --classes 6 --per-class "$(per 60 20)" --test-per-class 12 --seconds 1 --seed "$SEED"
  run kws_train train-audio --device "$DEVICE" --gpu-share "$SHARE" --data "$DIR/kws/train.tsv" --val "$DIR/kws/test.tsv" --out "$DIR/kws_model" \
      --arch matchboxnet --width 64 --blocks 3 --repeat 1 --epochs "$(epochs 15)" --batch 32 --lr 0.01 --seed "$SEED"
  grep "^backend:\|^result:" "$DIR/kws_train.log"
  add_summary "kws      MatchboxNet-3x1x64  held-out accuracy $(field "$DIR/kws_train.log" val_accuracy)   $(field "$DIR/kws_train.log" ms_per_step) ms/step   peak $(field "$DIR/kws_train.log" peak_mb) MB"
  run kws_predict predict-audio --device "$DEVICE" --gpu-share "$SHARE" --model "$DIR/kws_model" --wav "$DIR/kws/wav/test/000000.wav" --top 3
  grep "wav:" "$DIR/kws_predict.log"
}

do_tagging() {
  echo "== tagging: PANNs CNN6 on mixtures of synthetic sounds (panns64 features, 32 kHz, 1 s clips, multi-label)"
  run tag_data make-synthetic-audio --out "$DIR/tagging" --kind multilabel --classes 6 --per-class "$(per 40 16)" --test-per-class 10 --seconds 1 --sr 32000 --seed "$SEED"
  run tag_train train-audio --device "$DEVICE" --gpu-share "$SHARE" --data "$DIR/tagging/train.tsv" --val "$DIR/tagging/test.tsv" --out "$DIR/tagging_model" \
      --arch cnn6 --multilabel 1 --seconds 1 --width 16 --epochs "$(epochs 12)" --batch 16 --lr 0.005 --seed "$SEED"
  grep "^backend:\|^result:" "$DIR/tag_train.log"
  add_summary "tagging  PANNs CNN6 (w=16)    held-out mAP      $(field "$DIR/tag_train.log" val_map)   $(field "$DIR/tag_train.log" ms_per_step) ms/step   peak $(field "$DIR/tag_train.log" peak_mb) MB"
}

do_speaker() {
  echo "== speaker: ECAPA-TDNN (C=64) on 16 synthetic speakers, EER on trials of 12 unseen speakers (80-mel fbank, 1.5 s clips)"
  run spk_data make-synthetic-audio --out "$DIR/speaker" --kind speakers --classes 16 --per-class "$(per 24 10)" --test-per-class 6 --seconds 1.5 --eval-speakers 12 --eval-utterances 5 --trials 600 --seed "$SEED"
  run spk_train train-audio --device "$DEVICE" --gpu-share "$SHARE" --data "$DIR/speaker/train.tsv" --val "$DIR/speaker/test.tsv" --out "$DIR/speaker_model" \
      --arch ecapa --width 64 --embedding 64 --seconds 1.5 --epochs "$(epochs 15)" --batch 16 --lr 0.01 --seed "$SEED" --trials "$DIR/speaker/trials.tsv"
  grep "^backend:\|^trials \|^result:" "$DIR/spk_train.log"
  add_summary "speaker  ECAPA-TDNN (C=64)    closed-set accuracy $(field "$DIR/spk_train.log" val_accuracy), unseen-speaker EER $(field "$DIR/spk_train.log" trials_eer)   $(field "$DIR/spk_train.log" ms_per_step) ms/step   peak $(field "$DIR/spk_train.log" peak_mb) MB"
  run spk_embed embed-audio --device "$DEVICE" --gpu-share "$SHARE" --model "$DIR/speaker_model" --trials "$DIR/speaker/trials.tsv"
  grep "^EER" "$DIR/spk_embed.log"
}

case "$WHAT" in
  kws) do_kws ;;
  tagging) do_tagging ;;
  speaker) do_speaker ;;
  all) do_kws; do_tagging; do_speaker ;;
esac
echo
echo "== summary (device: $DEVICE, seed $SEED; EER / accuracy / mAP as fractions)"
echo "$SUMMARY" | sed '/^$/d'
echo "logs and models: $DIR"

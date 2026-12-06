#!/bin/sh
# Audio classification networks on a phone (Termux, Snapdragon / Adreno via OpenCL), no recordings and no downloads needed:
# writes synthetic WAV data sets, trains the three network families on the device and prints accuracy / EER, ms per step and
# peak memory of each run.
#
#   sh scripts/audio_phone.sh            # kws, tagging and speaker (a few minutes)
#   sh scripts/audio_phone.sh kws        # MatchboxNet-3x1x64 (kws40 features, 1 s): 6 synthetic sound classes, held-out accuracy
#   sh scripts/audio_phone.sh tagging    # PANNs CNN6 (panns64 features): multi-label mixtures of sounds, held-out mAP
#   sh scripts/audio_phone.sh speaker    # ECAPA-TDNN (80-mel fbank): synthetic speakers, accuracy and EER on UNSEEN speakers
#   sh scripts/audio_phone.sh real       # REAL pretrained SpeechBrain ECAPA-TDNN on your own WAV files (see "Real weights" below)
#
# Environment (all optional):
#   AUDIO_DEVICE=gpu|cpu|auto   gpu (default) = OpenCL, cpu = the reference executor, auto = GPU when there is one
#   AUDIO_DIR=DIR               working folder for the WAVs, logs and trained models (default $TMPDIR/aic_audio_phone)
#   AUDIO_EPOCHS=N              epochs per run (defaults: kws 15, tagging 12, speaker 15); AUDIO_QUICK=1 = 4 epochs, smaller sets
#   AUDIO_SEED=N                data and training seed (default 1); every run is deterministic for a seed
#   AUDIO_GPU_SHARE=F           fraction of the GPU time to use (0.2 .. 1, default 1 = full speed; 0.75 keeps the screen smooth)
#
# Real weights ("real"; AUDIO_WAVS="a.wav b.wav c.wav" 16-bit PCM / float WAVs of your own recordings, at least two):
#   The speaker model of the hub repo speechbrain/spkrec-ecapa-voxceleb (ECAPA-TDNN C=1024, 192-d embeddings) ships its weights
#   as embedding_model.ckpt, a PyTorch pickle, NOT as safetensors (I believe the file name is right but did not check it: the hub
#   is not reachable from where this was written). The script downloads it with curl when it is there; turning the pickle into
#   safetensors needs python3 with torch and safetensors (scripts/audio_convert.py, on the phone only if you have those). Without
#   them convert it once on a PC and put the result at $AUDIO_ECAPA_WEIGHTS (default $AUDIO_DIR/ecapa_voxceleb.safetensors).
#   Printed: the cosine matrix of your recordings (same speaker: high, different speakers: low), plus the EER when AUDIO_TRIALS
#   names a VoxCeleb-style trial list ("1|0 enrol.wav test.wav" per line). Behaviour with real pretrained weights was NOT checked
#   when this was written (no hub access): the loader names the first tensor that does not fit if the checkpoint differs.
#
# Trained models land in $AUDIO_DIR/<name>_model; try them with
#   sh scripts/aic.sh predict-audio --model $AUDIO_DIR/kws_model --wav $AUDIO_DIR/kws/wav/test/000000.wav
#   sh scripts/aic.sh embed-audio --model $AUDIO_DIR/speaker_model --trials $AUDIO_DIR/speaker/trials.tsv
# The synthetic sounds are tones, chirps, noise bursts and harmonic "voices": they exercise the whole pipeline and have a known
# answer, but say nothing about accuracy on real recordings. Pretrained checkpoints (NeMo / SpeechBrain / PANNs) are not in the
# Hugging Face folder layout scripts/get_model.sh downloads: convert them first (see scripts/audio_convert.py), then
#   sh scripts/aic.sh embed-audio --weights ecapa.safetensors --arch ecapa --width 512 --wav a.wav --list files.txt
# It only calls scripts/aic.sh.
START="$PWD"  # relative AUDIO_WAVS / AUDIO_TRIALS paths are relative to where the script was started
cd "$(dirname "$0")/.." || exit 1
WHAT="${1:-all}"
DEVICE="${AUDIO_DEVICE:-gpu}"
SEED="${AUDIO_SEED:-1}"
SHARE="${AUDIO_GPU_SHARE:-1}"
BASE="${TMPDIR:-/tmp}"
DIR="${AUDIO_DIR:-$BASE/aic_audio_phone}"
QUICK="${AUDIO_QUICK:-0}"
mkdir -p "$DIR" || { echo "cannot create $DIR"; exit 1; }

case "$WHAT" in all|kws|tagging|speaker|real) ;; *) echo "usage: sh scripts/audio_phone.sh [all|kws|tagging|speaker|real]"; exit 1 ;; esac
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
  add_summary "kws      MatchboxNet-3x1x64  held-out accuracy $(field "$DIR/kws_train.log" val_accuracy)   $(field "$DIR/kws_train.log" ms_per_step) ms/step ($(field "$DIR/kws_train.log" compute_ms_per_step) compute)   peak $(field "$DIR/kws_train.log" peak_mb) MB"
  run kws_predict predict-audio --device "$DEVICE" --gpu-share "$SHARE" --model "$DIR/kws_model" --wav "$DIR/kws/wav/test/000000.wav" --top 3
  grep "wav:" "$DIR/kws_predict.log"
}

do_tagging() {
  echo "== tagging: PANNs CNN6 on mixtures of synthetic sounds (panns64 features, 32 kHz, 1 s clips, multi-label)"
  run tag_data make-synthetic-audio --out "$DIR/tagging" --kind multilabel --classes 6 --per-class "$(per 40 16)" --test-per-class 10 --seconds 1 --sr 32000 --seed "$SEED"
  run tag_train train-audio --device "$DEVICE" --gpu-share "$SHARE" --data "$DIR/tagging/train.tsv" --val "$DIR/tagging/test.tsv" --out "$DIR/tagging_model" \
      --arch cnn6 --multilabel 1 --seconds 1 --width 16 --epochs "$(epochs 12)" --batch 16 --lr 0.005 --seed "$SEED"
  grep "^backend:\|^result:" "$DIR/tag_train.log"
  add_summary "tagging  PANNs CNN6 (w=16)    held-out mAP      $(field "$DIR/tag_train.log" val_map)   $(field "$DIR/tag_train.log" ms_per_step) ms/step ($(field "$DIR/tag_train.log" compute_ms_per_step) compute)   peak $(field "$DIR/tag_train.log" peak_mb) MB"
}

do_speaker() {
  echo "== speaker: ECAPA-TDNN (C=64) on 16 synthetic speakers, EER on trials of 12 unseen speakers (80-mel fbank, 1.5 s clips)"
  run spk_data make-synthetic-audio --out "$DIR/speaker" --kind speakers --classes 16 --per-class "$(per 24 10)" --test-per-class 6 --seconds 1.5 --eval-speakers 12 --eval-utterances 5 --trials 600 --seed "$SEED"
  run spk_train train-audio --device "$DEVICE" --gpu-share "$SHARE" --data "$DIR/speaker/train.tsv" --val "$DIR/speaker/test.tsv" --out "$DIR/speaker_model" \
      --arch ecapa --width 64 --embedding 64 --seconds 1.5 --epochs "$(epochs 15)" --batch 16 --lr 0.01 --seed "$SEED" --trials "$DIR/speaker/trials.tsv"
  grep "^backend:\|^trials \|^result:" "$DIR/spk_train.log"
  add_summary "speaker  ECAPA-TDNN (C=64)    closed-set accuracy $(field "$DIR/spk_train.log" val_accuracy), unseen-speaker EER $(field "$DIR/spk_train.log" trials_eer)   $(field "$DIR/spk_train.log" ms_per_step) ms/step ($(field "$DIR/spk_train.log" compute_ms_per_step) compute)   peak $(field "$DIR/spk_train.log" peak_mb) MB"
  run spk_embed embed-audio --device "$DEVICE" --gpu-share "$SHARE" --model "$DIR/speaker_model" --trials "$DIR/speaker/trials.tsv"
  grep "^EER" "$DIR/spk_embed.log"
}

do_real() {
  W="${AUDIO_ECAPA_WEIGHTS:-$DIR/ecapa_voxceleb.safetensors}"
  echo "== real: SpeechBrain ECAPA-TDNN (C=1024, 192-d) on $W"
  if [ ! -s "$W" ]; then
    CKPT="$DIR/ecapa_embedding_model.ckpt"
    if [ ! -s "$CKPT" ]; then
      echo "downloading speechbrain/spkrec-ecapa-voxceleb embedding_model.ckpt (about 80 MB) ..."
      curl -fL --retry 3 -C - -o "$CKPT" "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/main/embedding_model.ckpt" || { rm -f "$CKPT"; echo "download failed: put your own converted weights at $W (AUDIO_ECAPA_WEIGHTS=FILE)"; exit 1; }
    fi
    if command -v python3 >/dev/null 2>&1 && python3 -c "import torch, safetensors" >/dev/null 2>&1; then
      python3 scripts/audio_convert.py "$CKPT" "$W" || exit 1
    else
      echo "converting the pickle needs python3 with torch + safetensors. On a PC:  python scripts/audio_convert.py $CKPT ecapa_voxceleb.safetensors"
      echo "then copy the result to $W and run this again."
      exit 1
    fi
  fi
  if [ -z "$AUDIO_WAVS" ] && [ -z "$AUDIO_TRIALS" ]; then
    echo "give at least two of your own recordings:  AUDIO_WAVS=\"a.wav b.wav c.wav\" sh scripts/audio_phone.sh real   (or AUDIO_TRIALS=trials.txt)"
    exit 1
  fi
  LIST="$DIR/real_files.txt"
  : > "$LIST"
  for f in $AUDIO_WAVS; do case "$f" in /*) echo "$f" >> "$LIST" ;; *) echo "$START/$f" >> "$LIST" ;; esac; done
  if [ -n "$AUDIO_TRIALS" ]; then
    case "$AUDIO_TRIALS" in /*) T="$AUDIO_TRIALS" ;; *) T="$START/$AUDIO_TRIALS" ;; esac
    run real_embed embed-audio --device "$DEVICE" --gpu-share "$SHARE" --weights "$W" --arch ecapa --width 1024 --embedding 192 --trials "$T"
    grep "^backend:\|^trials \|^EER" "$DIR/real_embed.log"
    add_summary "real     ECAPA-TDNN (SpeechBrain weights) $(grep '^EER' "$DIR/real_embed.log")"
  else
    run real_embed embed-audio --device "$DEVICE" --gpu-share "$SHARE" --weights "$W" --arch ecapa --width 1024 --embedding 192 --list "$LIST"
    grep -v "^$" "$DIR/real_embed.log"
    add_summary "real     ECAPA-TDNN (SpeechBrain weights) $(grep -c ': dim' "$DIR/real_embed.log") embeddings, see the cosine matrix above"
  fi
}

case "$WHAT" in
  real) do_real ;;
  kws) do_kws ;;
  tagging) do_tagging ;;
  speaker) do_speaker ;;
  all) do_kws; do_tagging; do_speaker ;;
esac
echo
echo "== summary (device: $DEVICE, seed $SEED; EER / accuracy / mAP as fractions)"
echo "$SUMMARY" | sed '/^$/d'
echo "logs and models: $DIR"

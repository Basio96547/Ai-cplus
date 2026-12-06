#!/bin/sh
# Speech recognition with Whisper on the phone's GPU (Termux + OpenCL), end to end: downloads the model, transcribes a WAV
# (or a synthetic tone when you give none), and prints the text, the encoder time, the time per generated token and the peak memory.
#
#   sh scripts/whisper_phone.sh                          openai/whisper-tiny on an 8 s synthetic tone (a smoke test: it is not speech,
#                                                         so the text is empty or nonsense; the timings are the point)
#   sh scripts/whisper_phone.sh recording.wav            transcribe your recording (language detected on the first 30 s)
#   sh scripts/whisper_phone.sh recording.wav --language ar            force a language (code or name); --task translate -> English
#   MODEL=openai/whisper-base sh scripts/whisper_phone.sh recording.wav     base / small / their .en versions work the same way
#   TONE_S=30 sh scripts/whisper_phone.sh                 length of the synthetic tone in seconds
# Any further option goes to `aic_lora transcribe` (--max-new N, --device cpu, --json FILE, --gpu-share F ...); like with aic.sh, a relative
# path in those options is relative to the repository root.
#
# Input: a WAV file (PCM 8 / 16 / 24 / 32 bit, float, A-law / mu-law; any rate, any channel count: it is mixed down and resampled to
# 16 kHz). Audio longer than 30 s is cut into consecutive 30 s windows that are decoded one after the other with NO overlap, so a word
# on a boundary can be cut in two; there are no timestamps. For another format convert first, e.g. (pkg install ffmpeg)
#   ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav
# Recording on the phone is not wired in here: I have not verified on a device what termux-microphone-record writes (as far as I
# know it produces compressed audio, not WAV), so no recording command is documented.
#
# Only scripts/get_model.sh and scripts/aic.sh are used (aic.sh builds the tool on first use, which takes a few minutes).
set -e
MODEL="${MODEL:-openai/whisper-tiny}"
WAV=""
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
  WAV="$1"; shift
  if [ ! -f "$WAV" ]; then echo "no such file: $WAV" >&2; exit 1; fi
  case "$WAV" in /*) ;; *) WAV="$PWD/$WAV" ;; esac   # the tools below run from the repository root
fi
cd "$(dirname "$0")/.."

sh scripts/get_model.sh "$MODEL"
DIR="models/$(basename "$MODEL")"

OUT="${TMPDIR:-/tmp}/whisper_phone.$$.txt"
trap 'rm -f "$OUT"' EXIT
code=0
if [ -n "$WAV" ]; then
  sh scripts/aic.sh transcribe --model "$DIR" --wav "$WAV" "$@" > "$OUT" || code=$?
else
  echo "no WAV given: using a synthetic ${TONE_S:-8} s tone (not speech)"
  sh scripts/aic.sh transcribe --model "$DIR" --tone "${TONE_S:-8}" "$@" > "$OUT" || code=$?
fi
cat "$OUT"
[ "$code" -eq 0 ] || exit "$code"

TEXT=$(sed -n '/^transcript:$/,/^windows:/p' "$OUT" | sed '1d;$d')
ENC=$(sed -n 's/^encoder: \(.*\) ms per window.*/\1/p' "$OUT")
STEP=$(sed -n 's/^decode: \([0-9.]*\) ms per step.*/\1/p' "$OUT")
PEAK=$(sed -n 's/^peak memory: \([0-9]*\) MB.*/\1/p' "$OUT")
echo
echo "================ summary ($MODEL) ================"
echo "text:             $TEXT"
echo "encoder:          $ENC ms per 30 s window"
echo "decoder:          $STEP ms per generated token"
echo "peak memory:      $PEAK MB"

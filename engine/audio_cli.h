#pragma once
// Command-line front end of the audio classifiers (tools/aic_lora.cpp forwards four commands here):
//
//   make-synthetic-audio --out DIR [--kind events|multilabel|speakers] [--classes N] [--per-class N] [--test-per-class N]
//                        [--seconds S] [--sr HZ] [--seed N] [--noise X] [--eval-speakers N] [--eval-utterances N] [--trials N]
//       writes DIR/train.tsv, DIR/test.tsv (path<TAB>label), DIR/wav/..., and for speakers DIR/trials.tsv
//   train-audio --data FILE.tsv [--val FILE.tsv | --val-fraction F] [--out DIR] [--arch matchboxnet|ecapa|cnn6|mobilenet]
//                        [--features kws40|fbank80|panns64|whisper80] [--seconds S] [--pad zero|wrap] [--multilabel 1]
//                        [--width C] [--mobile-width F] [--blocks B] [--repeat R] [--embedding N] [--cosine-head 1] [--final-bn 1]
//                        [--epochs N] [--steps N] [--batch B] [--lr X] [--wd X] [--warmup F] [--clip G] [--bn-momentum M]
//                        [--freeze-bn 1] [--specaugment 0|1] [--time-masks N] [--freq-masks N] [--time-frac F] [--freq-frac F]
//                        [--mixup ALPHA] [--seed N] [--log N] [--eval-every N] [--cache-mb N] [--threads N]
//                        [--init DIR | --init-weights FILE.safetensors] [--trials FILE]
//   predict-audio --model DIR (--wav FILE | --list FILE) [--top K] [--batch B]
//   embed-audio   (--model DIR | --weights FILE.safetensors --arch ecapa [--width C] ...) (--wav FILE | --list FILE | --trials FILE)
//                        [--normalize 1] [--windows N] [--out FILE.json]
//       with --trials: cosine scores, EER and minDCF of a VoxCeleb-style list ("1|0 enrol test")
//   (all)         [--device gpu|cpu|auto]  gpu (default) uses OpenCL and exits with code 2 without a device; auto falls back to the CPU
//                 [--gpu-share F] [--slice-ms MS]   graphics-friendly pacing, as for the other GPU commands
//
// Unknown options are an error (a misspelt flag must not silently run with defaults).
#include <functional>
#include <map>
#include <string>

#include "engine/audio_train.h"

namespace aic::engine {

using AudioGpuOpener = std::function<AudioBackend(double gpu_share, double slice_ms)>;  // throws std::runtime_error without a device

// Runs `mode` when it is one of the four commands above and returns true with the process exit code in *exit_code (0 = success, 2 = no
// OpenCL device, errors are thrown as std::runtime_error with a readable message). Returns false for any other mode.
// `open_gpu` provides the OpenCL backend (open_gpu_audio_backend); without one only --device cpu works.
bool audio_cli(const std::string& mode, const std::map<std::string, std::string>& args, int* exit_code, const AudioGpuOpener& open_gpu = {});

}  // namespace aic::engine

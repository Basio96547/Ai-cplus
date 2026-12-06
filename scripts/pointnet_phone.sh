#!/bin/sh
# PointNet (3D point clouds) on the phone, end to end, no Python and no dataset download:
#   1. writes synthetic point clouds (spheres, cubes, cylinders, cones, tori; or pedestal objects with 4 parts for segmentation)
#   2. trains PointNet on the OpenCL device (CPU reference executor when there is none) and evaluates on held-out clouds
#   3. prints held-out accuracy (or point accuracy + mean IoU), ms per training step and peak memory in MB
#   4. predicts a few clouds with the saved model (one file each in the .xyz, .npy, .ply and .off formats)
# Plain sh, for Termux (pkg install clang curl) and Linux. It only calls scripts/aic.sh and scripts/get_model.sh. The first run
# compiles the engine (several minutes on a phone); later runs only rebuild what changed.
#
#   sh scripts/pointnet_phone.sh                 classification, size small, N = 1024, batch 32
#   sh scripts/pointnet_phone.sh seg             part segmentation
#   sh scripts/pointnet_phone.sh both            both, one after the other
#   SIZE=full sh scripts/pointnet_phone.sh       the published widths (3.47 M parameters; needs ~2 GB of free memory at batch 32)
#   SIZE=tiny POINTS=256 BATCH=16 STEPS=60 sh scripts/pointnet_phone.sh      a one-minute smoke run
#
# Settings (environment): SIZE (tiny|small|full, default small), POINTS (default 1024), BATCH (default 32 cls / 16 seg),
#   STEPS (default 200), PER_CLASS (clouds per shape, default 40; segmentation: objects = PER_CLASS x 5), OUT (default pointnet_run),
#   BACKEND (auto|gpu|cpu, default auto), SEED (default 1), GPU_SHARE (1 = full speed, default 0.75: keeps the screen responsive).
#
# Optional, UNVERIFIED with real weights: PRETRAINED=1 downloads the ModelNet40 classifier from the Hugging Face hub and lists how
# its tensors map onto this engine; PRETRAINED=finetune additionally fine-tunes it on the synthetic clouds.
#   Repo: torch-pointcloud/pointnet.modelnet40.jiawei-ren   (files config.json + model.safetensors, about 13.9 MB, 40 classes, model
#   card overall accuracy 90.68 %; the name is exactly as it was listed on the hub when this script was written; hub repos can be
#   renamed or removed, a 404 here means exactly that). Its architecture (mlp1 64, mlp2 128/1024, T-Nets 64/128/1024 + 512/256,
#   head 512/256) equals SIZE=full. WHAT IS NOT KNOWN: the names of the tensors inside model.safetensors were not inspected (a binary
#   file). The loader understands torch state_dict names (fxia22 style) and a guessed torch-pointcloud / PyG naming; if the listing
#   below reports missing tensors, write a table "checkpoint name<TAB>our name" and pass it with --rename (see engine/points_cli.h).
#   Whether the real weights reproduce the model card's accuracy is NOT verified: no real checkpoint has been run through this code.
set -e
cd "$(dirname "$0")/.."

MODE="${1:-cls}"
SIZE="${SIZE:-small}"
POINTS="${POINTS:-1024}"
STEPS="${STEPS:-200}"
PER_CLASS="${PER_CLASS:-40}"
OUT="${OUT:-pointnet_run}"
BACKEND="${BACKEND:-auto}"
SEED="${SEED:-1}"
GPU_SHARE="${GPU_SHARE:-0.75}"
case "$MODE" in cls|seg|both) ;; *) echo "usage: sh scripts/pointnet_phone.sh [cls|seg|both]   (settings: see the top of this file)"; exit 1;; esac
mkdir -p "$OUT"

# value of KEY=... in the "result:" line of a log file (numbers only; the free-text out= and device= fields come last)
field() { grep '^result:' "$1" | sed -n "s/.* $2=\([^ ]*\).*/\1/p" | tail -n 1; }

# run_task TASK BATCH
run_task() {
  task="$1"; batch="$2"
  data="$OUT/data_$task"; model="$OUT/model_$task"; log="$OUT/train_$task.log"
  echo "== PointNet $task: size $SIZE, $POINTS points per cloud, batch $batch, $STEPS steps =="
  rm -rf "$data"
  sh scripts/aic.sh make-synthetic-points --out "$data" --task "$task" --per-class "$PER_CLASS" --points "$POINTS" --seed "$SEED"
  # tee keeps the live progress; sh has no pipefail, so success is judged by the result line below
  sh scripts/aic.sh train-points --data "$data" --task "$task" --size "$SIZE" --points "$POINTS" --batch "$batch" --steps "$STEPS" \
    --seed "$SEED" --out "$model" --backend "$BACKEND" --gpu-share "$GPU_SHARE" 2>&1 | tee "$log"
  if ! grep -q '^result:' "$log"; then echo "training did not finish (see $log)"; exit 1; fi
  echo
  echo "---- PointNet $task: $SIZE, N = $POINTS, batch $batch, $STEPS steps ----"
  if [ "$task" = seg ]; then
    echo "held-out point accuracy : $(field "$log" point_accuracy)   (before training $(field "$log" point_accuracy_before))"
    echo "held-out mean IoU       : $(field "$log" miou)   (before training $(field "$log" miou_before))"
  else
    echo "held-out accuracy       : $(field "$log" accuracy)   (before training $(field "$log" accuracy_before))"
  fi
  echo "ms per training step    : $(field "$log" ms_per_step)   (first step excluded: it includes kernel compilation)"
  echo "peak memory             : $(field "$log" peak_mb) MB   (VmHWM of the process)"
  echo "model                   : $model/model.safetensors + pointnet.json"
  echo
  if [ "$task" = seg ]; then
    sh scripts/aic.sh predict-points --model "$model" --input "$data/points" --out "$OUT/pred_seg" --batch 4 --backend "$BACKEND" 2>&1 | grep -v '^checkpoint:' | tail -n 6
  else
    sh scripts/aic.sh predict-points --model "$model" --input "$data/cone/cone_0001.xyz,$data/cube/cube_0002.npy,$data/cylinder/cylinder_0003.ply,$data/sphere/sphere_0004.off,$data/torus/torus_0001.xyz" --top 3 --batch 4 --backend "$BACKEND" 2>&1 | grep -v '^checkpoint:' | tail -n 6
  fi
}

case "$MODE" in
  cls|both) run_task cls "${BATCH:-32}" ;;
esac
case "$MODE" in
  seg|both) run_task seg "${BATCH:-16}" ;;
esac

if [ -n "$PRETRAINED" ] && [ "$PRETRAINED" != 0 ]; then
  REPO=torch-pointcloud/pointnet.modelnet40.jiawei-ren
  M="models/pointnet.modelnet40.jiawei-ren"
  echo "== pretrained ModelNet40 PointNet ($REPO), unverified =="
  AIC_MODEL_FILES="config.json model.safetensors" sh scripts/get_model.sh "$REPO"
  echo "-- tensors of the checkpoint and how many of this engine's names they cover:"
  sh scripts/aic.sh predict-points --weights "$M/model.safetensors" --config "$M/config.json" --inspect 1 --backend cpu | tail -n 12 || true
  if [ -d "$OUT/data_cls" ]; then
    echo "-- the checkpoint on the synthetic clouds (ModelNet40 classes, so only a plausibility check; cone is a ModelNet40 class):"
    sh scripts/aic.sh predict-points --weights "$M/model.safetensors" --config "$M/config.json" --points "$POINTS" \
      --input "$OUT/data_cls/cone" --top 3 --batch 4 --backend "$BACKEND" 2>&1 | grep -v '^checkpoint:' | tail -n 8 \
      || echo "the checkpoint could not be loaded: write a --rename table from the tensor listing above"
  fi
  if [ "$PRETRAINED" = finetune ]; then
    echo "-- fine-tuning the pretrained backbone on the synthetic clouds (new 5-way head)"
    [ -d "$OUT/data_cls" ] || sh scripts/aic.sh make-synthetic-points --out "$OUT/data_cls" --per-class "$PER_CLASS" --points "$POINTS" --seed "$SEED"
    sh scripts/aic.sh train-points --data "$OUT/data_cls" --size full --points "$POINTS" --batch "${BATCH:-32}" --steps "$STEPS" --seed "$SEED" \
      --init "$M/model.safetensors" --reset-head 1 --out "$OUT/model_finetuned" --backend "$BACKEND" --gpu-share "$GPU_SHARE" 2>&1 | tee "$OUT/finetune.log" | grep -E '^(held-out|result|error|checkpoint)' || true
  fi
fi
echo
echo "done. Logs and models are in $OUT/"

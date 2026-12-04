#!/bin/sh
# Repeatable real-world check of classification training on the phone:
#   sh scripts/eval_cls.sh MODEL_DIR DATA.tsv [SEEDS=3] [extra train flags...]
# Runs the same training with several seeds (each seed shuffles a different held-out split), then prints mean and
# spread of held-out accuracy, plus ms/step, peak memory and the hottest temperatures seen.
# One run of ~30 held-out examples is noisy: judge by the mean over seeds, not by a single run.
set -e
cd "$(dirname "$0")/.."
MODEL="$1"; DATA="$2"; SEEDS="${3:-3}"
[ -n "$MODEL" ] && [ -n "$DATA" ] || { echo "usage: sh scripts/eval_cls.sh MODEL_DIR DATA.tsv [SEEDS] [train flags]"; exit 1; }
shift 3 2>/dev/null || shift $#
LOG="${TMPDIR:-/tmp}/aic_eval_cls.log"; : > "$LOG"
n=$(wc -l < "$DATA"); echo "data: $n lines, labels: $(cut -f1 "$DATA" | sort | uniq -c | tr '\n' ' ')"
s=1
while [ "$s" -le "$SEEDS" ]; do
  echo "== seed $s"
  sh scripts/aic.sh train --model "$MODEL" --data "$DATA" --seed "$s" --out "${TMPDIR:-/tmp}/aic_eval_cls_out" "$@" 2>&1 | tee -a "$LOG" | grep -E "^(examples|held-out loss|training-set loss|error)|step +[0-9]+/" | tail -4
  s=$((s + 1))
done
echo; echo "== summary over $SEEDS seeds"
awk '
  /loss after training/ { for (i=1;i<=NF;i++) if ($i=="accuracy") { v=$(i+1); sub("%","",v); a[++n]=v+0 } }
  /ms\/step/ { for (i=1;i<=NF;i++) if ($i=="ms/step") { m=$(i-1); ms+=m; mc++ } }
  /mem [0-9]+ MB/ { for (i=1;i<=NF;i++) if ($i=="mem" && $(i+1)+0>mem) mem=$(i+1)+0 }
  / gpu [0-9.]+C/ { for (i=1;i<=NF;i++) if ($i=="gpu") { t=$(i+1); sub("C","",t); if (t+0>gpu) gpu=t+0 } }
  / skin [0-9.]+C/ { for (i=1;i<=NF;i++) if ($i=="skin") { t=$(i+1); sub("C","",t); if (t+0>skin) skin=t+0 } }
  END {
    if (!n) { print "no accuracy lines found (see log)"; exit }
    for (i=1;i<=n;i++) s+=a[i]; mean=s/n; for (i=1;i<=n;i++) d+=(a[i]-mean)^2; sd=(n>1)?sqrt(d/(n-1)):0
    printf "held-out accuracy: %.1f%% +- %.1f  (runs:", mean, sd; for (i=1;i<=n;i++) printf " %.1f", a[i]; print ")"
    if (mc) printf "speed: %.0f ms/step (mean)\n", ms/mc
    if (mem) printf "peak memory: %d MB\n", mem
    if (gpu) printf "hottest GPU sensor: %.0f C\n", gpu
    if (skin) printf "hottest skin sensor: %.0f C\n", skin
  }' "$LOG"
echo "full log: $LOG"

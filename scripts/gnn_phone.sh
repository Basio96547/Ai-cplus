#!/bin/sh
# Graph neural networks on the phone (or any machine with a C++20 compiler and, optionally, OpenCL): makes synthetic graphs with
# the CLI, trains GCN, GraphSAGE and GAT for node classification, graph classification and link prediction, and prints a table
# with the accuracy / AUC, milliseconds per epoch and peak memory of every run. Plain sh, Termux-friendly (needs only the tools
# scripts/aic.sh needs plus sed / tr); nothing is downloaded: graphs are generated, there are no pretrained weights.
#
#   sh scripts/gnn_phone.sh                      Cora-sized graph (2708 nodes, 1433 features), 100 epochs
#   NODES=20000 FEATURES=128 sh scripts/gnn_phone.sh   a 100k-edge graph
#   EPOCHS=30 CPU=1 sh scripts/gnn_phone.sh      quick run on the CPU executor (OpenCL is used when a device is found)
#
# Settings (environment): NODES (2708) FEATURES (1433) CLASSES (7) DEGREE (4) EPOCHS (100) HIDDEN (16) HEADS (4)
#   GRAPHS (300: graphs for graph classification) MEMORY_MB (1024: refuse runs that would need more) CPU (0|1) SEED (1) WORK (scratch dir)
# Exit code 0 when every run finished, 1 otherwise. The last line of every run is machine readable (RESULT task=... model=...).
set -e
cd "$(dirname "$0")/.."

NODES="${NODES:-2708}"; FEATURES="${FEATURES:-1433}"; CLASSES="${CLASSES:-7}"; DEGREE="${DEGREE:-4}"
EPOCHS="${EPOCHS:-100}"; HIDDEN="${HIDDEN:-16}"; HEADS="${HEADS:-4}"; GRAPHS="${GRAPHS:-300}"
MEMORY_MB="${MEMORY_MB:-1024}"; CPU="${CPU:-0}"; SEED="${SEED:-1}"
WORK="${WORK:-${TMPDIR:-/tmp}/aic_gnn_phone}"
mkdir -p "$WORK"
FAILED=0
BACKEND="?"

# field "RESULT line" key -> value of key=value
field() { printf '%s\n' "$1" | tr ' ' '\n' | sed -n "s/^$2=//p" | head -n 1; }

# run_one LABEL ARGS...  : runs train-graph, prints the table row, remembers failures
run_one() {
  label="$1"; shift
  log="$WORK/$label.log"
  echo "--- $label: aic_lora train-graph $*"
  if ! sh scripts/aic.sh train-graph "$@" --cpu "$CPU" --memory-mb "$MEMORY_MB" --seed "$SEED" > "$log" 2>&1; then
    echo "FAILED, last lines of $log:"; tail -n 5 "$log"; FAILED=1; return 0
  fi
  line="$(grep '^RESULT ' "$log" | tail -n 1)"
  if [ -z "$line" ]; then echo "no RESULT line in $log"; FAILED=1; return 0; fi
  task="$(field "$line" task)"; model="$(field "$line" model)"; BACKEND="$(field "$line" backend)"
  if [ "$task" = link ]; then metric="test AUC $(field "$line" test_auc)"; else metric="test acc $(field "$line" test_acc)"; fi
  extra=""; [ "$label" = graph_control ] && extra="  <- control: the same graphs without edges, chance is 0.5"
  printf '%-6s %-5s %-18s %8s ms/epoch %6s MB peak (%s MB planned) %s epochs%s\n' "$task" "$model" "$metric" "$(field "$line" ms_per_epoch)" "$(field "$line" peak_mb)" "$(field "$line" planned_mb)" "$(field "$line" epochs)" "$extra" >> "$WORK/table.txt"
  grep -E '^(device|executor|no OpenCL)' "$log" | head -n 1 || true
  tail -n 3 "$log" | head -n 2
}

: > "$WORK/table.txt"

echo "== 1/4 generating graphs"
sh scripts/aic.sh gen-graph --kind citation --nodes "$NODES" --classes "$CLASSES" --features "$FEATURES" --degree "$DEGREE" --out "$WORK/citation.txt" --seed "$SEED"
sh scripts/aic.sh gen-graph --kind agreement --graphs "$GRAPHS" --min-nodes 10 --max-nodes 24 --out "$WORK/agreement.txt" --seed "$SEED"
# the same graphs without a single edge: the control that shows the label really lives in the edges (accuracy must stay near 0.5)
sed -e '/^e /d' -e 's/^\(g [^ ]* [^ ]* [^ ]*\) [0-9]*$/\1 0/' "$WORK/agreement.txt" > "$WORK/agreement_noedges.txt"

echo "== 2/4 node classification (planted citation graph, $NODES nodes)"
for m in gcn sage gat; do
  run_one "node_$m" --task node --model "$m" --data "$WORK/citation.txt" --out "$WORK/model_node_$m" --epochs "$EPOCHS" --patience 40 --hidden "$HIDDEN" --heads "$HEADS" --row-normalize 1 --dropout 0.3 --lr 0.02
done

echo "== 3/4 graph classification ($GRAPHS graphs; edges join equal / different node colours, so only message passing can solve it)"
for m in gcn sage gat; do
  run_one "graph_$m" --task graph --model "$m" --data "$WORK/agreement.txt" --out "$WORK/model_graph_$m" --epochs 60 --patience 20 --hidden "$HIDDEN" --heads "$HEADS" --pool meanmax --batch-graphs 32 --lr 0.01
done
echo "-- control: the same graphs without edges (chance level is 0.5)"
run_one "graph_control" --task graph --model gcn --data "$WORK/agreement_noedges.txt" --epochs 60 --patience 20 --hidden "$HIDDEN" --pool meanmax --batch-graphs 32 --lr 0.01

echo "== 4/4 link prediction ($NODES nodes)"
for m in gcn sage gat; do
  run_one "link_$m" --task link --model "$m" --data "$WORK/citation.txt" --out "$WORK/model_link_$m" --epochs "$EPOCHS" --patience 30 --hidden "$HIDDEN" --heads "$HEADS" --embed 16 --row-normalize 1 --lr 0.01
done

# predict with the model that was just trained: class of every node, and the best new neighbours of node 0 (the models remember that
# they were trained on row-normalised features: predict-graph needs no flag)
if [ -d "$WORK/model_node_gcn" ]; then
  echo "== predict-graph with the saved GCN"
  sh scripts/aic.sh predict-graph --model-dir "$WORK/model_node_gcn" --data "$WORK/citation.txt" --cpu "$CPU" --out "$WORK/predictions.tsv" | tail -n 3 || FAILED=1
fi
if [ -d "$WORK/model_link_gcn" ]; then
  sh scripts/aic.sh predict-graph --model-dir "$WORK/model_link_gcn" --data "$WORK/citation.txt" --cpu "$CPU" --node 0 --top-k 5 | tail -n 6 || FAILED=1
fi

echo
echo "== summary ($NODES nodes, $FEATURES features, $EPOCHS epochs, hidden $HIDDEN, executor $BACKEND)"
cat "$WORK/table.txt"
echo "(logs and saved models: $WORK)"
exit "$FAILED"

#pragma once
// Command line of the graph neural network trainer, called from tools/aic_lora.cpp:
//
//   aic_lora gen-graph     --kind citation|planted|cycles|agreement --out FILE [--nodes N] [--classes C] [--features F] [--degree D]
//                          [--homophily H] [--graphs G] [--min-nodes A] [--max-nodes B] [--seed S]
//                          citation: [--words W] [--purity P] [--train-per-class K] [--val V] [--test T]  (Cora-like split, scaled down for small graphs)
//                          planted:  [--signal S] [--noise S] [--train-frac F] [--val-frac F]   (O(N^2), N <= 20000)
//                          cycles:   [--train-frac F] [--val-frac F]   (rings vs random trees, features [1, degree/4]: the degree feature
//                                    alone already separates them, so this does not prove that message passing works)
//                          agreement: [--degree D] [--train-frac F] [--val-frac F]   (graphs of coloured nodes whose edges join equal colours
//                                    (class 1) or different colours (class 0); the label lives in the edges only, a no-edge model scores 0.5)
//                          writes a synthetic dataset (citation / planted: "aic-graph 1" node data, cycles / agreement: "aic-graphset 1")
//   aic_lora train-graph   --task node|graph|link --model gcn|sage|gat --data FILE [--out DIR] [--layers L] [--hidden H] [--heads K]
//                          [--out-heads K] [--embed D] [--sage-aggr mean|max] [--sage-root 0|1] [--sage-normalize 0|1] [--gcn-improved 0|1]
//                          [--pool mean|max|sum|meanmax] [--decoder dot|mlp] [--decoder-hidden H] [--slope S] [--dropout P] [--attn-dropout P]
//                          [--label-smoothing S] [--epochs N] [--patience N] [--batch-graphs B] [--eval-every N] [--log N] [--lr X] [--wd X]
//                          [--train-frac F] [--val-frac F] [--link-val F] [--link-test F] [--link-disjoint F] [--row-normalize 0|1]
//                          [--seed N] [--cpu 0|1] [--memory-mb M] [--dry-run 0|1] [--gpu-share F] [--slice-ms MS]
//   aic_lora predict-graph --model-dir DIR --data FILE [--out FILE] [--pairs FILE | --node N [--top-k K]] [--batch-graphs B]
//                          [--row-normalize 0|1] [--cpu 0|1] [--memory-mb M]
//                          (--row-normalize: omit it, the model remembers how it was trained; a value forces it and a contradiction is reported)
//                          (--gcn-improved: self loops of weight 2, the documented A + 2I; torch_geometric 2.3 - 2.8 applies it only to weighted edges, nn/gnn.h)
// Every option takes a value (switches are written --cpu 1). The last line of train-graph is machine readable:
//   RESULT task=... model=... backend=... epochs=... best_epoch=... val_acc=... test_acc=... (link: val_auc=... test_auc=... test_ap=...)
//          ms_per_epoch=... seconds=... peak_mb=... planned_mb=... nodes=... edges=... params=...
#include <map>
#include <string>

namespace aic::engine {

bool is_graph_command(const std::string& mode);  // train-graph | predict-graph | gen-graph
// Returns the process exit code; throws std::runtime_error with a readable message for bad input.
int graph_cli(const std::string& mode, const std::map<std::string, std::string>& options);

}  // namespace aic::engine

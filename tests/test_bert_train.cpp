// CPU tests of the BERT training build (nn/bert_train): the gradients of a whole random-init BertModel (tests/data/bert_tiny) under the
// three task losses against float64 torch.autograd (tests/data/bert_grad, scripts/make_encoder_grad_fixture.py); the in-graph embeddings
// against the float64 numpy reference of the inference fixture; trainable subsets and the backward the planner keeps; LoRA on query / value
// (wiring, merged-weight equivalence, exact gradient algebra); saving and reloading a delta; checkpoint name conventions; bad settings.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>

#include "io/json.h"
#include "io/safetensors.h"
#include "nn/bert.h"
#include "nn/bert_train.h"
#include "nn/lora_io.h"
#include "runtime/executor.h"
#include "tests/encoder_grad_suite.h"

using namespace aic;
namespace fs = std::filesystem;
namespace eg = aic::test::eg;
using eg::check;
using nn::BertSubset;
using nn::BertTask;
using nn::BertTrainSpec;

template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}
static std::string sci(double v) { char b[32]; std::snprintf(b, sizeof b, "%.1e", v); return b; }

static std::string tiny_dir() {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / "bert_tiny");
  cands.push_back("tests/data/bert_tiny");
  cands.push_back("../tests/data/bert_tiny");
  for (const auto& c : cands) if (fs::exists(c / "config.json")) return c.string();
  throw std::runtime_error("tests/data/bert_tiny not found");
}

// One training graph on the CPU executor with the checkpoint's weights loaded.
struct Rig {
  nn::BertTrainModel m;
  std::unique_ptr<Executor> ex;
  // From an already built model (the tests append manual loss nodes to m.g before compiling).
  Rig(nn::BertTrainModel model, const nn::BertCheckpoint& ck, std::vector<int> keep = {}, const nn::BertDelta* delta = nullptr) : m(std::move(model)) {
    const bool bw = m.spec.with_backward && m.loss >= 0;
    ex = std::make_unique<Executor>(compile(m.g, m.loss >= 0 ? m.loss : m.pooled, keep, 16, bw));
    nn::load_base_params(ck, m, delta, [&](int id, const Tensor& t) { ex->param(id) = t; });
  }
  Rig(const nn::BertConfig& cfg, const BertTrainSpec& sp, const nn::BertCheckpoint& ck, std::vector<int> keep = {}, const nn::BertDelta* delta = nullptr)
      : Rig(nn::build_bert_train(cfg, sp), ck, std::move(keep), delta) {}
  void feed(const nn::BertCheckpoint& ck, const std::vector<std::vector<int>>& ids, const Tensor* labels = nullptr) {
    std::vector<const std::vector<int>*> ptrs;
    std::vector<int> all;
    for (const auto& s : ids) { ptrs.push_back(&s); all.insert(all.end(), s.begin(), s.end()); }
    const nn::WordRows wr(ck, all, m.cfg.hidden);
    Tensor word, lens, pool;
    wr.fill(ptrs, m.cfg.seq, word);
    nn::fill_lens_pool(ptrs, m.cfg.seq, m.spec.pool, lens, pool);
    ex->set_input(m.word, word);
    ex->set_input(m.lens, lens);
    ex->set_input(m.pool, pool);
    if (labels) ex->set_input(m.labels, *labels);
  }
  Tensor value(int node) const {
    Tensor t(ex->program().graph.node(node).shape);
    std::memcpy(t.data(), ex->value(node), t.numel() * sizeof(float));
    return t;
  }
  Tensor grad(const std::string& name) const {
    for (const auto& [p, g] : ex->program().param_grads)
      if (ex->program().graph.node(p).name == name) return value(g);
    throw std::runtime_error("no gradient for " + name);
  }
  bool has_grad(const std::string& name) const {
    for (const auto& [p, g] : ex->program().param_grads) if (ex->program().graph.node(p).name == name) return true;
    return false;
  }
};

static int count_op(const Graph& g, Op op) {
  int n = 0;
  for (const Node& nd : g.nodes()) n += nd.op == op;
  return n;
}
static double rel_err(const Tensor& got, const Tensor& ref, double floor) {
  double e = 0, mx = floor;
  for (size_t i = 0; i < ref.numel(); ++i) mx = std::max(mx, std::fabs(static_cast<double>(ref[i])));
  for (size_t i = 0; i < ref.numel(); ++i) e = std::max(e, std::fabs(static_cast<double>(got[i]) - ref[i]));
  return e / mx;
}

// ---- 1. torch goldens of a whole model ----------------------------------------------------------------------------------------
static void goldens(const nn::BertCheckpoint& ck, const nn::BertConfig& base) {
  std::printf("[whole-model gradients vs float64 torch.autograd: 7 cases of tests/data/bert_grad]\n");
  const eg::Golden gold = eg::load_golden("bert_grad");
  const int S = static_cast<int>(gold.meta.get("seq")->n);
  std::vector<std::vector<int>> ids;
  std::vector<int> lens;
  for (const io::Json& l : gold.meta.get("lens")->a) lens.push_back(static_cast<int>(l.n));
  const io::Json& flat = *gold.meta.get("ids");
  for (size_t b = 0; b < lens.size(); ++b) {
    ids.emplace_back();
    for (int t = 0; t < lens[b]; ++t) ids.back().push_back(static_cast<int>(flat.a[b * static_cast<size_t>(S) + static_cast<size_t>(t)].n));
  }
  nn::BertConfig cfg = base;
  cfg.batch = static_cast<int>(ids.size());
  cfg.seq = S;
  for (const io::Json& c : gold.meta.get("cases")->a) {
    const std::string kind = c.get("kind")->s, name = c.get("name")->s;
    const io::Json& t = *c.get("t");
    BertTrainSpec sp;
    sp.subset = BertSubset::All;
    Tensor labels;
    bool manual_hard = false;
    if (kind == "cls") {
      sp.task = BertTask::Cls;
      sp.num_classes = static_cast<int>(c.get("classes")->n);
      sp.pool = c.get("pool")->s == "cls" ? nn::BertPool::Cls : nn::BertPool::Mean;
      sp.label_smoothing = static_cast<float>(c.get("smoothing")->n);
      labels = Tensor({static_cast<int64_t>(ids.size())});
      for (size_t i = 0; i < ids.size(); ++i) labels[i] = static_cast<float>(c.get("labels")->a[i].n);
    } else if (kind == "ner") {
      sp.task = BertTask::Token;
      sp.num_classes = static_cast<int>(c.get("classes")->n);
      labels = Tensor({static_cast<int64_t>(ids.size()) * S});
      for (size_t i = 0; i < labels.numel(); ++i) labels[i] = static_cast<float>(c.get("labels")->a[i].n);
    } else {
      sp.temperature = static_cast<float>(c.get("temperature")->n);
      manual_hard = c.get("hard")->b;
      // plain: the Embed task (anchors = sequences 0-1, positives 2-3). hard: the golden's negatives are the flipped positives, rows already in
      // the batch, so the loss is composed by hand from the pooled vectors with info_nce_bank.
      sp.task = manual_hard ? BertTask::Features : BertTask::Embed;
    }
    nn::BertTrainModel model = nn::build_bert_train(cfg, sp);
    if (manual_hard) {
      const int a = model.g.slice(model.pooled, 0, 0, 2), p = model.g.slice(model.pooled, 0, 2, 2);
      model.loss = model.g.info_nce_bank(a, p, model.g.flip(p, 0), sp.temperature);
    }
    Rig holder_rig(std::move(model), ck);
    Rig* rig = &holder_rig;
    if (kind == "cls" || kind == "ner") {
      rig->ex->param(rig->m.head_w) = gold.tensor(t, "head_w");
      rig->ex->param(rig->m.head_b) = gold.tensor(t, "head_b");
    }
    rig->feed(ck, ids, labels.numel() ? &labels : nullptr);
    rig->ex->run();
    const double dl = std::fabs(static_cast<double>(rig->value(rig->m.loss)[0]) - gold.tensor(t, "loss")[0]);
    // gradients: relative to the largest gradient of this case (the key bias is analytically 0)
    double gmax = 1e-12;
    for (const auto& [key, e] : t.o)
      if (key.rfind("grad.", 0) == 0) { const Tensor g = gold.tensor(t, key); for (size_t i = 0; i < g.numel(); ++i) gmax = std::max(gmax, std::fabs(static_cast<double>(g[i]))); }
    double worst = 0;
    std::string worst_name;
    int n = 0;
    for (const auto& [key, e] : t.o) {
      if (key.rfind("grad.", 0) != 0) continue;
      const std::string pname = key.substr(5);
      const Tensor ref = gold.tensor(t, key);
      const bool have = rig->has_grad(pname);
      if (!have) { worst = 1e9; worst_name = pname + " (no gradient)"; continue; }
      const double er = rel_err(rig->grad(pname), ref, 1e-2 * gmax);
      ++n;
      if (er > worst) { worst = er; worst_name = pname; }
    }
    char buf[300];
    std::snprintf(buf, sizeof buf, "%s: loss %.6f (torch %.6f, diff %.1e), %d gradients, worst %.1e (%s)", name.c_str(), static_cast<double>(rig->value(rig->m.loss)[0]), static_cast<double>(gold.tensor(t, "loss")[0]), dl, n, worst, worst_name.c_str());
    check(dl < 1e-5 && worst < 2e-4 && n == 15, buf);
  }
}

// ---- 2. the in-graph embeddings and the encoder against the numpy reference ------------------------------------------------------
static void forward_reference(const nn::BertCheckpoint& ck, const nn::BertConfig& base, const std::string& dir) {
  std::printf("[forward pass vs the float64 numpy reference of tests/data/bert_tiny/expected.json]\n");
  const io::Json j = io::parse_json(io::read_file(dir + "/expected.json"));
  double worst = 0;
  size_t cases = 0;
  for (const io::Json& c : j.get("cases")->a) {
    std::vector<int> ids;
    for (const io::Json& v : c.get("ids")->a) ids.push_back(static_cast<int>(v.n));
    nn::BertConfig cfg = base;
    cfg.batch = 2;  // the sequence and an empty one next to it (padding rows must not disturb it)
    cfg.seq = std::min<int>(base.max_pos, std::max<int>(8, static_cast<int>(ids.size()) + 3));
    BertTrainSpec sp;
    sp.task = BertTask::Features;
    sp.with_backward = false;
    Rig rig(cfg, sp, ck, {});
    rig.feed(ck, {ids, {}});
    rig.ex->run();
    const Tensor pooled = rig.value(rig.m.pooled);
    for (size_t i = 0; i < c.get("pooled")->a.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(pooled[i]) - c.get("pooled")->a[i].n));
    bool zero = true;
    for (int i = 0; i < base.hidden; ++i) zero = zero && pooled[static_cast<size_t>(base.hidden + i)] == 0.0f;
    if (!zero) worst = 1e9;
    ++cases;
  }
  check(worst < 2e-5, std::to_string(cases) + " reference sequences: pooled vector max |difference| " + sci(worst) + " (position table, token type, embedding LayerNorm in the graph)");
}

// ---- 3. subsets ----------------------------------------------------------------------------------------------------------------
static void subsets(const nn::BertCheckpoint& ck, const nn::BertConfig& base) {
  std::printf("[trainable subsets: what the backward keeps]\n");
  nn::BertConfig cfg = base;
  cfg.batch = 4;
  cfg.seq = 12;
  const int L = cfg.layers;
  struct Case { const char* what; BertSubset s; int last; int lora; size_t arena = 0; int gq = 0, trainable = 0; };
  std::vector<Case> cs = {{"all", BertSubset::All, 1, 0}, {"last 1 of 2 layers", BertSubset::LastN, 1, 0}, {"last 2 of 2 = all", BertSubset::LastN, 2, 0},
                          {"head only", BertSubset::HeadOnly, 1, 0}, {"LayerNorm + biases", BertSubset::NormBias, 1, 0}, {"head only + LoRA r=2", BertSubset::HeadOnly, 1, 2}};
  for (Case& c : cs) {
    BertTrainSpec sp;
    sp.task = BertTask::Cls;
    sp.num_classes = 3;
    sp.subset = c.s;
    sp.last_layers = c.last;
    sp.lora_rank = c.lora;
    Rig rig(cfg, sp, ck);
    const Program& p = rig.ex->program();
    c.arena = p.plan.arena_floats;
    c.gq = count_op(p.graph, Op::AttnBidirGradQ);
    c.trainable = static_cast<int>(rig.m.trainable.size());
    check(p.param_grads.size() == rig.m.trainable.size(), std::string(c.what) + ": " + std::to_string(c.trainable) + " trainable tensors, every one has a gradient and nothing else has");
  }
  // numbers of tensors: per layer 16 (q k v o dense: 4 x (W, b), 2 LN x (w, b), 2 FFN x (W, b)); embeddings 4 (pos, type, LN w, b); head 2
  check(cs[0].trainable == 16 * L + 4 + 2, "all: " + std::to_string(16 * L + 6) + " tensors (16 per layer, 4 embedding, 2 head)");
  check(cs[1].trainable == 16 + 2, "last 1: the 16 tensors of the top layer and the head");
  check(cs[2].trainable == cs[0].trainable, "last N with N >= layers is the same as all");
  check(cs[3].trainable == 2, "head only: the classifier weight and bias");
  check(cs[4].trainable == 2 * (2 * L + 1) + (6 * L) + 2, "LayerNorm + biases: " + std::to_string(cs[4].trainable) + " tensors (every LN weight / bias, every dense bias, the head)");
  check(cs[5].trainable == 2 + 4 * L, "head only + LoRA r=2: head + A and B of query and value in every layer");
  check(cs[0].gq == L && cs[1].gq == 1 && cs[3].gq == 0 && cs[5].gq == L, "backward attention nodes: all " + std::to_string(cs[0].gq) + ", last 1: " + std::to_string(cs[1].gq) + ", head only: " + std::to_string(cs[3].gq) + ", LoRA: " + std::to_string(cs[5].gq) +
                                                                          " (a frozen input needs no gradient: the backward stops at the first trainable layer)");
  check(cs[0].arena > cs[1].arena && cs[1].arena > cs[3].arena, "planner arena shrinks with the trainable subset: all " + std::to_string(cs[0].arena) + " > last 1 " + std::to_string(cs[1].arena) + " > head only " + std::to_string(cs[3].arena) + " floats");
}

// ---- 4. LoRA -------------------------------------------------------------------------------------------------------------------
static void lora(const nn::BertCheckpoint& ck, const nn::BertConfig& base) {
  std::printf("[LoRA on query and value]\n");
  nn::BertConfig cfg = base;
  cfg.batch = 4;
  cfg.seq = 12;
  const std::vector<std::vector<int>> ids = {{3, 9, 17, 5, 22, 41, 7, 2}, {1, 4, 8}, {30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41}, {12, 13}};
  Tensor labels({4}, std::vector<float>{0, 2, 1, 2});
  const Tensor head_w = Tensor::randn({3, cfg.hidden}, 71, 0.3f), head_b = Tensor::randn({3}, 72, 0.1f);
  auto set_head = [&](Rig& r) { r.ex->param(r.m.head_w) = head_w; r.ex->param(r.m.head_b) = head_b; };

  BertTrainSpec plain;
  plain.task = BertTask::Cls;
  plain.num_classes = 3;
  plain.subset = BertSubset::All;
  Rig full(cfg, plain, ck);
  set_head(full);
  full.feed(ck, ids, &labels);
  full.ex->run();
  const float loss_full = full.value(full.m.loss)[0];

  BertTrainSpec ls = plain;
  ls.subset = BertSubset::HeadOnly;
  ls.lora_rank = 3;
  ls.lora_alpha = 6;
  Rig lr(cfg, ls, ck);
  set_head(lr);
  nn::init_adapters(lr.m, 5, [&](int id, const Tensor& t) { lr.ex->param(id) = t; });
  lr.feed(ck, ids, &labels);
  lr.ex->run();
  check(lr.value(lr.m.loss)[0] == loss_full && lr.m.lora_params.size() == 4 * static_cast<size_t>(cfg.layers),
        "B = 0: the adapter is an exact no-op (loss bit-identical to the model without LoRA), 2 modules x 2 tensors x " + std::to_string(cfg.layers) + " layers");
  bool a_nonzero = false;
  for (int id : lr.m.lora_params)
    if (lr.m.g.node(id).name.find("lora_A") != std::string::npos) { const Tensor& t = lr.ex->param(id); for (size_t i = 0; i < t.numel(); ++i) a_nonzero = a_nonzero || t[i] != 0.0f; }
  check(a_nonzero, "init_adapters: A is random, B is zero");

  // random B: LoRA graph vs the same model with the adapters merged into the weights (full fine-tuning graph on W' = W + s (A B)^T)
  const float s = ls.lora_alpha / static_cast<float>(ls.lora_rank);
  std::map<std::string, Tensor> adapters;
  uint64_t seed = 900;
  for (int id : lr.m.lora_params) {
    Tensor t = Tensor::randn(lr.m.g.node(id).shape, ++seed, 0.2f);
    lr.ex->param(id) = t;
    adapters[lr.m.g.node(id).name] = t;
  }
  lr.ex->run();
  const float loss_lora = lr.value(lr.m.loss)[0];
  Rig merged(cfg, plain, ck);
  set_head(merged);
  const std::string q0 = "encoder.layer.0.attention.self.query", v1 = "encoder.layer.1.attention.self.value";
  for (const auto& [name, id] : merged.m.params) {
    const std::string w = name;
    for (int l = 0; l < cfg.layers; ++l)
      for (const char* mod : {"query", "value"}) {
        const std::string base_name = "encoder.layer." + std::to_string(l) + ".attention.self." + mod;
        if (w != base_name + ".weight") continue;
        Tensor& W = merged.ex->param(id);
        const Tensor &A = adapters.at(base_name + ".lora_A"), &B = adapters.at(base_name + ".lora_B");
        const int64_t in = A.dim(0), r = A.dim(1), out = B.dim(1);
        for (int64_t o = 0; o < out; ++o) for (int64_t i = 0; i < in; ++i) {
          double acc = 0;
          for (int64_t k = 0; k < r; ++k) acc += static_cast<double>(A[static_cast<size_t>(i * r + k)]) * B[static_cast<size_t>(k * out + o)];
          W[static_cast<size_t>(o * in + i)] += static_cast<float>(s * acc);
        }
      }
  }
  merged.feed(ck, ids, &labels);
  merged.ex->run();
  const float loss_merged = merged.value(merged.m.loss)[0];
  check(std::fabs(loss_lora - loss_merged) < 2e-6 && loss_lora != loss_full, "random adapters: the LoRA graph's loss " + std::to_string(loss_lora) + " equals the merged-weights loss " + std::to_string(loss_merged) + " (differs from the base " + std::to_string(loss_full) + ")");

  // exact gradient algebra: dL/dA = s * gW^T B^T, dL/dB = s * A^T gW^T (gW = gradient w.r.t. the merged weight [out, in])
  double worst = 0;
  for (const std::string& base_name : {q0, v1}) {
    const Tensor gW = merged.grad(base_name + ".weight"), &A = adapters.at(base_name + ".lora_A"), &B = adapters.at(base_name + ".lora_B");
    const int64_t in = A.dim(0), r = A.dim(1), out = B.dim(1);
    Tensor dA({in, r}), dB({r, out});
    for (int64_t i = 0; i < in; ++i) for (int64_t k = 0; k < r; ++k) { double acc = 0; for (int64_t o = 0; o < out; ++o) acc += static_cast<double>(gW[static_cast<size_t>(o * in + i)]) * B[static_cast<size_t>(k * out + o)]; dA[static_cast<size_t>(i * r + k)] = static_cast<float>(s * acc); }
    for (int64_t k = 0; k < r; ++k) for (int64_t o = 0; o < out; ++o) { double acc = 0; for (int64_t i = 0; i < in; ++i) acc += static_cast<double>(gW[static_cast<size_t>(o * in + i)]) * A[static_cast<size_t>(i * r + k)]; dB[static_cast<size_t>(k * out + o)] = static_cast<float>(s * acc); }
    worst = std::max({worst, rel_err(lr.grad(base_name + ".lora_A"), dA, 1e-9), rel_err(lr.grad(base_name + ".lora_B"), dB, 1e-9)});
  }
  check(worst < 5e-4, "LoRA gradients of layer 0 query and layer 1 value equal the chain rule through the merged weight's gradient (max relative error " + sci(worst) + ")");
  // frozen base: no gradient for any base weight, so the LoRA step cannot change them
  check(!lr.has_grad("encoder.layer.0.attention.self.query.weight") && lr.has_grad("encoder.layer.0.attention.self.query.lora_A") && lr.has_grad("classifier.weight"), "with LoRA + head only the base weights have no gradient; the adapters and the head do");

  // LoRA on the last layer only when the subset is "last 1"
  BertTrainSpec ll = ls;
  ll.subset = BertSubset::LastN;
  ll.last_layers = 1;
  const nn::BertTrainModel ml = nn::build_bert_train(cfg, ll);
  check(ml.lora_params.size() == 4 && ml.first_lora_layer == cfg.layers - 1, "subset last 1 puts the adapters on the last layer only (" + std::to_string(ml.lora_params.size()) + " tensors)");
}

// ---- 5. delta files --------------------------------------------------------------------------------------------------------------
static void delta_io(const nn::BertCheckpoint& ck, const nn::BertConfig& base, const std::string& tmp) {
  std::printf("[saving and reloading a delta]\n");
  nn::BertConfig cfg = base;
  cfg.batch = 2;
  cfg.seq = 8;
  BertTrainSpec sp;
  sp.task = BertTask::Cls;
  sp.num_classes = 3;
  sp.subset = BertSubset::LastN;
  sp.last_layers = 1;
  sp.lora_rank = 2;
  Rig rig(cfg, sp, ck);
  nn::init_head(rig.m, 3, [&](int id, const Tensor& t) { rig.ex->param(id) = t; });
  nn::init_adapters(rig.m, 4, [&](int id, const Tensor& t) { rig.ex->param(id) = t; });
  // pretend training moved two base tensors and the adapters
  const std::string moved = "encoder.layer.1.output.LayerNorm.weight", moved2 = "encoder.layer.1.intermediate.dense.bias";
  rig.ex->param(rig.m.params.at(moved))[0] += 0.5f;
  rig.ex->param(rig.m.params.at(moved2))[3] -= 0.25f;
  for (int id : rig.m.lora_params) { Tensor& t = rig.ex->param(id); for (size_t i = 0; i < t.numel(); ++i) t[i] += 0.01f * static_cast<float>(i % 7); }
  const std::string dir = tmp + "/delta";
  fs::remove_all(dir);
  const std::vector<std::string> written = nn::save_encoder_delta(dir, "bert_tiny", ck, rig.m, [&](int id) { return rig.ex->param(id); });
  check(written.size() == 2 && std::set<std::string>(written.begin(), written.end()) == std::set<std::string>{moved, moved2}, "only the two changed base tensors are written (the other 14 trainable tensors of the layer are identical to the checkpoint)");
  check(fs::exists(dir + "/encoder_delta.safetensors") && fs::exists(dir + "/adapter_model.safetensors") && fs::exists(dir + "/adapter_config.json") && fs::exists(dir + "/head.safetensors"), "encoder_delta, PEFT adapter + config and head are written");
  io::SafetensorsFile st(dir + "/encoder_delta.safetensors");
  check(st.tensors().size() == 2 && !st.has("embeddings.word_embeddings.weight"), "the delta holds exactly those tensors and never the word table");
  io::SafetensorsFile ad(dir + "/adapter_model.safetensors");
  const std::string key = "base_model.model.encoder.layer.1.attention.self.query.lora_A.weight";
  check(ad.has(key) && ad.tensors().at(key).shape == std::vector<int64_t>{2, cfg.hidden} && ad.tensors().size() == 4, "adapter keys follow the PEFT layout: " + key + " is [r, in]");
  const nn::PeftInfo pi = nn::read_peft_config(dir);
  check(pi.rank == 2 && pi.alpha == 4.0f && pi.target_modules == std::vector<std::string>{"query", "value"} && pi.task_type == "FEATURE_EXTRACTION", "adapter_config.json: r = 2, lora_alpha = 4 (2 x rank), target modules query / value");

  const nn::BertDelta d(dir);
  check(d.replaces(moved) && d.replaces(moved2) && !d.replaces("encoder.layer.0.output.LayerNorm.weight") && d.lora_rank() == 2, "BertDelta reads the folder");
  Rig again(cfg, sp, ck, {}, &d);
  const auto ad_vals = d.adapters(again.m);
  for (const auto& [name, t] : ad_vals) again.ex->param(again.m.params.at(name)) = t;
  const auto hd = nn::load_head(dir);
  again.ex->param(again.m.head_w) = hd.at("classifier.weight");
  again.ex->param(again.m.head_b) = hd.at("classifier.bias");
  bool same = true;
  for (const auto& [name, id] : rig.m.params) same = same && std::memcmp(rig.ex->param(id).data(), again.ex->param(again.m.params.at(name)).data(), rig.ex->param(id).numel() * sizeof(float)) == 0;
  check(same, "reloading the delta over the checkpoint restores every parameter bit for bit (" + std::to_string(rig.m.params.size()) + " tensors)");

  // the inference embedder merges the adapter: W' = W + s (A B)^T for query / value, replaced tensors from the delta
  Tensor w = ck.load("encoder.layer.1.attention.self.query.weight");
  const Tensor w0 = w;
  d.apply("encoder.layer.1.attention.self.query.weight", w);
  Tensor ln = ck.load(moved);
  d.apply(moved, ln);
  Tensor untouched = ck.load("encoder.layer.0.attention.self.key.weight");
  const Tensor u0 = untouched;
  d.apply("encoder.layer.0.attention.self.key.weight", untouched);
  check(w.numel() == w0.numel() && std::memcmp(w.data(), w0.data(), w.numel() * 4) != 0 && ln[0] == rig.ex->param(rig.m.params.at(moved))[0] && std::memcmp(untouched.data(), u0.data(), u0.numel() * 4) == 0,
        "BertDelta::apply merges the adapter into query / value weights, replaces changed tensors and leaves the rest alone");

  // a stale delta of an earlier run is removed when a later run changed nothing
  BertTrainSpec head_only;
  head_only.task = BertTask::Cls;
  head_only.num_classes = 3;
  head_only.subset = BertSubset::HeadOnly;
  Rig ho(cfg, head_only, ck);
  nn::init_head(ho.m, 3, [&](int id, const Tensor& t) { ho.ex->param(id) = t; });
  const auto none = nn::save_encoder_delta(dir, "bert_tiny", ck, ho.m, [&](int id) { return ho.ex->param(id); });
  check(none.empty() && !fs::exists(dir + "/encoder_delta.safetensors") && !fs::exists(dir + "/adapter_model.safetensors") && fs::exists(dir + "/head.safetensors"),
        "a head-only run writes no encoder delta and removes the stale files of the earlier run in the same folder");

  // hostile folders
  check(throws([&] { nn::BertDelta("/nonexistent/delta"); }), "a missing delta folder throws");
  fs::create_directories(tmp + "/bad_delta");
  io::write_safetensors(tmp + "/bad_delta/encoder_delta.safetensors", {{"embeddings.word_embeddings.weight", Tensor({2, 2}, 1.0f)}});
  check(throws([&] { nn::BertDelta(tmp + "/bad_delta"); }), "a delta that contains the word table is refused");
  fs::create_directories(tmp + "/bad_delta2");
  io::write_safetensors(tmp + "/bad_delta2/encoder_delta.safetensors", {{moved, Tensor({3}, 1.0f)}});
  const nn::BertDelta d2(tmp + "/bad_delta2");
  Tensor wrong = ck.load(moved);
  check(throws([&] { d2.apply(moved, wrong); }), "a delta tensor of another shape is refused when applied");
  check(throws([&] { d.adapters(nn::build_bert_train(cfg, BertTrainSpec{BertTask::Cls, BertSubset::HeadOnly, 1, 5, 0, nn::BertPool::Mean, 3})); }), "adapters of another rank than the model's are refused");
}

// ---- 6. checkpoints, word rows, pooling ------------------------------------------------------------------------------------------------
static void checkpoints(const std::string& dir, const std::string& tmp) {
  std::printf("[checkpoint naming, word rows, pooling inputs]\n");
  const nn::BertCheckpoint plain(dir);
  check(plain.prefix().empty() && plain.has("encoder.layer.0.output.LayerNorm.weight") && plain.word_rows() == 64, "plain names, 64 word rows");
  // the prefixed file, and an old-style checkpoint with gamma / beta
  fs::create_directories(tmp + "/prefixed");
  fs::copy_file(dir + "/model_prefixed.safetensors", tmp + "/prefixed/model.safetensors", fs::copy_options::overwrite_existing);
  const nn::BertCheckpoint pre(tmp + "/prefixed");
  check(pre.prefix() == "bert." && std::memcmp(pre.load("encoder.layer.1.output.dense.weight").data(), plain.load("encoder.layer.1.output.dense.weight").data(), 32 * 64 * 4) == 0, "bert. prefix detected, same tensors");
  fs::create_directories(tmp + "/legacy");
  {
    io::SafetensorsFile st(dir + "/model.safetensors");
    std::vector<std::pair<std::string, Tensor>> out;
    for (const auto& [name, info] : st.tensors()) {
      std::string n = name;
      if (n.find("LayerNorm") != std::string::npos) {
        if (n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) n = n.substr(0, n.size() - 7) + ".gamma";
        else if (n.size() > 5 && n.compare(n.size() - 5, 5, ".bias") == 0) n = n.substr(0, n.size() - 5) + ".beta";
      }
      out.emplace_back(n, st.load(name));
    }
    io::write_safetensors(tmp + "/legacy/model.safetensors", out);
  }
  const nn::BertCheckpoint leg(tmp + "/legacy");
  const Tensor a = leg.load("embeddings.LayerNorm.weight"), b = plain.load("embeddings.LayerNorm.weight");
  check(leg.has("encoder.layer.1.attention.output.LayerNorm.bias") && std::memcmp(a.data(), b.data(), a.numel() * 4) == 0, "gamma / beta names are found under weight / bias");
  check(throws([&] { plain.load("encoder.layer.9.output.dense.weight"); }) && throws([&] { nn::BertCheckpoint("/nonexistent"); }), "a missing tensor / folder throws");

  // WordRows + fill_lens_pool
  const std::vector<std::vector<int>> seqs = {{5, 6, 7}, {}, {63}};
  std::vector<const std::vector<int>*> ptrs;
  std::vector<int> all;
  for (const auto& s : seqs) { ptrs.push_back(&s); all.insert(all.end(), s.begin(), s.end()); }
  const nn::WordRows wr(plain, all, 32);
  Tensor word, lens, pool;
  wr.fill(ptrs, 4, word);
  const Tensor row6 = plain.load_rows("embeddings.word_embeddings.weight", {6});
  check(word.shape() == std::vector<int64_t>{12, 32} && std::memcmp(word.data() + 1 * 32, row6.data(), 32 * 4) == 0 && word[3 * 32] == 0.0f && word[4 * 32] == 0.0f, "WordRows: rows of the tokens, zeros for padding and empty sequences");
  nn::fill_lens_pool(ptrs, 4, nn::BertPool::Mean, lens, pool);
  check(lens[0] == 3 && lens[1] == 0 && lens[2] == 1 && pool.shape() == std::vector<int64_t>{3, 12} && std::fabs(pool[0] - 1.0f / 3) < 1e-7f && pool[3] == 0.0f && pool[12 + 4] == 0.0f && pool[24 + 8] == 1.0f, "mean pooling matrix: 1/len on the real tokens, an empty sequence has a zero row");
  nn::fill_lens_pool(ptrs, 4, nn::BertPool::Cls, lens, pool);
  check(pool[0] == 1.0f && pool[1] == 0.0f && pool[24 + 8] == 1.0f, "CLS pooling matrix: one-hot at token 0");
  const std::vector<int> bad = {70};
  check(throws([&] { nn::WordRows(plain, bad, 32); }), "a token id outside the word table throws");
  std::vector<int> toolong(5, 1);
  check(throws([&] { wr.fill({&toolong}, 4, word); }), "a sequence longer than seq throws");
}

// ---- 7. bad settings ---------------------------------------------------------------------------------------------------------------
static void bad_settings(const nn::BertConfig& base) {
  std::printf("[bad settings throw]\n");
  nn::BertConfig cfg = base;
  cfg.batch = 4;
  cfg.seq = 8;
  auto mk = [&](auto edit) { BertTrainSpec sp; sp.task = BertTask::Cls; sp.num_classes = 3; edit(sp); return sp; };
  check(throws([&] { nn::build_bert_train(cfg, mk([](BertTrainSpec& s) { s.num_classes = 1; })); }), "fewer than 2 classes");
  check(throws([&] { nn::build_bert_train(cfg, mk([](BertTrainSpec& s) { s.label_smoothing = 1.0f; })); }), "label smoothing 1");
  check(throws([&] { nn::build_bert_train(cfg, mk([](BertTrainSpec& s) { s.lora_rank = -1; })); }), "negative LoRA rank");
  check(throws([&] { nn::build_bert_train(cfg, mk([](BertTrainSpec& s) { s.subset = BertSubset::LastN; s.last_layers = 0; })); }), "last_layers = 0");
  check(throws([&] { nn::build_bert_train(cfg, mk([](BertTrainSpec& s) { s.task = BertTask::Embed; s.hard_negatives = true; })); }), "a batch of 4 is not a multiple of 3 (anchors, positives, hard negatives)");
  check(throws([&] { nn::build_bert_train(cfg, mk([](BertTrainSpec& s) { s.task = BertTask::Embed; s.subset = BertSubset::HeadOnly; })); }), "an embedding run with nothing trainable (no head, no adapter)");
  nn::BertConfig too_long = cfg;
  too_long.seq = 33;
  check(throws([&] { nn::build_bert_train(too_long, mk([](BertTrainSpec&) {})); }), "seq beyond the position table");
  check(throws([&] { nn::parse_subset("everything"); }) && nn::parse_subset("norm") == BertSubset::NormBias, "subset names");
}

int main() {
  try {
    const std::string dir = tiny_dir();
    const nn::BertCheckpoint ck(dir);
    const nn::BertConfig base = nn::read_bert_config(dir);
    const std::string tmp = (fs::temp_directory_path() / "aic_test_bert_train").string();
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    goldens(ck, base);
    forward_reference(ck, base, dir);
    subsets(ck, base);
    lora(ck, base);
    delta_io(ck, base, tmp);
    checkpoints(dir, tmp);
    bad_settings(base);
    fs::remove_all(tmp);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  if (eg::g_fail) { std::printf("\n%d FAILED\n", eg::g_fail); return 1; }
  std::printf("\nall passed\n");
  return 0;
}

#pragma once
// The REAL-SIZE architecture (multilingual-e5-small: 12 layers, hidden 384, 12 heads, ffn 1536, XLM-R positions) with random weights,
// no fixture file: one forward-only run and one training step through the EncoderExec interface the trainer uses, on whichever
// executor the factory builds (CPU or OpenCL). Shared by tests/test_encoder_train.cpp and tests/test_encoder_train_gpu.cpp.
// The word table is not part of the graph (the host gathers the rows a batch needs), so a 250k x 384 table is not needed here.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/encoder_data.h"
#include "engine/encoder_train.h"
#include "nn/bert_train.h"

namespace rs {

using namespace aic;
using namespace aic::engine;

// ======================================================================================================================================
//  the real-size architecture, random weights
// ======================================================================================================================================
inline nn::BertConfig e5_small_config(int batch, int seq) {
  nn::BertConfig c;
  c.vocab = 250037;  // only the checkpoint's word table has this many rows; the graph takes gathered rows
  c.hidden = 384; c.layers = 12; c.heads = 12; c.inter = 1536; c.max_pos = 514; c.type_vocab = 1; c.pos_offset = 2; c.ln_eps = 1e-5f;
  c.batch = batch; c.seq = seq;
  return c;
}

struct RealSizeResult { double forward_ms = 0, step_ms = 0, arena_mb = 0, naive_mb = 0, fwd_arena_mb = 0, vmhwm_mb = 0, loss = 0; size_t trainable = 0; };

// One forward-only run and one training step through the executor interface the trainer uses (EncoderExec).
inline RealSizeResult real_size_run(const ExecFactory& factory, nn::BertSubset subset, int lora, bool embed, int batch, int seq) {
  nn::BertConfig cfg = e5_small_config(batch * (embed ? 2 : 1), seq);
  nn::BertTrainSpec bs;
  bs.task = embed ? nn::BertTask::Embed : nn::BertTask::Cls;
  bs.subset = subset; bs.last_layers = 2; bs.lora_rank = lora; bs.num_classes = 4;
  const nn::BertTrainModel m = nn::build_bert_train(cfg, bs);
  RealSizeResult r;
  for (int id : m.trainable) r.trainable += static_cast<size_t>(numel_of(m.g.node(id).shape));
  auto init = [&](EncoderExec& ex) {
    uint64_t k = 0;
    for (const auto& [name, id] : m.params) {
      const Node& n = m.g.node(id);
      const bool ln_w = name.find("LayerNorm.weight") != std::string::npos, bias = name.size() > 5 && name.compare(name.size() - 5, 5, ".bias") == 0;
      ex.set_param(id, ln_w ? Tensor(n.shape, 1.0f) : bias ? Tensor(n.shape, 0.0f) : Tensor::randn(n.shape, ++k * 7919 + 1, name.find("lora_B") != std::string::npos ? 0.0f : 0.04f));
    }
  };
  const int64_t R = static_cast<int64_t>(cfg.batch) * seq;
  Tensor word = Tensor::randn({R, cfg.hidden}, 5, 0.5f), lens({cfg.batch}, static_cast<float>(seq)), pool({cfg.batch, R}, 0.0f), labels({cfg.batch}, 0.0f);
  for (int b = 0; b < cfg.batch; ++b) {
    for (int t = 0; t < seq; ++t) pool[static_cast<size_t>(b) * static_cast<size_t>(R) + static_cast<size_t>(b) * static_cast<size_t>(seq) + static_cast<size_t>(t)] = 1.0f / static_cast<float>(seq);
    labels[static_cast<size_t>(b)] = static_cast<float>(b % 4);
  }
  auto feed = [&](EncoderExec& ex) {
    ex.set_input(m.word, word); ex.set_input(m.lens, lens); ex.set_input(m.pool, pool);
    if (m.labels >= 0) ex.set_input(m.labels, labels);
  };
  using clk = std::chrono::steady_clock;
  {  // forward only: the planner frees every activation as soon as its last reader has run
    nn::BertTrainSpec fs_ = bs;
    fs_.with_backward = false;
    fs_.task = nn::BertTask::Features;
    const nn::BertTrainModel fm = nn::build_bert_train(cfg, fs_);
    Graph g = fm.g;
    auto ex = factory(std::move(g), fm.pooled, {fm.pooled}, false);
    r.fwd_arena_mb = static_cast<double>(ex->arena_floats()) * 4 / 1048576.0;
    uint64_t k = 0;
    for (const auto& [name, id] : fm.params) {
      const Node& n = fm.g.node(id);
      const bool ln_w = name.find("LayerNorm.weight") != std::string::npos, bias = name.size() > 5 && name.compare(name.size() - 5, 5, ".bias") == 0;
      ex->set_param(id, ln_w ? Tensor(n.shape, 1.0f) : bias ? Tensor(n.shape, 0.0f) : Tensor::randn(n.shape, ++k * 7919 + 1, name.find("lora_B") != std::string::npos ? 0.0f : 0.04f));
    }
    ex->set_input(fm.word, word); ex->set_input(fm.lens, lens); ex->set_input(fm.pool, pool);
    const auto t0 = clk::now();
    ex->run();
    r.forward_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    const Tensor pooled = ex->read(fm.pooled);
    bool finite = true;
    for (size_t i = 0; i < pooled.numel(); ++i) finite = finite && std::isfinite(pooled[i]);
    if (!finite) throw std::runtime_error("real-size forward produced a non-finite value");
  }
  Graph g = m.g;
  std::vector<int> keep{m.pooled};
  auto ex = factory(std::move(g), m.loss, keep, true);
  r.arena_mb = static_cast<double>(ex->arena_floats()) * 4 / 1048576.0;
  r.naive_mb = static_cast<double>(ex->naive_floats()) * 4 / 1048576.0;
  init(*ex);
  feed(*ex);
  ex->use_adamw(1e-4f, 0.01f);
  const auto t0 = clk::now();
  r.loss = ex->train_step();
  r.step_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
  r.vmhwm_mb = current_peak_mb();
  if (!std::isfinite(r.loss)) throw std::runtime_error("real-size training step produced a non-finite loss");
  return r;
}

// One line for the log; ok is whether the numbers are sane (finite loss near ln(4) for a random 4-class head, or the InfoNCE scale for pairs).
inline std::string describe(const char* name, bool embed, int batch, int seq, const RealSizeResult& r, bool* ok) {
  char buf[480];
  std::snprintf(buf, sizeof buf, "e5-small size, %s %s, batch %d x seq %d%s: %.2fM trainable, forward %.0f ms, train step %.0f ms, loss %.3f, planner arena %.0f MB (forward-only %.0f MB, without buffer sharing %.0f MB), VmHWM %.0f MB",
                name, embed ? "embed" : "cls", batch, seq, embed ? " pairs" : "", static_cast<double>(r.trainable) / 1e6, r.forward_ms, r.step_ms, r.loss, r.arena_mb, r.fwd_arena_mb, r.naive_mb, r.vmhwm_mb);
  if (ok) *ok = std::isfinite(r.loss) && r.loss > 0.0 && r.loss < (embed ? 6.0 : 3.0);
  return buf;
}

}  // namespace rs

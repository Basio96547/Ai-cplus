#include "train/optimizer.h"

#include <cmath>

namespace aic {

namespace {

std::vector<std::vector<float>> zero_state(const Program& p) {
  std::vector<std::vector<float>> s;
  for (auto& pg : p.param_grads) s.emplace_back(static_cast<size_t>(numel_of(p.graph.node(pg.first).shape)), 0.0f);
  return s;
}

class SGD final : public Optimizer {
 public:
  SGD(const Program& p, SGDConfig c) : cfg_(c), vel_(zero_state(p)) {}
  void update(size_t slot, float* w, const float* g, size_t n) override {
    float* v = vel_[slot].data();
    for (size_t i = 0; i < n; ++i) {
      const float grad = g[i] + cfg_.weight_decay * w[i];
      v[i] = cfg_.momentum * v[i] + grad;
      w[i] -= cfg_.lr * v[i];
    }
  }
 private:
  SGDConfig cfg_;
  std::vector<std::vector<float>> vel_;
};

class AdamW final : public Optimizer {
 public:
  AdamW(const Program& p, AdamWConfig c) : cfg_(c), m_(zero_state(p)), v_(zero_state(p)) {}
  void begin_step() override { ++t_; }
  void update(size_t slot, float* w, const float* g, size_t n) override {
    float* m = m_[slot].data();
    float* v = v_[slot].data();
    const float bc1 = 1.0f - std::pow(cfg_.beta1, static_cast<float>(t_));
    const float bc2 = 1.0f - std::pow(cfg_.beta2, static_cast<float>(t_));
    for (size_t i = 0; i < n; ++i) {
      m[i] = cfg_.beta1 * m[i] + (1.0f - cfg_.beta1) * g[i];
      v[i] = cfg_.beta2 * v[i] + (1.0f - cfg_.beta2) * g[i] * g[i];
      w[i] -= cfg_.lr * (m[i] / bc1 / (std::sqrt(v[i] / bc2) + cfg_.eps) + cfg_.weight_decay * w[i]);  // decoupled decay
    }
  }
 private:
  AdamWConfig cfg_;
  std::vector<std::vector<float>> m_, v_;
  long t_ = 0;
};

}  // namespace

std::unique_ptr<Optimizer> make_sgd(const Program& p, SGDConfig c) { return std::make_unique<SGD>(p, c); }
std::unique_ptr<Optimizer> make_adamw(const Program& p, AdamWConfig c) { return std::make_unique<AdamW>(p, c); }

float train_step(Executor& ex, Optimizer& opt) {
  ex.run();
  opt.begin_step();
  const auto& pgs = ex.program().param_grads;
  for (size_t i = 0; i < pgs.size(); ++i) {
    Tensor& w = ex.param(pgs[i].first);
    opt.update(i, w.data(), ex.value(pgs[i].second), w.numel());
  }
  return ex.loss();
}

}  // namespace aic

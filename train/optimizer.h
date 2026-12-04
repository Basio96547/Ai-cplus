#pragma once
#include <cstddef>
#include <vector>

#include "runtime/executor.h"

namespace aic {

struct SGDConfig { float lr = 0.1f; float momentum = 0.0f; float weight_decay = 0.0f; };
struct AdamWConfig { float lr = 1e-3f; float beta1 = 0.9f; float beta2 = 0.999f; float eps = 1e-8f; float weight_decay = 0.01f; };

// Optimizer state is allocated once from the program's parameter list.
class Optimizer {
 public:
  virtual ~Optimizer() = default;
  // Updates `w` in place from gradient `g`; `slot` is the index of the parameter.
  virtual void update(size_t slot, float* w, const float* g, size_t n) = 0;
  virtual void begin_step() {}
};

std::unique_ptr<Optimizer> make_sgd(const Program& p, SGDConfig cfg);
std::unique_ptr<Optimizer> make_adamw(const Program& p, AdamWConfig cfg);

// One training step: run forward+backward, then apply the optimizer to every trainable param.
float train_step(Executor& ex, Optimizer& opt);

}  // namespace aic

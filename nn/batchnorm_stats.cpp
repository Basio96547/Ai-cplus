#include "nn/batchnorm_stats.h"

#include <cmath>
#include <stdexcept>

namespace aic::nn {

void update_running_stats(Tensor& running_mean, Tensor& running_var, const float* stats, float momentum) {
  if (running_mean.rank() != 1 || !running_mean.same_shape(running_var))
    throw std::invalid_argument("update_running_stats: running_mean and running_var must both have shape [C]");
  if (!stats) throw std::invalid_argument("update_running_stats: no statistics given");
  if (!(momentum >= 0.0f && momentum <= 1.0f)) throw std::invalid_argument("update_running_stats: momentum must be in [0,1]");
  const size_t C = running_mean.numel();
  for (size_t c = 0; c < C; ++c) {
    running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * stats[c];
    running_var[c] = (1.0f - momentum) * running_var[c] + momentum * stats[C + c];
  }
}

}  // namespace aic::nn

#pragma once
// Running statistics of batch normalisation in train mode.
//
// Graph::batchnorm2d_train(x, gamma, beta, eps, &stats) returns y and a second node `stats` ([2,C]: batch mean in
// row 0, UNBIASED batch variance in row 1). The graph itself never changes the running statistics (it stays pure
// and static); the host does, once per step, after run():
//
//   Program p = compile(g, loss, {stats_node});                       // keep the stats readable
//   ex.run();
//   nn::update_running_stats(ex.param(running_mean), ex.param(running_var), ex.value(stats_node), 0.1f);
//
// The updated running_mean / running_var are ordinary non-trainable params, so the same graph, built with
// Graph::batchnorm2d(x, gamma, beta, running_mean, running_var), is the inference / frozen-statistics model. On
// the GPU read the stats with AdrenoExecutor::read(stats_node) and write back with set_param.
#include "core/tensor.h"

namespace aic::nn {

// running = (1 - momentum) * running + momentum * batch, like torch.nn.BatchNorm2d (momentum 0.1 by default).
// `stats` points to the [2,C] node value. Throws std::invalid_argument on a bad shape or momentum.
void update_running_stats(Tensor& running_mean, Tensor& running_var, const float* stats, float momentum = 0.1f);

}  // namespace aic::nn

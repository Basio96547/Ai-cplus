#pragma once
// The OpenCL side of engine/graph_runner.h: runs the program on the session's device (Adreno on a phone) with the session's
// graphics-friendly pacing. Frozen matmul weights live on the device as fp16 (see AdrenoExecutor); activations are fp32.
#include "engine/graph_runner.h"
#include "engine/runner.h"

namespace aic::engine {

RunnerFactory gpu_runner_factory(Session& session);  // the session must outlive every runner made from the factory

}  // namespace aic::engine

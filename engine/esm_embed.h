#pragma once
// ESM-2 / Nucleotide Transformer embeddings on the phone's GPU: the encoder graph of nn/esm.h run by the OpenCL executor
// (frozen weights kept as fp16 on the device, activations fp32). Everything else (tokenising, length buckets, long
// sequences, pooling, masked-marginal scoring) is the device-independent EsmEngine of engine/esm_engine.h.
#include <memory>
#include <string>

#include "engine/esm_engine.h"
#include "engine/runner.h"

namespace aic::engine {

// A backend that compiles every encoder graph for the session's OpenCL device with the session's pacing
// ("graphics-friendly mode"). The session must outlive every engine made with the backend.
EsmBackend esm_opencl_backend(Session& session);

// EsmEngine on the OpenCL device. Same interface; the weights are read from model_dir/model.safetensors once per compiled graph.
class EsmEmbedder : public EsmEngine {
 public:
  EsmEmbedder(Session& session, const std::string& model_dir, EsmOptions options = {}) : EsmEngine(model_dir, esm_opencl_backend(session), std::move(options)) {}
};

}  // namespace aic::engine

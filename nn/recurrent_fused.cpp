#include "nn/recurrent_fused.h"

#include <stdexcept>

namespace aic::nn {

FusedDir run_fused_direction(Graph&, const RnnConfig&, int, int, int, int, int, int, int, int, bool) {
  throw std::runtime_error("rnn: the fused implementation is not available");
}

}  // namespace aic::nn

#include "engine/esm_embed.h"

#include <stdexcept>

#include "backends/adreno/adreno_executor.h"

namespace aic::engine {

namespace {

class GpuDevice : public EsmDevice {
 public:
  GpuDevice(Program p, Session& s) : gpu_(std::move(p), *s.dev) { gpu_.set_pacing(s.pacing); }
  void set_param(int node, const Tensor& t) override { gpu_.set_param(node, t); }
  void set_input(int node, const Tensor& t) override { gpu_.set_input(node, t); }
  void run() override { gpu_.run(); }
  Tensor read(int node) override { return gpu_.read(node); }
  Tensor read_rows(int node, int64_t row0, int64_t rows) override { return gpu_.read_rows(node, row0, rows); }

 private:
  AdrenoExecutor gpu_;
};

}  // namespace

EsmBackend esm_opencl_backend(Session& session) {
  if (!session.dev) throw std::runtime_error("esm: no OpenCL device in the session");
  EsmBackend b;
  b.name = "opencl";
  b.align_floats = AdrenoExecutor::program_alignment_floats(*session.dev);
  Session* s = &session;
  b.make = [s](Program p) { return std::unique_ptr<EsmDevice>(new GpuDevice(std::move(p), *s)); };
  return b;
}

}  // namespace aic::engine

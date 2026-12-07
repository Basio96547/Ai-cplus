#include "backends/adreno/cl_api.h"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace aic::cl {

extern const char* const kKernelSource;  // kernels_src.cpp
extern const char* const kTensorKernelSource;  // ---- tensor ---- kernels_tensor_src.cpp
const char* conv_kernel_source();        // kernels_conv_src.cpp (convolution family)
extern const char* const kIndexKernelSource;  // kernels_index_src.cpp (gather / scatter / segment ops)
extern const char* const kKernelSourceVision;  // kernels_vision_src.cpp (pooling / norm / resampling)
extern const char* const kLossKernelSource;  // kernels_loss_src.cpp (---- loss ----)
extern const char* const kCtcKernelSource;  // kernels_ctc_src.cpp (---- ctc ----)
extern const char* const kRnnKernelSource;  // kernels_rnn_src.cpp (---- rnn ----)
extern const char* const kXAttnKernelSource;  // kernels_xattn_src.cpp (---- xattn ----)
extern const char* const kEncoderKernelSource;  // kernels_encoder_src.cpp (encoder backward; uses LNW / WG / MAXD / wg_sum of kKernelSource)
extern const char* const kDiagKernelSource;  // kernels_diag_src.cpp (device self-test kernels, built only when AIC_DIAG_KERNELS is set)

namespace {
void check(cl_int e, const char* what) {
  if (e != 0) throw std::runtime_error(std::string("OpenCL error ") + std::to_string(e) + " in " + what);
}
constexpr cl_uint kDevType = 0x1000, kDevName = 0x102B, kDevAlign = 0x1008, kBuildLog = 0x1183;
constexpr cl_bitfield kAll = 0xFFFFFFFF, kGpu = 4, kRW = 1;

Api load_api(void*& handle) {
  const char* paths[] = {"libOpenCL.so", "/vendor/lib64/libOpenCL.so", "/system/vendor/lib64/libOpenCL.so",
                         "/system/lib64/libOpenCL.so", "libOpenCL.so.1"};
  std::string tried;
  for (const char* p : paths) {
    handle = dlopen(p, RTLD_NOW);
    if (handle) break;
    tried += std::string("\n  ") + p + ": " + dlerror();
  }
  if (!handle) throw std::runtime_error("no OpenCL library could be loaded:" + tried);
  Api a{};
  auto sym = [&](const char* n) { void* s = dlsym(handle, n); if (!s) throw std::runtime_error(std::string("missing OpenCL symbol ") + n); return s; };
#define BIND(f, n) a.f = reinterpret_cast<decltype(a.f)>(sym(n))
  BIND(GetPlatformIDs, "clGetPlatformIDs"); BIND(GetDeviceIDs, "clGetDeviceIDs"); BIND(GetDeviceInfo, "clGetDeviceInfo");
  BIND(CreateContext, "clCreateContext"); BIND(CreateQueue, "clCreateCommandQueue"); BIND(CreateBuffer, "clCreateBuffer");
  BIND(CreateSubBuffer, "clCreateSubBuffer"); BIND(CreateProgram, "clCreateProgramWithSource"); BIND(Build, "clBuildProgram");
  BIND(BuildInfo, "clGetProgramBuildInfo"); BIND(CreateKernel, "clCreateKernel"); BIND(KernelWGInfo, "clGetKernelWorkGroupInfo"); BIND(SetArg, "clSetKernelArg");
  BIND(Enqueue, "clEnqueueNDRangeKernel"); BIND(Read, "clEnqueueReadBuffer"); BIND(Write, "clEnqueueWriteBuffer");
  BIND(Finish, "clFinish"); BIND(Flush, "clFlush"); BIND(Marker, "clEnqueueMarkerWithWaitList"); BIND(EventInfo, "clGetEventInfo"); BIND(ReleaseEvent, "clReleaseEvent"); BIND(ReleaseMem, "clReleaseMemObject"); BIND(ReleaseKernel, "clReleaseKernel");
  BIND(ReleaseProgram, "clReleaseProgram"); BIND(ReleaseQueue, "clReleaseCommandQueue"); BIND(ReleaseContext, "clReleaseContext");
#undef BIND
  return a;
}
}  // namespace

const Api& Api::get() {
  static void* handle = nullptr;
  static const Api api = load_api(handle);
  return api;
}

Device::Device() {
  const Api& a = Api::get();
  cl_uint np = 0;
  check(a.GetPlatformIDs(0, nullptr, &np), "clGetPlatformIDs");
  std::vector<cl_platform_id> plats(np);
  a.GetPlatformIDs(np, plats.data(), nullptr);
  for (cl_platform_id p : plats) {  // prefer a GPU, otherwise take any device
    cl_uint nd = 0;
    if (a.GetDeviceIDs(p, kAll, 0, nullptr, &nd) != 0 || nd == 0) continue;
    std::vector<cl_device_id> ds(nd);
    a.GetDeviceIDs(p, kAll, nd, ds.data(), nullptr);
    for (cl_device_id d : ds) {
      cl_bitfield t = 0;
      a.GetDeviceInfo(d, kDevType, sizeof t, &t, nullptr);
      if (!dev_ || (t & kGpu)) dev_ = d;
      if (t & kGpu) break;
    }
    if (dev_) { plat_ = p; break; }
  }
  if (!dev_) throw std::runtime_error("no OpenCL device found");
  char nm[256] = {};
  a.GetDeviceInfo(dev_, kDevName, sizeof nm - 1, nm, nullptr);
  name_ = nm;
  char drv[256] = {};
  a.GetDeviceInfo(dev_, 0x102D /*CL_DRIVER_VERSION*/, sizeof drv - 1, drv, nullptr);
  driver_ = drv;
  cl_uint bits = 0;
  a.GetDeviceInfo(dev_, kDevAlign, sizeof bits, &bits, nullptr);
  // The reported value is in bits; some drivers report nonsense, so never go below 256 B.
  align_bytes_ = std::max<size_t>(256, bits / 8);
  cl_ulong maxa = 0;
  a.GetDeviceInfo(dev_, 0x1010 /*CL_DEVICE_MAX_MEM_ALLOC_SIZE*/, sizeof maxa, &maxa, nullptr);
  max_alloc_ = static_cast<size_t>(maxa);
  // AIC_MAX_ALLOC_MB=1024 makes a PC device report the single-allocation cap of a phone (Adreno 830: 1 GiB), so the tests can exercise the
  // refusals and the batch-halving fallbacks that only a phone triggers. Only ever lowers the limit.
  if (const char* cap = std::getenv("AIC_MAX_ALLOC_MB")) {
    const long long mb = std::atoll(cap);
    if (mb > 0 && static_cast<unsigned long long>(mb) << 20 < max_alloc_) max_alloc_ = static_cast<size_t>(mb) << 20;
  }
  cl_int err = 0;
  // Ask the driver for a LOW priority context (cl_qcom_priority_hint) so the display/other apps win
  // GPU arbitration against training. Property ids are from Qualcomm's cl_ext_qcom.h as remembered;
  // an unknown property makes clCreateContext fail, in which case we fall back to a plain context.
  const char* pr = std::getenv("AIC_GPU_PRIORITY");
  const bool want_low = !(pr && std::string(pr) == "normal");
  ctx_ = nullptr;
  if (want_low) {
    const intptr_t props[] = {0x1084 /*CL_CONTEXT_PLATFORM*/, reinterpret_cast<intptr_t>(plat_), 0x40C9 /*CL_CONTEXT_PRIORITY_HINT_QCOM*/,
                              0x40CC /*CL_PRIORITY_HINT_LOW_QCOM*/, 0};
    cl_int perr = 0;
    ctx_ = plat_ ? a.CreateContext(props, 1, &dev_, nullptr, nullptr, &perr) : nullptr;
    if (ctx_ && perr == 0) priority_ = "low"; else { ctx_ = nullptr; priority_ = "normal (low priority rejected by driver)"; }
  }
  if (!ctx_) {
    ctx_ = a.CreateContext(nullptr, 1, &dev_, nullptr, nullptr, &err);
    check(err, "clCreateContext");
  }
  q_ = a.CreateQueue(ctx_, dev_, 0, &err);
  check(err, "clCreateCommandQueue");
  // one program from every kernel source (each family's kernels carry their own prefix, all names are unique)
  std::vector<const char*> srcs = {kKernelSource, kTensorKernelSource /* tensor */, conv_kernel_source() /* conv */, kIndexKernelSource /* index */, kKernelSourceVision /* vision */, kLossKernelSource /* loss */, kCtcKernelSource /* ctc */, kRnnKernelSource /* rnn */, kXAttnKernelSource /* xattn */, kEncoderKernelSource /* encoder backward */};
  if (std::getenv("AIC_DIAG_KERNELS")) srcs.push_back(kDiagKernelSource);  // tests/test_gpu_determinism.cpp: variants of the reduction kernels
  std::vector<size_t> lens(srcs.size());
  for (size_t i = 0; i < srcs.size(); ++i) lens[i] = std::strlen(srcs[i]);
  prog_ = a.CreateProgram(ctx_, static_cast<cl_uint>(srcs.size()), srcs.data(), lens.data(), &err);
  check(err, "clCreateProgramWithSource");
  // AIC_CL_BUILD_OPTIONS (e.g. -cl-opt-disable) lets a test tell a compiler problem from a kernel problem
  const char* build_opts = std::getenv("AIC_CL_BUILD_OPTIONS");
  if (a.Build(prog_, 1, &dev_, build_opts ? build_opts : "", nullptr, nullptr) != 0) {
    std::string log(16384, '\0');
    a.BuildInfo(prog_, dev_, kBuildLog, log.size(), log.data(), nullptr);
    throw std::runtime_error("kernel build failed: " + log);
  }
}

Device::~Device() {
  const Api& a = Api::get();
  for (auto& [n, k] : kernels_) a.ReleaseKernel(k);
  if (prog_) a.ReleaseProgram(prog_);
  if (q_) a.ReleaseQueue(q_);
  if (ctx_) a.ReleaseContext(ctx_);
}

cl_mem Device::alloc(size_t bytes) {
  cl_int err = 0;
  cl_mem m = Api::get().CreateBuffer(ctx_, kRW, bytes ? bytes : 4, nullptr, &err);
  check(err, "clCreateBuffer");
  return m;
}

cl_mem Device::sub_buffer(cl_mem parent, size_t off, size_t bytes) {
  if (off % align_bytes_) throw std::runtime_error("sub-buffer offset violates device alignment");
  struct { size_t origin, size; } region{off, bytes ? bytes : 4};
  cl_int err = 0;
  cl_mem m = Api::get().CreateSubBuffer(parent, kRW, 0x1220 /*CL_BUFFER_CREATE_TYPE_REGION*/, &region, &err);
  check(err, "clCreateSubBuffer");
  return m;
}

void Device::release(cl_mem m) { if (m) Api::get().ReleaseMem(m); }
void Device::write(cl_mem m, const void* src, size_t bytes) { if (!bytes) return; check(Api::get().Write(q_, m, 1, 0, bytes, src, 0, nullptr, nullptr), "write"); }
void Device::read(cl_mem m, void* dst, size_t bytes, size_t offset) { finish(); if (!bytes) return; check(Api::get().Read(q_, m, 1, offset, bytes, dst, 0, nullptr, nullptr), "read"); }
void Device::finish() {
  const Api& a = Api::get();
  static const bool spin = std::getenv("AIC_SPIN_WAIT") != nullptr;
  cl_event ev = nullptr;
  if (spin || a.Marker(q_, 0, nullptr, &ev) != 0 || !ev) { check(a.Finish(q_), "clFinish"); return; }
  a.Flush(q_);
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    cl_int status = 1;
    a.EventInfo(ev, 0x11D3 /*CL_EVENT_COMMAND_EXECUTION_STATUS*/, sizeof status, &status, nullptr);
    if (status <= 0) break;  // CL_COMPLETE (0) or an error code (<0): either way the wait is over
    const double waited_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long>(std::min(2000.0, std::max(50.0, waited_us / 10)))));
  }
  a.ReleaseEvent(ev);
  check(a.Finish(q_), "clFinish");  // already complete: returns at once, surfaces any deferred error
}

cl_kernel Device::kernel(const char* name) {
  auto it = kernels_.find(name);
  if (it == kernels_.end()) {
    cl_int err = 0;
    cl_kernel k = Api::get().CreateKernel(prog_, name, &err);
    if (err) throw std::runtime_error(std::string("clCreateKernel failed for ") + name);
    it = kernels_.emplace(name, k).first;
  }
  return it->second;
}

Device::KernelLimits Device::kernel_limits(const char* name) {
  KernelLimits k;
  size_t v = 0;
  const cl_kernel kern = kernel(name);
  if (Api::get().KernelWGInfo(kern, dev_, 0x11B0 /*CL_KERNEL_WORK_GROUP_SIZE*/, sizeof v, &v, nullptr) == 0) k.max_group = v;
  v = 0;
  if (Api::get().KernelWGInfo(kern, dev_, 0x11B3 /*CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE*/, sizeof v, &v, nullptr) == 0) k.preferred_multiple = v;
  return k;
}

void Device::launch(const char* name, std::initializer_list<Arg> args, std::vector<size_t> global, std::vector<size_t> local,
                    std::vector<size_t> offset) {
  const Api& a = Api::get();
  for (size_t g : global) if (g == 0) return;  // empty tensors: a zero-sized NDRange is an OpenCL error, and there is nothing to compute
  ++launches_;
  const cl_kernel kern = kernel(name);
  cl_uint idx = 0;
  for (const Arg& g : args) {
    cl_int e = 0;
    if (g.kind == Arg::Mem) e = a.SetArg(kern, idx++, sizeof(cl_mem), &g.m);
    else if (g.kind == Arg::Int) e = a.SetArg(kern, idx++, sizeof(int), &g.i);
    else e = a.SetArg(kern, idx++, sizeof(float), &g.f);
    check(e, name);
  }
  check(a.Enqueue(q_, kern, static_cast<cl_uint>(global.size()), offset.empty() ? nullptr : offset.data(), global.data(), local.empty() ? nullptr : local.data(), 0, nullptr, nullptr), name);
}

}  // namespace aic::cl

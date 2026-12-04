// Phase 2 / plan section 11: what does this phone's OpenCL actually offer, and how fast is it?
// Loads libOpenCL at run time with dlopen, so it needs no OpenCL headers and no linking.
//   build: clang++ -std=c++20 -O2 -I. tools/clprobe.cpp backends/cpu/kernels.cpp -o clprobe -ldl
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "backends/cpu/kernels.h"

// ---- minimal OpenCL ABI -------------------------------------------------------------
using cl_int = int32_t; using cl_uint = uint32_t; using cl_ulong = uint64_t; using cl_bool = cl_uint;
using cl_bitfield = cl_ulong; using cl_platform_id = void*; using cl_device_id = void*;
using cl_context = void*; using cl_command_queue = void*; using cl_mem = void*;
using cl_program = void*; using cl_kernel = void*; using cl_event = void*;
enum : cl_uint {
  PLATFORM_VERSION = 0x0901, PLATFORM_NAME = 0x0902, PLATFORM_VENDOR = 0x0903,
  DEV_TYPE = 0x1000, DEV_CU = 0x1002, DEV_MAX_WG = 0x1004, DEV_CLOCK = 0x100C, DEV_MAX_ALLOC = 0x1010,
  DEV_GLOBAL_MEM = 0x101F, DEV_LOCAL_MEM = 0x1023, DEV_NAME = 0x102B, DEV_VENDOR = 0x102C,
  DEV_DRIVER = 0x102D, DEV_VERSION = 0x102F, DEV_EXT = 0x1030, DEV_HALF_FP = 0x1033, DEV_CVERSION = 0x103D,
  BUILD_LOG = 0x1183, PROF_START = 0x1282, PROF_END = 0x1283,
};
constexpr cl_bitfield DEV_ALL = 0xFFFFFFFF, DEV_GPU = 4, MEM_RW = 1, MEM_RO = 4, MEM_COPY = 32, Q_PROFILE = 2;

struct CL {
  void* h = nullptr;
  cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
  cl_int (*GetPlatformInfo)(cl_platform_id, cl_uint, size_t, void*, size_t*);
  cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
  cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
  cl_context (*CreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
  cl_command_queue (*CreateQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*);
  cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*);
  cl_program (*CreateProgram)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
  cl_int (*Build)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
  cl_int (*BuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
  cl_kernel (*CreateKernel)(cl_program, const char*, cl_int*);
  cl_int (*SetArg)(cl_kernel, cl_uint, size_t, const void*);
  cl_int (*Enqueue)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
  cl_int (*Read)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
  cl_int (*Finish)(cl_command_queue);
  cl_int (*EventInfo)(cl_event, cl_uint, size_t, void*, size_t*);
};

static bool load(CL& c) {
  const char* paths[] = {"libOpenCL.so", "/vendor/lib64/libOpenCL.so", "/system/vendor/lib64/libOpenCL.so",
                         "/system/lib64/libOpenCL.so", "/vendor/lib/libOpenCL.so", "libOpenCL.so.1"};
  for (const char* p : paths) {
    c.h = dlopen(p, RTLD_NOW);
    if (c.h) { std::printf("loaded OpenCL library: %s\n", p); break; }
    std::printf("  (not loadable: %s -> %s)\n", p, dlerror());
  }
  if (!c.h) return false;
  auto sym = [&](const char* n) { void* s = dlsym(c.h, n); if (!s) std::printf("missing symbol %s\n", n); return s; };
#define BIND(field, name) c.field = reinterpret_cast<decltype(c.field)>(sym(name))
  BIND(GetPlatformIDs, "clGetPlatformIDs"); BIND(GetPlatformInfo, "clGetPlatformInfo");
  BIND(GetDeviceIDs, "clGetDeviceIDs"); BIND(GetDeviceInfo, "clGetDeviceInfo");
  BIND(CreateContext, "clCreateContext"); BIND(CreateQueue, "clCreateCommandQueue");
  BIND(CreateBuffer, "clCreateBuffer"); BIND(CreateProgram, "clCreateProgramWithSource");
  BIND(Build, "clBuildProgram"); BIND(BuildInfo, "clGetProgramBuildInfo"); BIND(CreateKernel, "clCreateKernel");
  BIND(SetArg, "clSetKernelArg"); BIND(Enqueue, "clEnqueueNDRangeKernel"); BIND(Read, "clEnqueueReadBuffer");
  BIND(Finish, "clFinish"); BIND(EventInfo, "clGetEventProfilingInfo");
#undef BIND
  return c.GetPlatformIDs && c.GetDeviceIDs && c.CreateContext && c.CreateQueue && c.Enqueue;
}

static std::string dev_str(CL& c, cl_device_id d, cl_uint what) {
  size_t n = 0; c.GetDeviceInfo(d, what, 0, nullptr, &n);
  std::string s(n, '\0'); c.GetDeviceInfo(d, what, n, s.data(), nullptr);
  while (!s.empty() && s.back() == '\0') s.pop_back();
  return s;
}
template <class T> static T dev_num(CL& c, cl_device_id d, cl_uint what) { T v{}; c.GetDeviceInfo(d, what, sizeof v, &v, nullptr); return v; }
static bool has_ext(const std::string& all, const char* e) { return (" " + all + " ").find(std::string(" ") + e + " ") != std::string::npos; }

// ---- benchmark kernels ------------------------------------------------------------------
// Variant 0: classic 16x16 tiles in local memory, one output per work-item (baseline).
// Variants 1..: register-blocked 4x4 outputs per work-item with vector loads and no local memory.
// A is passed transposed (At[k][m]) so both operands load as contiguous vectors; in training this
// is free because the backward pass already needs op(A) with a transpose flag.
static const char* kTiled = R"CLC(
#define TS 16
__kernel void gemm(const int N, __global const T* A, __global const T* B, __global T* C) {
  const int r = get_local_id(1), c = get_local_id(0);
  const int gr = get_global_id(1), gc = get_global_id(0);
  __local T As[TS][TS]; __local T Bs[TS][TS];
  T acc = 0;
  for (int t = 0; t < N / TS; ++t) {
    As[r][c] = A[gr * N + t * TS + c];
    Bs[r][c] = B[(t * TS + r) * N + gc];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < TS; ++k) acc += As[r][k] * Bs[k][c];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  C[gr * N + gc] = acc;
}
)CLC";

static const char* kBlocked = R"CLC(
// Each work-item computes ROWS x 4 outputs: ROWS float4 accumulators, one B vector per k.
__kernel void gemm(const int N, __global const T* At, __global const T* B, __global T* C) {
  const int col = get_global_id(0), row = get_global_id(1);
  ACC4 c[ROWS];
  #pragma unroll
  for (int i = 0; i < ROWS; ++i) c[i] = (ACC4)(0);
  for (int k = 0; k < N; ++k) {
    const ACC4 b = TO_ACC4(vload4(col, B + (size_t)k * N));
    #pragma unroll
    for (int q = 0; q < ROWS / 4; ++q) {
      const ACC4 a = TO_ACC4(vload4(row * (ROWS / 4) + q, At + (size_t)k * N));
      c[4 * q + 0] += a.s0 * b; c[4 * q + 1] += a.s1 * b; c[4 * q + 2] += a.s2 * b; c[4 * q + 3] += a.s3 * b;
    }
  }
  #pragma unroll
  for (int i = 0; i < ROWS; ++i) vstore4(FROM_ACC4(c[i]), col, C + (size_t)(ROWS * row + i) * N);
}
)CLC";

struct Variant {
  const char* name;
  bool half_io;        // buffers hold fp16
  bool half_acc;       // accumulate in fp16 (else fp32)
  bool blocked;        // register-blocked kernel (ROWS x 4 outputs per work-item)
  int rows;            // ROWS (4 or 8) for blocked kernels
  size_t lx, ly;       // work-group size
  double tol;
};

static std::string variant_source(const Variant& v) {
  std::string s;
  if (v.half_io) s += "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n";
  s += v.half_io ? "typedef half T;\n" : "typedef float T;\n";
  if (v.blocked) {
    s += "#define ROWS " + std::to_string(v.rows) + "\n";
    s += v.half_acc ? "typedef half ACC; typedef half4 ACC4;\n#define TO_ACC4(x) (x)\n#define FROM_ACC4(x) (x)\n"
        : v.half_io ? "typedef float ACC; typedef float4 ACC4;\n#define TO_ACC4(x) convert_float4(x)\n#define FROM_ACC4(x) convert_half4(x)\n"
                    : "typedef float ACC; typedef float4 ACC4;\n#define TO_ACC4(x) (x)\n#define FROM_ACC4(x) (x)\n";
  }
  return s + (v.blocked ? kBlocked : kTiled);
}

static uint16_t to_half(float f) {  // round-to-nearest-even float -> IEEE half (normal range is enough here)
  uint32_t x; std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u; int exp = static_cast<int>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t man = x & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t h = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
  if ((man & 0x1FFFu) > 0x1000u || ((man & 0x1FFFu) == 0x1000u && (h & 1))) ++h;
  return static_cast<uint16_t>(sign | h);
}
static float from_half(uint16_t h) {
  const int e = (h >> 10) & 31; const float m = static_cast<float>(h & 1023);
  float v = e == 0 ? std::ldexp(m, -24) : e == 31 ? INFINITY : std::ldexp(1024.0f + m, e - 25);
  return (h & 0x8000) ? -v : v;
}

static double run_variant(CL& c, cl_context ctx, cl_command_queue q, cl_device_id dev, const Variant& v, int N,
                        const std::vector<float>& A, const std::vector<float>& At, const std::vector<float>& B,
                        const std::vector<float>& ref) {
  cl_int err = 0;
  const std::string src_s = variant_source(v);
  const char* src = src_s.c_str(); size_t len = src_s.size();
  cl_program prog = c.CreateProgram(ctx, 1, &src, &len, &err);
  if (c.Build(prog, 1, &dev, "", nullptr, nullptr) != 0) {
    std::string log(4096, '\0'); c.BuildInfo(prog, dev, BUILD_LOG, log.size(), log.data(), nullptr);
    std::printf("  %-34s build failed: %s\n", v.name, log.c_str()); return 0;
  }
  cl_kernel k = c.CreateKernel(prog, "gemm", &err);
  const size_t elt = v.half_io ? 2 : 4, count = static_cast<size_t>(N) * N;
  const std::vector<float>& left = v.blocked ? At : A;
  std::vector<uint16_t> ha(count), hb(count);
  if (v.half_io) for (size_t i = 0; i < count; ++i) { ha[i] = to_half(left[i]); hb[i] = to_half(B[i]); }
  cl_mem ba = c.CreateBuffer(ctx, MEM_RO | MEM_COPY, count * elt, v.half_io ? static_cast<void*>(ha.data()) : const_cast<float*>(left.data()), &err);
  cl_mem bb = c.CreateBuffer(ctx, MEM_RO | MEM_COPY, count * elt, v.half_io ? static_cast<void*>(hb.data()) : const_cast<float*>(B.data()), &err);
  cl_mem bc = c.CreateBuffer(ctx, MEM_RW, count * elt, nullptr, &err);
  const cl_int n = N;
  c.SetArg(k, 0, sizeof n, &n); c.SetArg(k, 1, sizeof ba, &ba); c.SetArg(k, 2, sizeof bb, &bb); c.SetArg(k, 3, sizeof bc, &bc);
  const size_t g[2] = {v.blocked ? static_cast<size_t>(N) / 4 : static_cast<size_t>(N),
                       v.blocked ? static_cast<size_t>(N / v.rows) : static_cast<size_t>(N)},
               l[2] = {v.lx, v.ly};
  double best = 1e30;
  for (int it = 0; it < 8; ++it) {  // first run warms up / compiles lazily
    cl_event ev = nullptr;
    if (c.Enqueue(q, k, 2, nullptr, g, l, 0, nullptr, &ev) != 0) { std::printf("  %-34s enqueue failed\n", v.name); return 0; }
    c.Finish(q);
    cl_ulong t0 = 0, t1 = 0; c.EventInfo(ev, PROF_START, 8, &t0, nullptr); c.EventInfo(ev, PROF_END, 8, &t1, nullptr);
    if (it > 0) best = std::min(best, static_cast<double>(t1 - t0) * 1e-9);
  }
  std::vector<uint16_t> rh(v.half_io ? count : 0); std::vector<float> rf(v.half_io ? 0 : count);
  c.Read(q, bc, 1, 0, count * elt, v.half_io ? static_cast<void*>(rh.data()) : rf.data(), 0, nullptr, nullptr);
  double worst = 0;
  for (size_t i = 0; i < count; i += 97) {
    const double got = v.half_io ? from_half(rh[i]) : rf[i];
    worst = std::max(worst, std::fabs(got - ref[i]) / std::max(1.0, std::fabs(static_cast<double>(ref[i]))));
  }
  std::printf("  %-34s %7.1f GFLOP/s (%6.2f ms)  max rel err %.1e %s\n", v.name, 2.0 * N * N * N / best * 1e-9, best * 1e3,
              worst, worst < v.tol ? "[ok]" : "[MISMATCH]");
  return worst < v.tol ? 2.0 * N * N * N / best * 1e-9 : 0.0;
}

int main() {
  std::printf("== aicplus OpenCL probe ==\n");
  CL c;
  if (!load(c)) {
    std::printf("\nCould not load an OpenCL library.\nIf the paths above were refused by Android's linker, try the Termux driver bridge:\n"
                "  pkg install opencl-vendor-driver ocl-icd\n"
                "and run again. Please send me this whole output.\n");
    return 1;
  }
  cl_uint np = 0; c.GetPlatformIDs(0, nullptr, &np);
  std::printf("platforms: %u\n", np);
  std::vector<cl_platform_id> plats(np); c.GetPlatformIDs(np, plats.data(), nullptr);
  cl_device_id pick = nullptr; cl_platform_id pick_p = nullptr;
  for (cl_platform_id p : plats) {
    char buf[256] = {};
    c.GetPlatformInfo(p, PLATFORM_NAME, sizeof buf, buf, nullptr); std::printf("\nplatform: %s\n", buf);
    c.GetPlatformInfo(p, PLATFORM_VERSION, sizeof buf, buf, nullptr); std::printf("  version: %s\n", buf);
    cl_uint nd = 0; c.GetDeviceIDs(p, DEV_ALL, 0, nullptr, &nd);
    std::vector<cl_device_id> devs(nd); c.GetDeviceIDs(p, DEV_ALL, nd, devs.data(), nullptr);
    for (cl_device_id d : devs) {
      const std::string ext = dev_str(c, d, DEV_EXT);
      const cl_bitfield type = dev_num<cl_bitfield>(c, d, DEV_TYPE);
      std::printf("  device: %s (%s)\n", dev_str(c, d, DEV_NAME).c_str(), type & DEV_GPU ? "GPU" : "other");
      std::printf("    vendor: %s | driver: %s\n", dev_str(c, d, DEV_VENDOR).c_str(), dev_str(c, d, DEV_DRIVER).c_str());
      std::printf("    %s | %s\n", dev_str(c, d, DEV_VERSION).c_str(), dev_str(c, d, DEV_CVERSION).c_str());
      std::printf("    compute units: %u @ %u MHz | max work-group: %zu | local mem: %llu KiB\n", dev_num<cl_uint>(c, d, DEV_CU),
                  dev_num<cl_uint>(c, d, DEV_CLOCK), dev_num<size_t>(c, d, DEV_MAX_WG), (unsigned long long)dev_num<cl_ulong>(c, d, DEV_LOCAL_MEM) / 1024);
      std::printf("    global mem: %.2f GiB | max single alloc: %.2f GiB\n", dev_num<cl_ulong>(c, d, DEV_GLOBAL_MEM) / 1073741824.0,
                  dev_num<cl_ulong>(c, d, DEV_MAX_ALLOC) / 1073741824.0);
      const char* want[] = {"cl_khr_fp16", "cl_khr_subgroups", "cl_khr_global_int32_base_atomics", "cl_khr_int64_base_atomics",
                            "cl_khr_integer_dot_product", "cl_qcom_ml_ops", "cl_qcom_recordable_queues", "cl_qcom_dmabuf_host_ptr",
                            "cl_qcom_android_ahardwarebuffer_host_ptr", "cl_qcom_ext_host_ptr", "cl_qcom_perf_hint", "cl_qcom_priority_hint"};
      std::printf("    key extensions:\n");
      for (const char* e : want) std::printf("      %-42s %s\n", e, has_ext(ext, e) ? "yes" : "no");
      std::printf("    all cl_qcom_* extensions:");
      size_t pos = 0; bool any = false;
      while ((pos = ext.find("cl_qcom_", pos)) != std::string::npos) { size_t e = ext.find(' ', pos); std::printf(" %s", ext.substr(pos, e - pos).c_str()); pos = e == std::string::npos ? ext.size() : e; any = true; }
      std::printf("%s\n", any ? "" : " (none)");
      if (!pick || ((type & DEV_GPU) && !(dev_num<cl_bitfield>(c, pick, DEV_TYPE) & DEV_GPU))) { pick = d; pick_p = p; }
    }
  }
  if (!pick) { std::printf("no OpenCL devices found\n"); return 1; }
  (void)pick_p;
  std::printf("\n== benchmark on: %s ==\n", dev_str(c, pick, DEV_NAME).c_str());
  cl_int err = 0;
  cl_context ctx = c.CreateContext(nullptr, 1, &pick, nullptr, nullptr, &err);
  cl_command_queue q = c.CreateQueue(ctx, pick, Q_PROFILE, &err);
  if (!ctx || !q) { std::printf("could not create context/queue (err %d)\n", err); return 1; }
  const int N = 1024;
  std::vector<float> A(static_cast<size_t>(N) * N), B(A.size());
  uint32_t s = 12345; auto rnd = [&]() { s = s * 1664525u + 1013904223u; return (static_cast<float>(s >> 8) / 16777216.0f - 0.5f); };
  for (auto& v : A) v = rnd(); for (auto& v : B) v = rnd();
  std::vector<float> At(A.size()), ref(A.size());
  for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) At[static_cast<size_t>(j) * N + i] = A[static_cast<size_t>(i) * N + j];
  aic::cpu::k::gemm(A.data(), B.data(), ref.data(), N, N, N, false, false);
  const bool fp16 = has_ext(dev_str(c, pick, DEV_EXT), "cl_khr_fp16");
  std::vector<Variant> vs = {
      {"fp32 tiled-local 16x16 (baseline)", false, false, false, 4, 16, 16, 1e-3},
      {"fp32 4x4 wg16x16", false, false, true, 4, 16, 16, 1e-3},
      {"fp32 8x4 wg16x16", false, false, true, 8, 16, 16, 1e-3},
      {"fp32 8x4 wg32x8", false, false, true, 8, 32, 8, 1e-3},
  };
  if (fp16) {  // fp16 inputs, fp32 accumulation (the numerically safe choice); sweep tile and work-group shape
    for (int rows : {4, 8})
      for (auto [lx, ly] : {std::pair<size_t, size_t>{16, 16}, {32, 8}, {8, 32}, {32, 16}, {32, 32}, {64, 4}, {64, 8}}) {
        if (static_cast<size_t>(N / rows) % ly || static_cast<size_t>(N / 4) % lx) continue;
        static std::vector<std::string> names; names.reserve(64);
        names.push_back("fp16-in fp32-acc " + std::to_string(rows) + "x4 wg" + std::to_string(lx) + "x" + std::to_string(ly));
        vs.push_back({names.back().c_str(), true, false, true, rows, lx, ly, 2e-2});
      }
  } else std::printf("  fp16 variants skipped: cl_khr_fp16 not available\n");
  std::printf("  matrix size %dx%d\n", N, N);
  double best_g = 0; const Variant* best_v = nullptr;
  for (const Variant& v : vs) { const double g = run_variant(c, ctx, q, pick, v, N, A, At, B, ref); if (g > best_g) { best_g = g; best_v = &v; } }
  if (best_v) {
    std::printf("\n  best at %d: %s (%.1f GFLOP/s). Scaling check at larger sizes:\n", N, best_v->name, best_g);
    for (int N2 : {512, 2048}) {
      std::vector<float> A2(static_cast<size_t>(N2) * N2), B2(A2.size()), At2(A2.size()), ref2(A2.size());
      for (auto& x : A2) x = rnd(); for (auto& x : B2) x = rnd();
      for (int i = 0; i < N2; ++i) for (int j = 0; j < N2; ++j) At2[static_cast<size_t>(j) * N2 + i] = A2[static_cast<size_t>(i) * N2 + j];
      aic::cpu::k::gemm(A2.data(), B2.data(), ref2.data(), N2, N2, N2, false, false);
      std::printf("  N=%d:", N2); run_variant(c, ctx, q, pick, *best_v, N2, A2, At2, B2, ref2);
    }
  }
  // CPU reference speed on the same kernel code the tests use (single thread, naive)
  const int M = 256; std::vector<float> cc(static_cast<size_t>(M) * M), a2(cc.size(), 0.5f), b2(cc.size(), 0.5f);
  auto t0 = std::chrono::steady_clock::now(); aic::cpu::k::gemm(a2.data(), b2.data(), cc.data(), M, M, M, false, false);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("  CPU naive single-thread gemm %dx%d: %.2f GFLOP/s\n", M, M, 2.0 * M * M * M / sec * 1e-9);
  std::printf("\ndone. Please send me this whole output.\n");
  return 0;
}

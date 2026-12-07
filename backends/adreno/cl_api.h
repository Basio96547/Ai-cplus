#pragma once
// Minimal OpenCL host API loaded with dlopen: no OpenCL headers, no link-time dependency, and it
// can reach the vendor driver on Android (including from Termux, see scripts/run_gpu_tests.sh).
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace aic::cl {

using cl_int = int32_t; using cl_uint = uint32_t; using cl_ulong = uint64_t; using cl_bool = cl_uint;
using cl_bitfield = cl_ulong; using cl_platform_id = void*; using cl_device_id = void*;
using cl_context = void*; using cl_command_queue = void*; using cl_mem = void*;
using cl_program = void*; using cl_kernel = void*; using cl_event = void*;

struct Api {
  cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
  cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
  cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
  cl_context (*CreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
  cl_command_queue (*CreateQueue)(cl_context, cl_device_id, cl_bitfield, cl_int*);
  cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*);
  cl_mem (*CreateSubBuffer)(cl_mem, cl_bitfield, cl_uint, const void*, cl_int*);
  cl_program (*CreateProgram)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
  cl_int (*Build)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
  cl_int (*BuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
  cl_kernel (*CreateKernel)(cl_program, const char*, cl_int*);
  cl_int (*KernelWGInfo)(cl_kernel, cl_device_id, cl_uint, size_t, void*, size_t*);  // clGetKernelWorkGroupInfo
  cl_int (*SetArg)(cl_kernel, cl_uint, size_t, const void*);
  cl_int (*Enqueue)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
  cl_int (*Read)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
  cl_int (*Write)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
  cl_int (*Finish)(cl_command_queue);
  cl_int (*Flush)(cl_command_queue);
  cl_int (*Marker)(cl_command_queue, cl_uint, const cl_event*, cl_event*);  // clEnqueueMarkerWithWaitList
  cl_int (*EventInfo)(cl_event, cl_uint, size_t, void*, size_t*);
  cl_int (*ReleaseEvent)(cl_event);
  cl_int (*ReleaseMem)(cl_mem);
  cl_int (*ReleaseKernel)(cl_kernel);
  cl_int (*ReleaseProgram)(cl_program);
  cl_int (*ReleaseQueue)(cl_command_queue);
  cl_int (*ReleaseContext)(cl_context);
  // Throws std::runtime_error if no OpenCL library can be loaded.
  static const Api& get();
};

// One kernel argument: a buffer, an int or a float.
struct Arg {
  enum Kind { Mem, Int, Float } kind;
  cl_mem m = nullptr; int i = 0; float f = 0;
  Arg(cl_mem v) : kind(Mem), m(v) {}
  Arg(int v) : kind(Int), i(v) {}
  Arg(long v) : kind(Int), i(static_cast<int>(v)) {}
  Arg(float v) : kind(Float), f(v) {}
};

// Context + in-order queue + one program with all training kernels. Not thread-safe.
class Device {
 public:
  Device();
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  const std::string& name() const { return name_; }
  const std::string& driver_version() const { return driver_; }  // CL_DRIVER_VERSION: Qualcomm's compiler / driver tag
  size_t sub_buffer_align_bytes() const { return align_bytes_; }
  cl_mem alloc(size_t bytes);
  cl_mem sub_buffer(cl_mem parent, size_t byte_offset, size_t bytes);
  void release(cl_mem m);
  void write(cl_mem m, const void* src, size_t bytes);
  void read(cl_mem m, void* dst, size_t bytes, size_t offset = 0);  // blocking
  size_t max_alloc_bytes() const { return max_alloc_; }
  size_t launch_count() const { return launches_; }  // kernels enqueued so far (for measuring dispatch overhead)
  // Waits for all queued work. Sleeps between polls instead of spinning inside the driver (Qualcomm's
  // blocking waits keep a CPU core at full speed): same result, the host stays cool and idle.
  // AIC_SPIN_WAIT=1 restores the plain clFinish for comparison.
  void finish();
  // Enqueues `kernel` (compiled lazily, cached). `local` may be empty to let the driver choose.
  // `offset` (optional) shifts get_global_id(): used to run one big kernel as several shorter slices.
  void launch(const char* kernel, std::initializer_list<Arg> args, std::vector<size_t> global, std::vector<size_t> local = {},
              std::vector<size_t> offset = {});
  // How the context was created w.r.t. GPU priority: "low" (driver accepted a low-priority hint),
  // "normal" (not requested / AIC_GPU_PRIORITY=normal) or "normal (low priority rejected by driver)".
  const std::string& priority_status() const { return priority_; }
  // What the compiled kernel allows on this device: the largest work-group, and the multiple the hardware prefers (the wave /
  // subgroup size on Adreno). 0 when the driver does not answer.
  struct KernelLimits { size_t max_group = 0, preferred_multiple = 0; };
  KernelLimits kernel_limits(const char* kernel);

 private:
  void* lib_ = nullptr;
  cl_context ctx_ = nullptr;
  cl_command_queue q_ = nullptr;
  cl_device_id dev_ = nullptr;
  cl_platform_id plat_ = nullptr;
  cl_program prog_ = nullptr;
  std::map<std::string, cl_kernel> kernels_;
  std::string name_, driver_;
  std::string priority_ = "normal";
  size_t align_bytes_ = 128;
  size_t max_alloc_ = 0;
  size_t launches_ = 0;
  cl_kernel kernel(const char* name);  // compiled lazily, cached
};

}  // namespace aic::cl

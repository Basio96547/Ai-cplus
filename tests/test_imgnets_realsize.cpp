// aic:gpu
// The image networks at the sizes people train them at, instantiated on both executors: forward pass and one AdamW training step,
// time and peak memory (VmHWM) per case. Every case runs in a forked child process so that VmHWM is the peak of that case alone
// (the number a phone app would see), not of everything before it.
//   FSRCNN (56, 12, 4), scale 3, 128 x 128 LR patches (384 x 384 HR), batch 16
//   DnCNN-17, 64 features, 128 x 128 patches, batch 8
//   U-Net base 16, 4 levels, 256 x 256, batch 4 (4 classes)
// (fork + exec of this same binary: an OpenCL runtime that has already started its worker threads cannot be forked into.)
// Checks: the forward output has the right shape and is finite, both losses are finite and the second step sees a different loss (the
// optimiser really moved the weights). Whether a step on a random batch lowers the loss is not asserted (a deep net with a first Adam
// step of 1e-3 on every weight may overshoot); learning is asserted in tests/test_imgnets_train.cpp / test_imgnets_gpu.cpp.
// The CPU executor is single-threaded: set AIC_REALSIZE_CPU=0 to skip the CPU rows (the DnCNN-17 one takes minutes); AIC_REALSIZE_OPENCL=0
// skips the OpenCL rows (then no device is needed and the test exits 0 without one).
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "engine/imgnet_train.h"
#include "tests/gradcheck.h"
#include "tests/imgnets_fixture.h"

using namespace aic;
using namespace aic::nn;
using namespace aic::engine;
using Clock = std::chrono::steady_clock;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

struct Row {
  int ok = 0;                       // 1 when everything inside the child worked
  int no_device = 0;                // the OpenCL device could not be opened
  double build_ms = 0, fwd_first_ms = 0, fwd_ms = 0, train_first_ms = 0, train_ms = 0;
  double loss1 = 0, loss2 = 0;
  double plan_fwd_mb = 0, plan_train_mb = 0, hwm_mb = 0;
  int64_t params = 0;
  int out_h = 0, out_w = 0;
  int batch_used = 0;               // the batch that ran: smaller than asked when the device's single-allocation limit forced halving
  char err[200] = {0};
};

static double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

static void fill_random(Tensor& t, uint64_t seed, float lo, float hi) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> u(lo, hi);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = u(rng);
}

// runs inside the child
static Row run_case(const ImgNetConfig& base, bool gpu) {
  Row r;
  r.batch_used = base.batch;
  try {
    std::unique_ptr<Session> session;
    std::unique_ptr<ImgBackend> be;
    if (gpu) {
      try { session = std::make_unique<Session>(open_session(1.0, 6.0)); }
      catch (const std::exception& e) { r.no_device = 1; std::snprintf(r.err, sizeof r.err, "%s", e.what()); return r; }
      std::printf("device: %s\n", session->dev->name().c_str());
      std::fflush(stdout);
      be = make_gpu_backend(*session);
    } else be = make_cpu_backend();

    // ---- forward only (inference graph, running statistics)
    ImgNetConfig f = base;
    f.training = false; f.with_loss = false;
    auto t0 = Clock::now();
    const ImgNetModel fm = build_imgnet(f);
    r.build_ms = ms_since(t0);
    const std::map<std::string, Tensor> w = init_imgnet_params(fm, 1);
    for (const ParamInfo& p : fm.infos) r.params += p.name.find("running_") == std::string::npos ? static_cast<int64_t>(w.at(p.name).numel()) : 0;
    Tensor x(fm.g.node(fm.input).shape);
    fill_random(x, 5, 0.0f, 1.0f);
    {
      std::unique_ptr<ImgProgram> prog = be->compile(fm, false, {});
      for (const ParamInfo& p : fm.infos) prog->set_param(p.node, w.at(p.name));
      prog->set_input(fm.input, x);
      t0 = Clock::now();
      prog->run();
      Tensor y = prog->read(fm.result);
      r.fwd_first_ms = ms_since(t0);
      t0 = Clock::now();
      prog->run();
      y = prog->read(fm.result);
      r.fwd_ms = ms_since(t0);
      r.out_h = fm.out_height(); r.out_w = fm.out_width();
      for (size_t i = 0; i < y.numel(); ++i) if (!std::isfinite(y[i])) { std::snprintf(r.err, sizeof r.err, "non-finite forward output"); return r; }
      const Program p = compile(fm.g, fm.result, {}, 16, false);
      r.plan_fwd_mb = static_cast<double>(p.plan.arena_floats) * 4.0 / 1048576.0;
    }
    // ---- one training step (batch statistics, loss, backward, AdamW), twice on the same batch
    ImgNetConfig t = base;
    t.training = true; t.with_loss = true;
    const ImgNetModel tm = build_imgnet(t);
    {
      const Program p = compile(tm.g, tm.loss, tm.keep(), 16, true);
      r.plan_train_mb = static_cast<double>(p.plan.arena_floats) * 4.0 / 1048576.0;
    }
    std::unique_ptr<ImgProgram> prog = be->compile(tm, true, tm.keep());
    for (const ParamInfo& p : tm.infos) prog->set_param(p.node, w.at(p.name));
    prog->use_adamw(1e-3f, 0.0f);
    prog->set_input(tm.input, x);
    if (tm.base >= 0) { Tensor b(tm.g.node(tm.base).shape); fill_random(b, 6, 0.0f, 1.0f); prog->set_input(tm.base, b); }
    Tensor target(tm.g.node(tm.target).shape);
    if (t.kind == ImgNetKind::Unet) {  // class ids
      std::mt19937_64 rng(7);
      for (size_t i = 0; i < target.numel(); ++i) target[i] = static_cast<float>(rng() % static_cast<uint64_t>(t.classes));
    } else {
      fill_random(target, 7, 0.0f, 1.0f);
    }
    prog->set_input(tm.target, target);
    t0 = Clock::now();
    r.loss1 = prog->step();
    r.train_first_ms = ms_since(t0);
    t0 = Clock::now();
    r.loss2 = prog->step();
    r.train_ms = ms_since(t0);
    r.hwm_mb = imgfx::vm_hwm_mb();
    r.ok = std::isfinite(r.loss1) && std::isfinite(r.loss2);
  } catch (const std::exception& e) {
    // A phone GPU caps one allocation (Adreno: 1 GiB): the planned arena of a big batch can exceed it. That is the engine's readable
    // refusal, not a failure of the network: run the case again with half the batch (what a user would do) and say so in the table.
    if (gpu && base.batch > 1 && std::strstr(e.what(), "max single allocation") != nullptr) {
      ImgNetConfig smaller = base;
      smaller.batch = base.batch / 2;
      return run_case(smaller, gpu);
    }
    std::snprintf(r.err, sizeof r.err, "%s", e.what());
    r.hwm_mb = imgfx::vm_hwm_mb();
  }
  return r;
}

// parent: starts this binary again as `--child NET GPU FD`; the child writes its Row to FD
static Row spawn_case(const char* self, int net_index, bool gpu) {
  int fd[2];
  Row r;
  if (pipe(fd) != 0) { std::snprintf(r.err, sizeof r.err, "pipe failed"); return r; }
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid < 0) { std::snprintf(r.err, sizeof r.err, "fork failed"); close(fd[0]); close(fd[1]); return r; }
  if (pid == 0) {
    close(fd[0]);
    const std::string a1 = std::to_string(net_index), a2 = gpu ? "1" : "0", a3 = std::to_string(fd[1]);
    execl(self, self, "--child", a1.c_str(), a2.c_str(), a3.c_str(), static_cast<char*>(nullptr));
    _exit(127);
  }
  close(fd[1]);
  size_t got = 0;
  while (got < sizeof r) {
    const ssize_t n = read(fd[0], reinterpret_cast<char*>(&r) + got, sizeof r - got);
    if (n <= 0) break;
    got += static_cast<size_t>(n);
  }
  close(fd[0]);
  int status = 0;
  waitpid(pid, &status, 0);
  if (got != sizeof r) {
    r = Row();
    std::snprintf(r.err, sizeof r.err, "the child process died (status %d): out of memory?", status);
  }
  return r;
}

struct Net { std::string name; ImgNetConfig cfg; bool cpu_slow; };

static std::vector<Net> make_nets() {
  std::vector<Net> nets;
  {
    ImgNetConfig c = imgnet_preset("fsrcnn");
    c.scale = 3; c.channels = 1; c.height = c.width = 128; c.batch = 16;
    nets.push_back({"FSRCNN (56,12,4) x3, 128x128 LR -> 384x384, batch 16", c, false});
    ImgNetConfig d = imgnet_preset("dncnn");
    d.channels = 1; d.height = d.width = 128; d.batch = 8; d.depth = 17;
    nets.push_back({"DnCNN-17 (64 features), 128x128, batch 8", d, true});
    ImgNetConfig u = imgnet_preset("unet-small");
    u.base = 16; u.levels = 4; u.channels = 3; u.classes = 4; u.height = u.width = 256; u.batch = 4;
    nets.push_back({"U-Net base 16, 4 levels, 256x256 RGB, batch 4, 4 classes", u, false});
  }
  return nets;
}

int main(int argc, char** argv) {
  const std::vector<Net> nets = make_nets();
  if (argc == 5 && std::strcmp(argv[1], "--child") == 0) {  // one case, result to the pipe
    const Row r = run_case(nets.at(static_cast<size_t>(std::atoi(argv[2]))).cfg, std::atoi(argv[3]) != 0);
    const ssize_t n = write(std::atoi(argv[4]), &r, sizeof r);
    return n == static_cast<ssize_t>(sizeof r) ? 0 : 1;
  }
  const bool want_cpu = !(std::getenv("AIC_REALSIZE_CPU") && std::strcmp(std::getenv("AIC_REALSIZE_CPU"), "0") == 0);
  const bool want_gpu = !(std::getenv("AIC_REALSIZE_OPENCL") && std::strcmp(std::getenv("AIC_REALSIZE_OPENCL"), "0") == 0);
  std::printf("%-62s %-6s %9s %9s %10s %10s %8s %8s %9s\n", "network", "exec", "fwd ms", "fwd(1st)", "train ms", "train(1st)", "plan MB", "VmHWM MB", "loss 1->2");
  for (size_t ni = 0; ni < nets.size(); ++ni) {
    const Net& n = nets[ni];
    for (bool gpu : {true, false}) {
      if ((!gpu && !want_cpu) || (gpu && !want_gpu)) continue;
      const Row r = spawn_case(argv[0], static_cast<int>(ni), gpu);
      if (r.no_device) { std::printf("NO OPENCL DEVICE: %s\n", r.err); return 2; }
      const std::string who = gpu ? "OpenCL" : "CPU";
      if (!r.ok) { check(false, n.name + " on " + who + ": " + r.err); continue; }
      std::printf("%-62s %-6s %9.0f %9.0f %10.0f %10.0f %8.0f %8.0f %9.4f->%.4f   [%lld params, output %dx%d, plan %0.f MB forward-only%s]\n", n.name.c_str(), who.c_str(), r.fwd_ms, r.fwd_first_ms, r.train_ms, r.train_first_ms, r.plan_train_mb, r.hwm_mb, r.loss1, r.loss2,
                  static_cast<long long>(r.params), r.out_w, r.out_h, r.plan_fwd_mb,
                  r.batch_used == n.cfg.batch ? "" : (", device limit: ran batch " + std::to_string(r.batch_used) + " instead of " + std::to_string(n.cfg.batch)).c_str());
      const int os = n.cfg.out_scale();
      check(r.out_h == n.cfg.height * os && r.out_w == n.cfg.width * os && std::isfinite(r.loss1) && std::isfinite(r.loss2) && r.loss1 > 0 && r.loss2 != r.loss1, n.name + " on " + who + ": forward shape " + std::to_string(r.out_w) + "x" + std::to_string(r.out_h) + ", loss " + std::to_string(r.loss1) + " -> " + std::to_string(r.loss2) + " after a second step on the same batch, peak " + std::to_string(static_cast<int>(r.hwm_mb)) + " MB, train step " + std::to_string(static_cast<int>(r.train_ms)) + " ms");
    }
  }
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}

// Thermal governor tests: sensor discovery on a fake sysfs tree, and closed-loop simulations of a phone that
// throttles abruptly (speed halves above a hardware limit) with and without the governor.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "runtime/thermal.h"

using namespace aic;
static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

static void write(const std::filesystem::path& p, const std::string& s) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream(p) << s << "\n";
}

static void test_discovery() {
  const auto root = std::filesystem::temp_directory_path() / "aic_fake_sys";
  std::filesystem::remove_all(root);
  write(root / "thermal/thermal_zone0/type", "gpuss-0");            write(root / "thermal/thermal_zone0/temp", "61500");
  write(root / "thermal/thermal_zone1/type", "cpuss-0-0");          write(root / "thermal/thermal_zone1/temp", "55000");
  write(root / "thermal/thermal_zone2/type", "skin-msm-therm");     write(root / "thermal/thermal_zone2/temp", "35500");
  write(root / "thermal/thermal_zone3/type", "ddr");                write(root / "thermal/thermal_zone3/temp", "50000");   // ignored class
  write(root / "thermal/thermal_zone6/type", "nsphmx-0");           write(root / "thermal/thermal_zone6/temp", "48000");   // NPU: ignored
  write(root / "thermal/thermal_zone4/type", "gpuss-1");            write(root / "thermal/thermal_zone4/temp", "-273000"); // implausible
  write(root / "thermal/thermal_zone5/type", "cpuss-1-0");                                                                    // no temp file
  write(root / "power_supply/battery/temp", "312");
  auto s = discover_thermal_sensors(root.string());
  int ngpu = 0, ncpu = 0, skin = 0; double gpu = 0, batt = 0;
  for (auto& x : s) { if (x.cls == ThermalClass::Skin) ++skin; else if (x.cls == ThermalClass::Gpu) ++ngpu; else ++ncpu; double c = 0; read_thermal_sensor(x, &c); if (x.name == "gpuss-0") gpu = c; if (x.name.find("battery") == 0) batt = c; }
  check(s.size() == 4 && ngpu == 1 && ncpu == 1 && skin == 2, "classifies sensors, skips unreadable / implausible / unrelated ones");
  check(std::fabs(gpu - 61.5) < 1e-9 && std::fabs(batt - 31.2) < 1e-9, "unit conversion (millidegrees, battery tenths)");
  check(discover_thermal_sensors("/nonexistent/path").empty(), "missing sysfs tree -> no sensors, no crash");
}

static void test_power() {
  const auto root = std::filesystem::temp_directory_path() / "aic_fake_power";
  std::filesystem::remove_all(root);
  check(!read_power_state(root.string()).known, "no power_supply tree -> unknown, no crash");
  write(root / "power_supply/battery/status", "Discharging"); write(root / "power_supply/battery/capacity", "64"); write(root / "power_supply/battery/current_now", "-850000");
  write(root / "power_supply/usb/type", "USB"); write(root / "power_supply/usb/online", "0");
  PowerState p = read_power_state(root.string());
  check(p.known && !p.plugged && p.capacity == 64 && std::fabs(p.current_ma + 850) < 1e-6, "on battery: unplugged, 64%, -850 mA");
  write(root / "power_supply/battery/status", "Charging"); write(root / "power_supply/battery/current_now", "1200000"); write(root / "power_supply/usb/online", "1");
  p = read_power_state(root.string());
  check(p.plugged && std::fabs(p.current_ma - 1200) < 1e-6, "charging: plugged, +1200 mA");
  write(root / "power_supply/battery/status", "Not charging"); write(root / "power_supply/battery/current_now", "-30000");
  p = read_power_state(root.string());
  check(p.plugged && p.current_ma == 0.0, "'Not charging' with a cable (charge limit): plugged, battery untouched");
  write(root / "power_supply/battery/status", "Discharging"); write(root / "power_supply/usb/online", "1");
  check(read_power_state(root.string()).plugged, "a supply reporting online counts as plugged even if the gauge says Discharging");
}

// A toy phone: heat in proportion to busy time, cool towards ambient continuously, and drop to half speed
// (a cliff) when the die passes `hw_limit`, until it has cooled by `hysteresis`.
struct Phone {
  double T = 30, ambient = 25, a_over_b = 62, tau = 60, hw_limit = 80, hysteresis = 4;
  bool throttled = false;
  double speed() const { return throttled ? 0.5 : 1.0; }
  void advance(double dt, double busy_fraction) {   // first-order model: dT/dt = (ambient + a_over_b*busy - T) / tau
    const double target = ambient + a_over_b * busy_fraction;
    T += (target - T) * (1.0 - std::exp(-dt / tau));
    if (!throttled && T > hw_limit) throttled = true;
    else if (throttled && T < hw_limit - hysteresis) throttled = false;
  }
};

struct RunStats { int throttled_steps = 0, steps = 0; double max_T = 0, worst_ratio = 1, work = 0, wall = 0; };

static RunStats simulate(bool governed, bool with_sensor, double minutes) {
  Phone ph;
  ThermalConfig cfg;
  cfg.soft_gpu = 72; cfg.hard_gpu = 88;  // the toy phone's limit is 80
  cfg.enabled = governed;
  ThermalGovernor g2(cfg, with_sensor ? ThermalGovernor::Reader([&]() { return std::vector<std::pair<ThermalClass, double>>{{ThermalClass::Gpu, ph.T}}; }) : ThermalGovernor::Reader(), with_sensor ? 1 : 0);
  RunStats st;
  const double base_ms = 700;  // compute time of one step at full speed
  double t = 0;
  while (t < minutes * 60) {
    const double compute_s = base_ms / 1000.0 / ph.speed();
    ph.advance(compute_s, 1.0);
    t += compute_s;
    const double sleep_ms = g2.after_step(compute_s * 1000.0, t);
    if (sleep_ms > 0) { ph.advance(sleep_ms / 1000.0, 0.0); t += sleep_ms / 1000.0; }
    ++st.steps; st.throttled_steps += ph.throttled;
    st.max_T = std::max(st.max_T, ph.T);
    st.work += 1.0;
    st.worst_ratio = std::min(st.worst_ratio, ph.speed());
  }
  st.wall = t;
  return st;
}

static void test_closed_loop() {
  const RunStats free = simulate(false, true, 30), gov = simulate(true, true, 30), blind = simulate(true, false, 30);
  std::printf("       ungoverned : max %.1fC, %d/%d steps throttled, %.2f steps/s\n", free.max_T, free.throttled_steps, free.steps, free.work / free.wall);
  std::printf("       governed   : max %.1fC, %d/%d steps throttled, %.2f steps/s\n", gov.max_T, gov.throttled_steps, gov.steps, gov.work / gov.wall);
  std::printf("       no sensors : max %.1fC, %d/%d steps throttled, %.2f steps/s\n", blind.max_T, blind.throttled_steps, blind.steps, blind.work / blind.wall);
  check(free.throttled_steps > 0, "the toy phone does hit the throttling cliff when ungoverned");
  check(gov.throttled_steps == 0 && gov.max_T < 80, "with sensors: never reaches the hardware limit");
  check(gov.work / gov.wall > 0.55 * (free.work / free.wall), "with sensors: sustained throughput stays within reach of the ungoverned average");
  check(blind.throttled_steps < free.throttled_steps, "without sensors: step-time feedback still reduces throttling");
}

static void test_duty_smoothness() {
  Phone ph;
  ThermalConfig cfg;
  cfg.soft_gpu = 72; cfg.hard_gpu = 88;
  ThermalGovernor g(cfg, [&]() { return std::vector<std::pair<ThermalClass, double>>{{ThermalClass::Gpu, ph.T}}; }, 1);
  double t = 0, prev = 1.0, max_jump = 0;
  for (int i = 0; i < 2000; ++i) {
    const double c = 0.7 / ph.speed();
    ph.advance(c, 1.0); t += c;
    const double sl = g.after_step(c * 1000, t);
    if (sl > 0) { ph.advance(sl / 1000, 0.0); t += sl / 1000; }
    max_jump = std::max(max_jump, std::fabs(g.duty() - prev)); prev = g.duty();
  }
  check(max_jump <= cfg.down_rate + 1e-9, "duty changes by at most the configured rate per step");
  ThermalConfig off; off.enabled = false;
  ThermalGovernor g0(off, nullptr, 0);
  check(g0.after_step(700, 1.0) == 0.0 && g0.duty() == 1.0, "disabled governor never sleeps");
}

static void test_classes() {
  ThermalConfig cfg;
  // GPU cool, CPU warm but under its own limit: no pacing (this is what the first on-device run got wrong).
  ThermalGovernor g(cfg, []() { return std::vector<std::pair<ThermalClass, double>>{{ThermalClass::Gpu, 50}, {ThermalClass::Cpu, 76}, {ThermalClass::Skin, 30}}; }, 3);
  double sleep = 0;
  for (int i = 0; i < 50; ++i) sleep += g.after_step(700, i * 0.8);
  check(g.duty() == 1.0 && sleep == 0.0, "warm CPU with a cool GPU does not slow the run");
  check(g.hottest(ThermalClass::Gpu) == 50 && g.hottest(ThermalClass::Cpu) == 76 && g.hottest(ThermalClass::Skin) == 30, "per-class temperatures are reported");
  // A hot GPU does.
  ThermalGovernor h(cfg, []() { return std::vector<std::pair<ThermalClass, double>>{{ThermalClass::Gpu, 99}}; }, 1);
  for (int i = 0; i < 50; ++i) h.after_step(700, i * 0.8);
  check(h.duty() < 0.6, "a hot GPU lowers the duty cycle");
  ThermalConfig obs = cfg; obs.observe_only = true;
  ThermalGovernor o(obs, []() { return std::vector<std::pair<ThermalClass, double>>{{ThermalClass::Gpu, 99}}; }, 1);
  double slept = 0;
  for (int i = 0; i < 50; ++i) slept += o.after_step(700, i * 0.8);
  check(slept == 0.0 && o.duty() == 1.0 && o.hottest(ThermalClass::Gpu) == 99, "observe-only mode reports temperatures but never sleeps");
  ThermalGovernor k(cfg, []() { return std::vector<std::pair<ThermalClass, double>>{{ThermalClass::Skin, 42}}; }, 1);
  for (int i = 0; i < 50; ++i) k.after_step(700, i * 0.8);
  check(k.duty() < 0.6, "a hot battery/skin sensor lowers the duty cycle");
  check(std::isnan(h.hottest(ThermalClass::Cpu)), "class without sensors reports NaN");
  // With sensors, a slower step (the OS lowering the clock) must not add sleep on top of it.
  ThermalGovernor d(cfg, []() { return std::vector<std::pair<ThermalClass, double>>{{ThermalClass::Gpu, 60}, {ThermalClass::Skin, 33}}; }, 2);
  double extra = 0, ms = 1150;
  for (int i = 0; i < 80; ++i) { if (i == 30) ms = 1700; extra += d.after_step(ms, i * 1.0); }
  check(d.duty() == 1.0 && extra == 0.0, "with sensors, an OS-imposed slowdown is not paced a second time");
  // A fresh start with the GPU at 86 C (normal at full clock) is not paced either.
  ThermalGovernor f(cfg, []() { return std::vector<std::pair<ThermalClass, double>>{{ThermalClass::Gpu, 86}, {ThermalClass::Skin, 33}}; }, 2);
  for (int i = 0; i < 50; ++i) f.after_step(1150, i * 1.2);
  check(f.duty() == 1.0, "GPU at 86 C with a cool skin sensor runs at full duty");
}

int main() {
  std::cout << "[discovery]\n"; test_discovery();
  std::cout << "[power]\n"; test_power();
  std::cout << "[closed loop]\n"; test_closed_loop();
  std::cout << "[smoothness]\n"; test_duty_smoothness();
  std::cout << "[classes]\n"; test_classes();
  std::cout << (g_fail ? "\nSOME THERMAL TESTS FAILED\n" : "\nALL THERMAL TESTS PASSED\n");
  return g_fail ? 1 : 0;
}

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
  write(root / "thermal/thermal_zone4/type", "gpuss-1");            write(root / "thermal/thermal_zone4/temp", "-273000"); // implausible
  write(root / "thermal/thermal_zone5/type", "cpuss-1-0");                                                                    // no temp file
  write(root / "power_supply/battery/temp", "312");
  auto s = discover_thermal_sensors(root.string());
  int hot = 0, skin = 0; double gpu = 0, batt = 0;
  for (auto& x : s) { (x.skin ? skin : hot)++; double c = 0; read_thermal_sensor(x, &c); if (x.name == "gpuss-0") gpu = c; if (x.name.find("battery") == 0) batt = c; }
  check(s.size() == 4 && hot == 2 && skin == 2, "classifies sensors, skips unreadable / implausible / unrelated ones");
  check(std::fabs(gpu - 61.5) < 1e-9 && std::fabs(batt - 31.2) < 1e-9, "unit conversion (millidegrees, battery tenths)");
  check(discover_thermal_sensors("/nonexistent/path").empty(), "missing sysfs tree -> no sensors, no crash");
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
  cfg.enabled = governed;
  ThermalGovernor g2(cfg, with_sensor ? ThermalGovernor::Reader([&]() { return std::vector<std::pair<bool, double>>{{false, ph.T}}; }) : ThermalGovernor::Reader(), with_sensor ? 1 : 0);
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
  ThermalGovernor g(cfg, [&]() { return std::vector<std::pair<bool, double>>{{false, ph.T}}; }, 1);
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

int main() {
  std::cout << "[discovery]\n"; test_discovery();
  std::cout << "[closed loop]\n"; test_closed_loop();
  std::cout << "[smoothness]\n"; test_duty_smoothness();
  std::cout << (g_fail ? "\nSOME THERMAL TESTS FAILED\n" : "\nALL THERMAL TESTS PASSED\n");
  return g_fail ? 1 : 0;
}

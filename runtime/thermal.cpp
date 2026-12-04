#include "runtime/thermal.h"

#include <cstdlib>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

namespace aic {

namespace fs = std::filesystem;

namespace {
bool contains_any(const std::string& s, std::initializer_list<const char*> keys) {
  for (const char* k : keys) if (s.find(k) != std::string::npos) return true;
  return false;
}
double clamp01(double v) { return std::min(1.0, std::max(0.0, v)); }
}  // namespace

bool read_thermal_sensor(const ThermalSensor& s, double* celsius) {
  std::ifstream f(s.path);
  double v = 0;
  if (!f || !(f >> v)) return false;
  const double c = v * s.scale;
  if (!(c > 0.0 && c < 130.0)) return false;  // disconnected sensors report 0 / -273 / huge values
  *celsius = c;
  return true;
}

std::vector<ThermalSensor> discover_thermal_sensors(const std::string& root) {
  std::vector<ThermalSensor> out;
  std::error_code ec;
  for (fs::directory_iterator it(root + "/thermal", ec), end; !ec && it != end; it.increment(ec)) {
    const std::string dir = it->path().string();
    if (it->path().filename().string().rfind("thermal_zone", 0) != 0) continue;
    std::ifstream tf(dir + "/type");
    std::string type;
    if (!tf || !std::getline(tf, type)) continue;
    ThermalSensor s;
    s.name = type;
    s.path = dir + "/temp";
    if (contains_any(type, {"skin", "quiet", "battery", "bms", "case", "shell", "back", "front"})) s.cls = ThermalClass::Skin;
    else if (contains_any(type, {"gpu"})) s.cls = ThermalClass::Gpu;
    else if (contains_any(type, {"cpu", "cluster", "gold", "silver", "prime"})) s.cls = ThermalClass::Cpu;
    else continue;  // NPU/DSP, memory, modem, ... : not part of this workload
    double c;
    if (read_thermal_sensor(s, &c)) out.push_back(s);
  }
  ThermalSensor b;  // the battery gauge reports tenths of a degree
  b.name = "battery(power_supply)";
  b.path = root + "/power_supply/battery/temp";
  b.cls = ThermalClass::Skin;
  b.scale = 0.1;
  double c;
  if (read_thermal_sensor(b, &c)) out.push_back(b);
  return out;
}

ThermalGovernor::ThermalGovernor(ThermalConfig cfg, Reader reader, int sensor_count)
    : cfg_(cfg), reader_(std::move(reader)), sensors_(sensor_count) {
  for (double& h : hottest_) h = std::numeric_limits<double>::quiet_NaN();
}

ThermalGovernor ThermalGovernor::for_system(ThermalConfig cfg) {
  auto sensors = discover_thermal_sensors();
  const int n = static_cast<int>(sensors.size());
  return ThermalGovernor(cfg, [sensors]() {
    std::vector<std::pair<ThermalClass, double>> v;
    for (const auto& s : sensors) { double c; if (read_thermal_sensor(s, &c)) v.emplace_back(s.cls, c); }
    return v;
  }, n);
}

double ThermalGovernor::after_step(double compute_ms, double now_s) {
  if (!cfg_.enabled) return 0.0;
  ++steps_;

  // 1. compute-time feedback: a step that got slower than the best we have seen means the chip is throttling.
  ema_ = steps_ == 1 ? compute_ms : 0.7 * ema_ + 0.3 * compute_ms;
  if (steps_ <= 3) ref_ = ema_;                                   // warm-up (kernel compilation, caches)
  else ref_ = std::min(ema_, ref_ * 1.001);                       // best EMA, allowed to creep up slowly
  const double p_time = steps_ <= 5 ? 0.0 : clamp01((ema_ / ref_ - cfg_.slow_start) / (cfg_.slow_full - cfg_.slow_start));

  // 2. temperature pressure per class, extrapolated along its trend so the response is not late.
  double p_temp = 0.0;
  for (double& h : hottest_) h = std::numeric_limits<double>::quiet_NaN();
  if (reader_) {
    const auto temps = reader_();
    double worst = -1e9;
    for (const auto& [cls, c] : temps) {
      const int k = static_cast<int>(cls);
      if (std::isnan(hottest_[k]) || c > hottest_[k]) hottest_[k] = c;
      const double soft = cls == ThermalClass::Gpu ? cfg_.soft_gpu : cls == ThermalClass::Cpu ? cfg_.soft_cpu : cfg_.soft_skin;
      const double hard = cls == ThermalClass::Gpu ? cfg_.hard_gpu : cls == ThermalClass::Cpu ? cfg_.hard_cpu : cfg_.hard_skin;
      worst = std::max(worst, (c - soft) / (hard - soft));
    }
    if (!temps.empty()) {
      if (last_t_ >= 0 && now_s > last_t_) slope_ = 0.8 * slope_ + 0.2 * (worst - last_worst_) / (now_s - last_t_);
      last_t_ = now_s; last_worst_ = worst;
      p_temp = clamp01(worst + (worst > -0.25 ? std::max(0.0, slope_) * cfg_.horizon_s : 0.0));
    }
  }

  const bool have_temps = !std::isnan(hottest_[0]) || !std::isnan(hottest_[1]) || !std::isnan(hottest_[2]);
  pressure_ = have_temps ? p_temp : std::max(p_time, p_temp);
  if (cfg_.observe_only) { duty_ = 1.0; return 0.0; }
  const double target = 1.0 - (1.0 - cfg_.min_duty) * pressure_;
  if (target < duty_) duty_ = std::max(target, duty_ - cfg_.down_rate);
  else duty_ = std::min(target, duty_ + cfg_.up_rate);
  return compute_ms * (1.0 / duty_ - 1.0);
}

static bool read_text(const std::string& path, std::string* out) {
  std::ifstream f(path);
  return f && std::getline(f, *out);
}

PowerState read_power_state(const std::string& root) {
  PowerState st;
  const std::string bat = root + "/power_supply/battery";
  std::string v;
  if (!read_text(bat + "/status", &st.status) && !read_text(bat + "/capacity", &v)) return st;
  st.known = true;
  if (read_text(bat + "/capacity", &v)) st.capacity = std::atoi(v.c_str());
  // "Not charging" while a cable is connected is what a charge limit (e.g. Samsung "Protect battery") reports:
  // the phone then runs from the charger and the battery is left alone.
  st.plugged = st.status == "Charging" || st.status == "Full" || st.status == "Not charging";
  std::error_code ec;
  for (fs::directory_iterator it(root + "/power_supply", ec), end; !ec && it != end; it.increment(ec)) {
    std::string type, online;
    const std::string dir = it->path().string();
    if (!read_text(dir + "/type", &type) || type == "Battery") continue;
    if (read_text(dir + "/online", &online) && std::atoi(online.c_str()) > 0) st.plugged = true;
  }
  if (read_text(bat + "/current_now", &v)) {  // microamps; vendors disagree on the sign, so use `status` for it
    const double ma = std::fabs(std::atof(v.c_str())) / 1000.0;
    st.current_ma = st.status == "Discharging" ? -ma : st.status == "Charging" ? ma : st.status == "Not charging" || st.status == "Full" ? 0.0 : std::numeric_limits<double>::quiet_NaN();
  }
  return st;
}

}  // namespace aic

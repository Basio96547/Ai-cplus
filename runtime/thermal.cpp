#include "runtime/thermal.h"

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
    if (contains_any(type, {"skin", "quiet", "battery", "bms", "case", "shell", "back", "front"})) s.skin = true;
    else if (!contains_any(type, {"gpu", "cpu", "nsp", "cluster", "gold", "silver", "prime", "cdsp"})) continue;
    double c;
    if (read_thermal_sensor(s, &c)) out.push_back(s);
  }
  ThermalSensor b;  // the battery gauge reports tenths of a degree
  b.name = "battery(power_supply)";
  b.path = root + "/power_supply/battery/temp";
  b.skin = true;
  b.scale = 0.1;
  double c;
  if (read_thermal_sensor(b, &c)) out.push_back(b);
  return out;
}

ThermalGovernor::ThermalGovernor(ThermalConfig cfg, Reader reader, int sensor_count)
    : cfg_(cfg), reader_(std::move(reader)), sensors_(sensor_count), hottest_(std::numeric_limits<double>::quiet_NaN()) {}

ThermalGovernor ThermalGovernor::for_system(ThermalConfig cfg) {
  auto sensors = discover_thermal_sensors();
  const int n = static_cast<int>(sensors.size());
  return ThermalGovernor(cfg, [sensors]() {
    std::vector<std::pair<bool, double>> v;
    for (const auto& s : sensors) { double c; if (read_thermal_sensor(s, &c)) v.emplace_back(s.skin, c); }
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

  // 2. temperature, extrapolated along its trend so the response is not late.
  double p_temp = 0.0;
  hottest_ = std::numeric_limits<double>::quiet_NaN();
  if (reader_) {
    double worst = -1e9;
    double max_t = -1e9;
    const auto temps = reader_();
    for (const auto& [skin, c] : temps) {
      const double soft = skin ? cfg_.soft_skin : cfg_.soft_hot, hard = skin ? cfg_.hard_skin : cfg_.hard_hot;
      max_t = std::max(max_t, c);
      worst = std::max(worst, (c - soft) / (hard - soft));
    }
    if (!temps.empty()) {
      hottest_ = max_t;
      if (last_t_ >= 0 && now_s > last_t_) {
        const double inst = (max_t - last_temp_) / (now_s - last_t_);
        slope_ = 0.8 * slope_ + 0.2 * inst;
      }
      last_t_ = now_s; last_temp_ = max_t;
      // temperature rise over the look-ahead window, expressed in the same units as the pressure
      double span = cfg_.hard_hot - cfg_.soft_hot;
      const double lead = std::max(0.0, slope_) * cfg_.horizon_s / span;
      p_temp = clamp01(worst + (worst > -0.25 ? lead : 0.0));
    }
  }

  pressure_ = std::max(p_time, p_temp);
  const double target = 1.0 - (1.0 - cfg_.min_duty) * pressure_;
  if (target < duty_) duty_ = std::max(target, duty_ - cfg_.down_rate);
  else duty_ = std::min(target, duty_ + cfg_.up_rate);
  return compute_ms * (1.0 / duty_ - 1.0);
}

}  // namespace aic

#pragma once
// Thermal governor for long training runs. Phones throttle abruptly once the SoC gets hot (throughput can
// halve within seconds). The governor paces the work *before* that point: after every step it returns how
// long to sleep so the duty cycle drifts smoothly down while the chip is heating, and back up when it has
// cooled. Signals: sensor temperatures (when the OS lets this process read them), their trend, and the
// slow-down of the step's own compute time (a throttling detector that works with no sensors at all).
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace aic {

struct ThermalConfig {
  bool enabled = true;
  double min_duty = 0.35;                      // never run less than this fraction of the time
  double soft_hot = 72, hard_hot = 88;         // GPU/CPU-class sensors: pacing starts at soft, is maximal at hard (deg C)
  double soft_skin = 39, hard_skin = 43;       // battery / skin-class sensors
  double horizon_s = 20;                       // look-ahead used with the temperature trend
  double slow_start = 1.08, slow_full = 1.40;  // compute-time ratio vs the best seen: pacing starts / is maximal
  double down_rate = 0.04, up_rate = 0.01;     // largest duty change per step (fast to back off, slow to recover)
};

struct ThermalSensor {
  std::string name, path;
  bool skin = false;       // true: battery/skin class, false: GPU/CPU class
  double scale = 0.001;    // file value -> deg C
};

// Finds readable sensors under `root` (default the real /sys/class). Unreadable or implausible ones are skipped.
std::vector<ThermalSensor> discover_thermal_sensors(const std::string& root = "/sys/class");
// Reads one sensor; returns false if it cannot be read.
bool read_thermal_sensor(const ThermalSensor& s, double* celsius);

class ThermalGovernor {
 public:
  // Reader returns (is_skin_class, deg C) for every sensor it can read right now.
  using Reader = std::function<std::vector<std::pair<bool, double>>()>;
  ThermalGovernor(ThermalConfig cfg, Reader reader, int sensor_count);
  static ThermalGovernor for_system(ThermalConfig cfg);  // sysfs sensors

  // Call after each step with the step's compute time and a monotonic clock (seconds).
  // Returns the number of milliseconds to sleep before the next step.
  double after_step(double compute_ms, double now_s);

  double duty() const { return duty_; }
  double hottest() const { return hottest_; }          // highest sensor temperature seen on the last step (NaN if none)
  double pressure() const { return pressure_; }
  int sensor_count() const { return sensors_; }
  const ThermalConfig& config() const { return cfg_; }

 private:
  ThermalConfig cfg_;
  Reader reader_;
  int sensors_ = 0;
  double duty_ = 1.0, pressure_ = 0.0, hottest_;
  double ema_ = 0, ref_ = 0;
  int steps_ = 0;
  double last_t_ = -1, last_temp_ = 0, slope_ = 0;
};

}  // namespace aic

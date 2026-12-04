#pragma once
// Thermal governor for long training runs. Phones throttle abruptly once the SoC gets hot (throughput can
// halve within seconds). The governor paces the work *before* that point: after every step it returns how
// long to sleep so the duty cycle drifts smoothly down while the chip is heating, and back up when it has
// cooled. Signals: sensor temperatures (when the OS lets this process read them), their trend, and the
// slow-down of the step's own compute time (a throttling detector that works with no sensors at all).
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace aic {

// Sensor classes. The NPU/DSP zones are ignored: nothing here runs on them.
enum class ThermalClass { Gpu, Cpu, Skin };

struct ThermalConfig {
  bool enabled = true;
  bool observe_only = false;                   // read sensors and report, but never sleep (to find where the OS starts throttling)
  double min_duty = 0.35;                      // never run less than this fraction of the time
  // Per class, pacing starts at `soft` and is maximal at `hard` (deg C). The GPU is the workload; the host CPU
  // only waits for it, so its limits are looser. Skin class = battery / case sensors.
  // Measured on a Galaxy S25 Ultra: the GPU die reaches 84..86 C at full clock as a matter of course and the OS
  // then lowers the clock based on skin/battery temperature, so die limits are only a last-resort safety net.
  double soft_gpu = 90, hard_gpu = 100;
  double soft_cpu = 85, hard_cpu = 100;
  double soft_skin = 39, hard_skin = 43;
  double horizon_s = 20;                       // look-ahead used with the temperature trend
  // Step-time feedback (compute-time ratio vs the best seen: pacing starts / is maximal). Used ONLY when no
  // temperature sensor is readable: with sensors, a slower step is the OS's own DVFS throttle, which already
  // cuts power, and adding sleep on top of it only stacks the losses.
  double slow_start = 1.08, slow_full = 1.40;
  double down_rate = 0.04, up_rate = 0.01;     // largest duty change per step (fast to back off, slow to recover)
};

struct ThermalSensor {
  std::string name, path;
  ThermalClass cls = ThermalClass::Cpu;
  double scale = 0.001;    // file value -> deg C
};

// Finds readable sensors under `root` (default the real /sys/class). Unreadable or implausible ones are skipped.
std::vector<ThermalSensor> discover_thermal_sensors(const std::string& root = "/sys/class");
// Reads one sensor; returns false if it cannot be read.
bool read_thermal_sensor(const ThermalSensor& s, double* celsius);

class ThermalGovernor {
 public:
  // Reader returns (class, deg C) for every sensor it can read right now.
  using Reader = std::function<std::vector<std::pair<ThermalClass, double>>()>;
  ThermalGovernor(ThermalConfig cfg, Reader reader, int sensor_count);
  static ThermalGovernor for_system(ThermalConfig cfg);  // sysfs sensors

  // Call after each step with the step's compute time and a monotonic clock (seconds).
  // Returns the number of milliseconds to sleep before the next step.
  double after_step(double compute_ms, double now_s);

  double duty() const { return duty_; }
  // Highest temperature of a class on the last step (NaN if that class has no readable sensor).
  double hottest(ThermalClass c) const { return hottest_[static_cast<int>(c)]; }
  double pressure() const { return pressure_; }
  int sensor_count() const { return sensors_; }
  const ThermalConfig& config() const { return cfg_; }

 private:
  ThermalConfig cfg_;
  Reader reader_;
  int sensors_ = 0;
  double duty_ = 1.0, pressure_ = 0.0, hottest_[3];
  double ema_ = 0, ref_ = 0;
  int steps_ = 0;
  double last_t_ = -1, last_worst_ = 0, slope_ = 0;  // slope: change of the normalised temperature pressure per second
};

// ---- power source ------------------------------------------------------------------------------
// What the phone says about charging, from /sys/class/power_supply. Software cannot switch the phone to
// "bypass" charging; this only observes it (and lets training wait until a charger is connected).
struct PowerState {
  bool known = false;          // the battery node was readable
  bool plugged = false;        // some charger / USB / wireless supply reports online (or the battery says Charging/Full/Not charging)
  std::string status;          // "Charging", "Discharging", "Not charging", "Full", ...
  int capacity = -1;           // percent
  double current_ma = std::numeric_limits<double>::quiet_NaN();  // battery current, + = charging, - = discharging (sign is normalised from `status`)
};
PowerState read_power_state(const std::string& root = "/sys/class");

}  // namespace aic

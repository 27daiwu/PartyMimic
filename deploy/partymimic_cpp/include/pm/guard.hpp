// Pure-logic safety guard (port of fasttrack/guard.py): state validity, joint/torque/tilt/gyro protection, command filter. No I/O.
// A fault is LATCHED; the session decides the (damped) exit.
#pragma once
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "pm/policy.hpp"

namespace pm {

enum class Fault {
  NONE, COMM_TIMEOUT, STATE_FROZEN, STATE_INVALID, JOINT_LIMIT, JOINT_SPEED, TORQUE_SUSTAINED, TILT, GYRO, CMD_INVALID, ESTOP, REMOTE_STOP,
  WATCHDOG, LOOP_OVERRUN, INFERENCE, NO_RESPONSE, SWITCH_FAILED, LOCK_LOST, FSM_CHANGED,
  UNSTABLE,     // tilt/gyro instability while still recoverable -> immediate WALKRUN (TILT = already fallen -> PASSIVE)
  SIGNAL,       // SIGINT/SIGTERM (start.sh --stop, service stop): operator quit -> WALKRUN
  REMOTE_DAMP   // remote L2+B held during the run: emergency PASSIVE channel
};
const char* fault_name(Fault f);

struct GuardConfig {  // defaults = the audited values (SAFETY_AUDIT.md); every field can be overridden in config/site.conf, ranges are enforced by validate()
  // ---- communication / illegal numbers / hardware limits: kept
  double state_stale_s = 0.060;
  int state_frozen_ticks = 5;
  double limit_fault_tol_rad = 0.05;     // measured q beyond the HARD joint limit by more than this = JOINT_LIMIT fault
  double speed_fault_frac = 0.90;        // |dq| > frac * hardware speed limit
  double unknown_speed_limit = 20.0;
  double torque_meas_fault_frac = 1.20;  // |tau_est| > frac * hardware effort limit ...
  int torque_meas_fault_ticks = 10;      // ... for this many ticks
  double max_tilt_rad = 1.0;             // fallen: TILT fault -> PASSIVE (the unstable level lives in ExitConfig)
  double max_gyro_rad_s = 15.0;
  // ---- command filter: relaxed from "clip the Policy" to "stay inside the hardware" (hardware limits themselves unchanged)
  double pos_margin_rad = 0.005;         // was 0.02
  // V2.13 E1/E10: 1.00 -> 0.80. At 1.00 the guard may command a joint at the hardware speed limit (knee 20 rad/s) while
  // JOINT_SPEED aborts at 0.90 x that (18 rad/s): the guard could command its own fault. Closed-loop (e10/REPORT.md) the
  // DIY diy_repair knee peaks at 18.31-18.60 rad/s (the real robot hit 18.36) and 0.80 brings it to 16.06-16.11 with 0
  // crossings of 0.9 x vel_lim; tracking cost +0.02..0.65 mrad, tilt unchanged. 0.90 still lets 18.3 rad/s through.
  // NOTE: the trainer has NO slew stage, so this widens the command-vs-training gap on 5-14 % of ticks (audit M4);
  // the follow-up is to emulate the same slew in training, not to relax it back.
  double target_speed_frac = 0.80;
  double torque_cmd_frac = 1.00;         // was 0.85 of the hardware effort limit
  // ---- runner loop protections (kept, now configurable)
  double diverge_rad = 1.5;              // |q - q_cmd| above this for diverge_ticks ticks = NO_RESPONSE
  int diverge_ticks = 8;
  double loop_overrun_factor = 3.0;      // control step longer than factor * dt = LOOP_OVERRUN
  // ---- V2.11 reference-aware NO_RESPONSE (runner.cpp, NoRespDetector below). A control tick counts for joint i ONLY if ALL hold:
  //   (a) |q_i - q_cmd_i| > noresp_err_rad                         (the command is not followed)
  //   (b) dq_i * sign(q_cmd_i - q_i) < noresp_approach_rad_s       (the joint is static / too slow / moving away: a servo that is catching up is not a fault)
  //   (c) |q_cmd_i - q_cmd_i(prev tick)| < noresp_cmd_step_rad     (the command itself is not slewing fast: a fast-moving target that the servo lags is not a fault)
  //   (d) |ref_jp_i - ref_jp_i(prev tick)| * fps < noresp_ref_speed_rad_s (the reference joint is not in a fast transition: the policy command is a reaction to it)
  //   (e) while the reference is valid: |q_i - ref_jp_i| > noresp_ref_err_rad (a joint far from its command but still NEAR THE REFERENCE is the policy's
  //       normal "lead target" style (0.5-1.6 rad by design), not a lost joint; the field faults had the joint leaving the reference as well)
  //  diverge_ticks consecutive qualifying ticks of ONE joint = fault. Legacy behaviour = the "off" values (>= 1e6): only (a) remains.
  //  FALLBACK on the reference error alone (reference valid): one LEG/WAIST joint |q_i - ref_jp_i| > noresp_track_err_rad, or the RMS over the 15 LEG/WAIST joints
  //  > noresp_track_rms_rad, for diverge_ticks ticks -> the same NO_RESPONSE exit with a "TRACKING_LOST" reason (a robot that stopped following the dance while
  //  its commands are still followed).
  //  V2.13 (E5): the RMS is over the SAME 15 leg+waist joints as the per-joint rule, not over all 29. On the 2026-12-07 logs RMS29 was carried by the six wrist
  //  channels (59-81 % of the squared error) and fired the abort in 3 runs whose body tracking was fine (body RMS 0.17-0.35, no leg/waist joint > 1.01 rad);
  //  replaying the detector with the 15-joint RMS reproduces all 3 as "no fire" while the 2 genuine body faults (JOINT_SPEED / JOINT_LIMIT) are untouched.
  //  The all-29 RMS is still computed and logged (`max_ref_rms`) so the old number stays available; an arm/wrist joint beyond noresp_wrist_warn_rad for
  //  noresp_wrist_warn_ticks only sets a WARN flag (never a fault): a wrist really stuck is caught by the |q - q_cmd| rules.
  double noresp_err_rad = 1.5;             // (a); site.conf: `noresp_err_rad`, otherwise the value of diverge_rad (the same threshold, the old key stays valid)
  double noresp_approach_rad_s = 0.5;      // (b); >= 1e6 = off
  double noresp_cmd_step_rad = 0.25;       // (c) rad per control tick; >= 1e6 = off
  double noresp_ref_speed_rad_s = 6.0;     // (d) rad/s of the reference joint; >= 1e6 = off
  double noresp_ref_err_rad = 0.6;         // (e) rad; >= 1e6 = off
  double noresp_hard_rad = 2.5;            // ABSOLUTE emergency: |q - q_cmd| > this for diverge_ticks ticks, regardless of (b)-(e)
  double noresp_track_err_rad = 1.2;       // fallback TRACKING_LOST: one LEG/WAIST joint this far from the reference; >= 1e6 = off (arm joints: the policy does not track the wrist reference by design: tyt/diy wrists are 1.3-2.5 rad off in normal dancing)
  double noresp_track_rms_rad = 0.6;       // fallback TRACKING_LOST: RMS over the 15 LEG/WAIST joints (V2.13 E5; was all 29); >= 1e6 = off
  double noresp_wrist_warn_rad = 2.5;      // WARN only (never a fault): an arm/wrist joint this far from the reference for noresp_wrist_warn_ticks is logged
  int noresp_wrist_warn_ticks = 25;
  // ---- V2.11 JOINT_LIMIT fault tolerance per joint group. The HARDWARE limits (pos_lo / pos_hi) are never widened and the command clip is unchanged; only how
  // far the MEASURED q may overshoot a hard limit (under load, the joint itself is already at its mechanical stop) before it counts as a fault differs:
  // waist_roll / waist_pitch overshoot ~0.08 rad on the G1 (2026-12-04: -0.598 vs -0.52 while the policy target was clamped inside).
  double limit_fault_tol_waist_rad = 0.12; // waist_roll_joint / waist_pitch_joint; every other joint keeps limit_fault_tol_rad
  // P5.3: TRAINING-EQUIVALENT TORQUE (default OFF). The training actuator takes the policy target unclipped and only saturates the torque at the effort limit
  // (mjlab BuiltinPositionActuator + actfrcrange); the deployed guard clips the target into the joint range, so for a target beyond the limit (robust_d does this on ~55% of the
  // ticks, ankle pitch up to +2.4 rad) the drive receives kp*(limit - q) instead of the saturated torque. With torque_ff the target STAYS inside the range (hardware protection unchanged)
  // and the missing torque is sent as LowCmd.tau (feed-forward): total = clamp(kp*(q_policy - q) - kd*dq, +-effort). Never above the effort limit; hip/ankle may then PRESS on the joint limit as in training.
  bool torque_ff = false;
};
bool validate(const GuardConfig& c, std::string& err);

struct GuardEvent { double t; Fault fault; std::string detail; };
struct GuardReject : std::runtime_error { using std::runtime_error::runtime_error; };

struct CmdOut { Vec q, dq, tau, kp, kd; Vec tau_train; };  // tau_train: the torque the TRAINING actuator would apply for the unclipped target (always filled, for the logs)

// P5.1: which stage of filter_command changed a joint's target (bit mask). The stages run in this order on the raw policy/hold target:
//   POS (inside [lo+margin, hi-margin]) -> SLEW (speed limit x dt around the previous target) -> TORQUE (PD torque limit, by shrinking the position error)
//   -> POS2 (re-clip after the torque stage) ; KP = the stiffness was capped at the frozen yaml gain.
enum GuardClip : uint8_t { CLIP_POS = 1, CLIP_SLEW = 2, CLIP_TORQUE = 4, CLIP_POS2 = 8, CLIP_KP = 16 };
const char* clip_reason_text(uint8_t mask);  // "POS_LIMIT|SLEW|..."
struct FilterTrace {  // optional per-call record of every clip (no cost when not requested)
  Vec raw, after_pos, after_slew, after_torque, final_q, lo, hi, prev_target, slew_step, tau_pre_nm, tau_lim_nm;
  std::array<uint8_t, N> mask{};
  int n_clipped = 0;
  uint32_t any_mask = 0;  // OR of all joints
};

class SafetyGuard {
 public:
  SafetyGuard(const Params& p, const GuardConfig& c = GuardConfig());
  Fault trip(Fault f, const std::string& detail, double t = 0);
  Fault fault() const { return fault_; }
  bool tripped() const { return fault_ != Fault::NONE; }
  const std::vector<GuardEvent>& events() const { return events_; }
  Fault check_state(const Vec& q, const Vec& dq, const Vec& tau, const std::array<double, 4>& quat, const std::array<double, 3>& gyro, bool has_tick,
                    uint32_t tick, double age_s, double t);
  void reset_target(const Vec& q) { prev_target_ = q; have_prev_ = true; }
  CmdOut filter_command(const Vec& q_t, const Vec& kp, const Vec& kd, const Vec& q, const Vec& dq, double dt, double t, FilterTrace* tr = nullptr, bool allow_ff = true);
  const GuardConfig& cfg() const { return c_; }
  const Params& params() const { return p_; }
  struct Stats { long cmds = 0, pos_clipped = 0, slew_clipped = 0, torque_clipped = 0; double max_dq_ratio = 0, max_tau_ratio = 0, max_tilt = 0, max_gyro = 0, min_q_margin = 1e9; } stats;

 private:
  Params p_;
  GuardConfig c_;
  Vec speed_lim_, kp_cap_;
  std::array<double, N> limit_tol_{};   // V2.11: JOINT_LIMIT fault tolerance per joint (waist group / general)
  Fault fault_ = Fault::NONE;
  std::vector<GuardEvent> events_;
  std::array<int, N> tau_count_{};
  bool have_tick_ = false, have_prev_ = false;
  uint32_t last_tick_ = 0;
  int same_tick_ = 0;
  Vec prev_target_;
};

// ------------------------------------------------------------------ V2.11 reference-aware NO_RESPONSE detector (pure logic, no I/O)
// The runner feeds ONE row per control tick (before the inference of that tick): the state measured NOW, the command sent by the previous tick, the command of the
// tick before that, the per-joint reference speed |ref_jp(t) - ref_jp(t-1)| * fps and the reference joint positions of the last frame the policy has seen
// (ref_jp = nullptr while no valid dance reference exists: lead-in / paused / hold -> conditions (e) and the TRACKING_LOST fallback are not evaluated).
struct NoRespVerdict {
  bool fault = false;      // some joint reached diverge_ticks (dynamic rule, TRACKING_LOST fallback, or the absolute emergency)
  bool hard = false;       // the absolute emergency fired (|q - q_cmd| > noresp_hard_rad for diverge_ticks ticks, conditions (b)-(e) not applied)
  bool tracking_lost = false;  // the fallback fired: the joint(s) left the REFERENCE (no command error needed)
  bool rms = false;            // ... the RMS rule of the fallback
  bool forced = false;     // DEV injection only
  int joint = -1;          // the joint with the longest streak
  int ticks = 0;           // its streak length (or the emergency counter)
};
class NoRespDetector {
  public:
  static constexpr double OFF = 1e6;  // a condition threshold >= this is "off" (legacy behaviour)
  NoRespDetector(const GuardConfig& c, const std::vector<std::string>& names);
  // returns the verdict of this tick; `force` (DEV ONLY, --sim injection `noresp`) makes every joint qualify regardless of its numbers
  NoRespVerdict update(const Vec& q, const Vec& dq, const Vec& cmd, const Vec& cmd_prev, const std::array<float, N>& ref_speed, const std::array<float, N>* ref_jp, bool force = false);
  // exit reason of a fault verdict: the legacy headline + the per-joint counters (joint name, err, dq, approach speed, command step, reference speed / error, streak)
  // for the joints with the longest streaks, so the next log shows at a glance WHY it fired / why the dynamic rule did not (emergency)
  std::string reason(const NoRespVerdict& v) const;
  void reset();
  const std::array<int, N>& counts() const { return cnt_; }
  std::string counters_text(int n = 3) const;
  const GuardConfig& cfg() const { return c_; }
  double max_err = 0;                   // statistics over the run: largest |q - q_cmd|, largest |q - ref_jp| / RMS, longest streaks seen
  double max_ref_err = 0, max_ref_rms = 0;   // max_ref_rms = the ALL-29 RMS (diagnostic, back-compat); max_ref_rms_body = the 15-joint one the rule uses
  double max_ref_rms_body = 0;
  int wrist_warn_ticks = 0;              // consecutive ticks with an arm/wrist joint beyond noresp_wrist_warn_rad (WARN only)
  int max_streak = 0, max_track_streak = 0;
  double noresp_err_rad = 0;            // effective (a) threshold (config noresp_err_rad / CLI --diverge-rad)

  private:
  GuardConfig c_;
  std::vector<std::string> names_;
  std::array<int, N> cnt_{}, tcnt_{};   // dynamic-rule streak per joint / TRACKING_LOST streak per joint
  std::array<double, N> err_{}, dq_{}, appr_{}, step_{}, ref_{}, referr_{};
  int hard_cnt_ = 0, rms_cnt_ = 0;
  int worst_ = -1;                      // joint of the emergency streak
  double worst_err_ = 0, rms_ = NAN;
  std::array<bool, N> track_joint_{};   // per-joint TRACKING_LOST applies to leg + waist joints only (arm joints only enter the RMS rule)
};

// V2.11: waist_roll / waist_pitch (the joints with the wider MEASURED-overshoot tolerance of the JOINT_LIMIT fault)
bool is_waist_joint(const std::string& n);

}  // namespace pm

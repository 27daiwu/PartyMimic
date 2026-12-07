#include <algorithm>
#include "pm/guard.hpp"

#include <cmath>
#include <cstring>

namespace pm {

const char* fault_name(Fault f) {
  switch (f) {
    case Fault::NONE: return "NONE"; case Fault::COMM_TIMEOUT: return "COMM_TIMEOUT"; case Fault::STATE_FROZEN: return "STATE_FROZEN";
    case Fault::STATE_INVALID: return "STATE_INVALID"; case Fault::JOINT_LIMIT: return "JOINT_LIMIT"; case Fault::JOINT_SPEED: return "JOINT_SPEED";
    case Fault::TORQUE_SUSTAINED: return "TORQUE_SUSTAINED"; case Fault::TILT: return "TILT"; case Fault::GYRO: return "GYRO";
    case Fault::CMD_INVALID: return "CMD_INVALID"; case Fault::ESTOP: return "ESTOP"; case Fault::REMOTE_STOP: return "REMOTE_STOP";
    case Fault::WATCHDOG: return "WATCHDOG"; case Fault::LOOP_OVERRUN: return "LOOP_OVERRUN"; case Fault::INFERENCE: return "INFERENCE";
    case Fault::NO_RESPONSE: return "NO_RESPONSE"; case Fault::SWITCH_FAILED: return "SWITCH_FAILED"; case Fault::LOCK_LOST: return "LOCK_LOST";
    case Fault::FSM_CHANGED: return "FSM_CHANGED"; case Fault::UNSTABLE: return "UNSTABLE"; case Fault::SIGNAL: return "SIGNAL"; case Fault::REMOTE_DAMP: return "REMOTE_DAMP";
  }
  return "?";
}

bool validate(const GuardConfig& c, std::string& err) {
  auto bad = [&](const char* n, double v, const char* rng) { err = std::string(n) + " = " + std::to_string(v) + " out of range " + rng; return false; };
  if (!(c.state_stale_s >= 0.02 && c.state_stale_s <= 0.2)) return bad("state_stale_s", c.state_stale_s, "[0.02, 0.2]");
  if (!(c.state_frozen_ticks >= 2 && c.state_frozen_ticks <= 20)) return bad("state_frozen_ticks", c.state_frozen_ticks, "[2, 20]");
  if (!(c.limit_fault_tol_rad >= 0 && c.limit_fault_tol_rad <= 0.05)) return bad("limit_fault_tol_rad", c.limit_fault_tol_rad, "[0, 0.05] (hardware limit: may only be tightened)");
  if (!(c.speed_fault_frac >= 0.5 && c.speed_fault_frac <= 1.0)) return bad("speed_fault_frac", c.speed_fault_frac, "[0.5, 1.0] (hardware limit: never above 1.0)");
  if (!(c.unknown_speed_limit >= 1 && c.unknown_speed_limit <= 20)) return bad("unknown_speed_limit", c.unknown_speed_limit, "[1, 20]");
  if (!(c.torque_meas_fault_frac >= 0.5 && c.torque_meas_fault_frac <= 1.5)) return bad("torque_meas_fault_frac", c.torque_meas_fault_frac, "[0.5, 1.5] (x rated peak torque; measured tau_est may overshoot it briefly)");
  if (!(c.torque_meas_fault_ticks >= 1 && c.torque_meas_fault_ticks <= 50)) return bad("torque_meas_fault_ticks", c.torque_meas_fault_ticks, "[1, 50]");
  if (!(c.max_tilt_rad >= 0.6 && c.max_tilt_rad <= 1.5)) return bad("max_tilt_rad", c.max_tilt_rad, "[0.6, 1.5]");
  if (!(c.max_gyro_rad_s >= 2 && c.max_gyro_rad_s <= 25)) return bad("max_gyro_rad_s", c.max_gyro_rad_s, "[2, 25]");
  if (!(c.pos_margin_rad >= 0 && c.pos_margin_rad <= 0.1)) return bad("pos_margin_rad", c.pos_margin_rad, "[0, 0.1]");
  if (!(c.target_speed_frac >= 0.1 && c.target_speed_frac <= 1.0)) return bad("target_speed_frac", c.target_speed_frac, "[0.1, 1.0] (hardware speed limit)");
  if (!(c.torque_cmd_frac >= 0.1 && c.torque_cmd_frac <= 1.0)) return bad("torque_cmd_frac", c.torque_cmd_frac, "[0.1, 1.0] (hardware effort limit)");
  if (!(c.diverge_rad >= 0.3 && c.diverge_rad <= 3.0)) return bad("diverge_rad", c.diverge_rad, "[0.3, 3.0]");
  if (!(c.diverge_ticks >= 2 && c.diverge_ticks <= 50)) return bad("diverge_ticks", c.diverge_ticks, "[2, 50]");
  if (!(c.loop_overrun_factor >= 1.5 && c.loop_overrun_factor <= 5.0)) return bad("loop_overrun_factor", c.loop_overrun_factor, "[1.5, 5.0]");
  // ---- V2.11 reference-aware NO_RESPONSE: every new condition can be switched off (>= 1e6) which restores the legacy single-condition rule
  auto off_or = [](double v, double lo, double hi) { return v >= NoRespDetector::OFF || (v >= lo && v <= hi); };
  if (!(c.noresp_err_rad >= 0.3 && c.noresp_err_rad <= 3.0)) return bad("noresp_err_rad", c.noresp_err_rad, "[0.3, 3.0]");
  if (!off_or(c.noresp_approach_rad_s, 0.05, 5.0)) return bad("noresp_approach_rad_s", c.noresp_approach_rad_s, "[0.05, 5.0] or >= 1e6 (= off, legacy)");
  if (!off_or(c.noresp_cmd_step_rad, 0.05, 1.0)) return bad("noresp_cmd_step_rad", c.noresp_cmd_step_rad, "[0.05, 1.0] rad per tick or >= 1e6 (= off, legacy)");
  if (!off_or(c.noresp_ref_speed_rad_s, 1.0, 30.0)) return bad("noresp_ref_speed_rad_s", c.noresp_ref_speed_rad_s, "[1.0, 30.0] rad/s or >= 1e6 (= off, legacy)");
  if (!off_or(c.noresp_ref_err_rad, 0.1, 3.0)) return bad("noresp_ref_err_rad", c.noresp_ref_err_rad, "[0.1, 3.0] rad or >= 1e6 (= off, legacy)");
  if (!(c.noresp_hard_rad >= 1.0 && c.noresp_hard_rad <= 4.0)) return bad("noresp_hard_rad", c.noresp_hard_rad, "[1.0, 4.0]");
  if (!(c.noresp_hard_rad >= c.noresp_err_rad)) return bad("noresp_hard_rad", c.noresp_hard_rad, ">= noresp_err_rad / diverge_rad (the absolute emergency is the outer threshold)");
  if (!off_or(c.noresp_track_err_rad, 0.3, 3.0)) return bad("noresp_track_err_rad", c.noresp_track_err_rad, "[0.3, 3.0] rad or >= 1e6 (= off)");
  if (!off_or(c.noresp_track_rms_rad, 0.2, 3.0)) return bad("noresp_track_rms_rad", c.noresp_track_rms_rad, "[0.2, 3.0] rad or >= 1e6 (= off)");
  // ---- V2.11 JOINT_LIMIT fault tolerance per joint group (the hardware limits themselves are never changed by this)
  if (!(c.limit_fault_tol_waist_rad >= 0 && c.limit_fault_tol_waist_rad <= 0.2)) return bad("limit_fault_tol_waist_rad", c.limit_fault_tol_waist_rad, "[0, 0.2] (waist_roll / waist_pitch only)");
  return true;
}

SafetyGuard::SafetyGuard(const Params& p, const GuardConfig& c) : p_(p), c_(c) {
  for (int i = 0; i < N; i++) speed_lim_[i] = p.vel_known[i] ? p.vel_lim[i] : c.unknown_speed_limit;
  for (int i = 0; i < N; i++) limit_tol_[i] = is_waist_joint(p.names[i]) ? c.limit_fault_tol_waist_rad : c.limit_fault_tol_rad;  // V2.11: tolerance per joint group
  kp_cap_ = p.kp;  // never above the frozen yaml gains
  prev_target_.setZero();
}

// V2.11: the two waist joints whose MEASURED position may overshoot the hard limit by limit_fault_tol_waist_rad (waist_yaw keeps the general tolerance)
bool is_waist_joint(const std::string& n) { return n == "waist_roll_joint" || n == "waist_pitch_joint" || n == "waist_roll" || n == "waist_pitch"; }

static double sgn0(double x) { return x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0; }
static std::string f2s(double v) { if (!std::isfinite(v)) return "nan"; char b[32]; snprintf(b, sizeof b, "%.2f", v); return b; }

// ------------------------------------------------------------------ V2.11 reference-aware NO_RESPONSE detector
NoRespDetector::NoRespDetector(const GuardConfig& c, const std::vector<std::string>& names) : c_(c), names_(names) {
  noresp_err_rad = c.noresp_err_rad;
  for (int i = 0; i < N && i < (int)names.size(); i++) {  // arm joints (shoulder / elbow / wrist) are excluded from the per-joint fallback
    const std::string& n = names[i];
    track_joint_[i] = !(n.find("shoulder") != std::string::npos || n.find("elbow") != std::string::npos || n.find("wrist") != std::string::npos);
  }
  reset();
}

void NoRespDetector::reset() {
  cnt_.fill(0); tcnt_.fill(0); hard_cnt_ = 0; rms_cnt_ = 0; worst_ = -1; worst_err_ = 0; rms_ = NAN;
  err_.fill(0); dq_.fill(0); appr_.fill(0); step_.fill(0); ref_.fill(0); referr_.fill(NAN);
}

NoRespVerdict NoRespDetector::update(const Vec& q, const Vec& dq, const Vec& cmd, const Vec& cmd_prev, const std::array<float, N>& ref_speed, const std::array<float, N>* ref_jp, bool force) {
  NoRespVerdict v;
  // ---- per-joint numbers of this tick (kept for the reason string)
  double dv = -1; int hj = -1;
  for (int i = 0; i < N; i++) {
    const double e = std::fabs(q[i] - cmd[i]);  // NaN (no finite command for that joint) never counts: every comparison below is false
    err_[i] = e; dq_[i] = dq[i]; appr_[i] = dq[i] * sgn0(cmd[i] - q[i]); step_[i] = std::fabs(cmd[i] - cmd_prev[i]); ref_[i] = ref_speed[i];
    if (std::isfinite(e)) max_err = std::max(max_err, e);
    if (e > dv) { dv = e; hj = i; }
  }
  // ---- ABSOLUTE emergency: the legacy rule at the outer threshold, no approach / slew / reference exemptions
  hard_cnt_ = (dv > c_.noresp_hard_rad) ? hard_cnt_ + 1 : 0;
  if (hard_cnt_ >= c_.diverge_ticks) {
    worst_ = hj; worst_err_ = dv;
    v.fault = true; v.hard = true; v.joint = hj; v.ticks = hard_cnt_;
    return v;
  }
  // ---- reference error (only while a valid dance reference exists): condition (e) of the dynamic rule + the TRACKING_LOST fallback
  bool have_ref = ref_jp != nullptr;
  rms_ = NAN;
  if (have_ref) {
    double sq = 0, sq_body = 0;
    int n_body = 0;
    bool wrist_far = false;
    for (int i = 0; i < N; i++) {
      referr_[i] = std::fabs(q[i] - (*ref_jp)[i]);
      sq += referr_[i] * referr_[i];
      if (track_joint_[i]) { sq_body += referr_[i] * referr_[i]; n_body++; }
      else if (referr_[i] > c_.noresp_wrist_warn_rad) wrist_far = true;   // V2.13 E5: WARN only, never a fault
      max_ref_err = std::max(max_ref_err, std::isfinite(referr_[i]) ? referr_[i] : 0.0);
      tcnt_[i] = (track_joint_[i] && referr_[i] > c_.noresp_track_err_rad) ? tcnt_[i] + 1 : 0;
      max_track_streak = std::max(max_track_streak, tcnt_[i]);
    }
    rms_ = std::sqrt(sq / N);                                        // diagnostic (all 29), logged as max_ref_rms
    const double rms_body = n_body > 0 ? std::sqrt(sq_body / n_body) : 0.0;   // V2.13 E5: the rule uses the 15 leg+waist joints
    max_ref_rms = std::max(max_ref_rms, rms_);
    max_ref_rms_body = std::max(max_ref_rms_body, rms_body);
    rms_cnt_ = rms_body > c_.noresp_track_rms_rad ? rms_cnt_ + 1 : 0;
    max_track_streak = std::max(max_track_streak, rms_cnt_);
    wrist_warn_ticks = wrist_far ? wrist_warn_ticks + 1 : 0;
  } else {
    referr_.fill(NAN); tcnt_.fill(0); rms_cnt_ = 0; wrist_warn_ticks = 0;
  }
  // ---- dynamic, per-joint rule (a) AND (b) AND (c) AND (d) AND (e); the streak of a joint resets as soon as ANY condition fails
  int best = -1;
  double best_err = -1;
  for (int i = 0; i < N; i++) {
    bool ok = force || (err_[i] > noresp_err_rad && appr_[i] < c_.noresp_approach_rad_s && step_[i] < c_.noresp_cmd_step_rad && ref_[i] < c_.noresp_ref_speed_rad_s &&
                        (!have_ref || referr_[i] > c_.noresp_ref_err_rad));
    cnt_[i] = ok ? cnt_[i] + 1 : 0;
    if (cnt_[i] > max_streak) max_streak = cnt_[i];
    if (ok && (best < 0 || cnt_[i] > cnt_[best] || (cnt_[i] == cnt_[best] && err_[i] > best_err))) { best = i; best_err = err_[i]; }
  }
  if (best >= 0 && cnt_[best] >= c_.diverge_ticks) {
    v.fault = true; v.joint = best; v.ticks = cnt_[best]; v.forced = force;
    return v;
  }
  // ---- fallback: the joint(s) left the REFERENCE for diverge_ticks ticks although the command error rule did not fire
  if (have_ref) {
    int tb = -1;
    for (int i = 0; i < N; i++) if (tcnt_[i] >= c_.diverge_ticks && (tb < 0 || referr_[i] > referr_[tb])) tb = i;
    if (tb >= 0) { v.fault = true; v.tracking_lost = true; v.joint = tb; v.ticks = tcnt_[tb]; return v; }
    if (rms_cnt_ >= c_.diverge_ticks) {
      tb = 0;
      for (int i = 1; i < N; i++) if (referr_[i] > referr_[tb]) tb = i;
      v.fault = true; v.tracking_lost = true; v.rms = true; v.joint = tb; v.ticks = rms_cnt_;
      return v;
    }
  }
  v.joint = best;
  v.ticks = best >= 0 ? cnt_[best] : 0;
  return v;
}

std::string NoRespDetector::counters_text(int n) const {
  // the n joints with the longest streaks (ties: the larger error), every one with the numbers of its last evaluation
  std::vector<int> idx;
  for (int i = 0; i < N; i++) idx.push_back(i);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return cnt_[a] != cnt_[b] ? cnt_[a] > cnt_[b] : err_[a] > err_[b]; });
  std::string s;
  for (int k = 0; k < n && k < (int)idx.size(); k++) {
    const int i = idx[k];
    char b[200];
    snprintf(b, sizeof b, "%s%s err %s dq %s appr %s cmd_step %s ref_spd %s ref_err %s cnt %d", k ? " | " : "", names_[i].c_str(), f2s(err_[i]).c_str(), f2s(dq_[i]).c_str(), f2s(appr_[i]).c_str(),
             f2s(step_[i]).c_str(), f2s(ref_[i]).c_str(), f2s(referr_[i]).c_str(), cnt_[i]);
    s += b;
  }
  return s;
}

std::string NoRespDetector::reason(const NoRespVerdict& v) const {
  const int i = v.joint >= 0 ? v.joint : 0;
  char b[220];
  if (v.tracking_lost) {
    snprintf(b, sizeof b, "|q - ref_jp| %s rad > %.2g for %d ticks while the reference was valid (robot stopped following the dance)", v.rms ? f2s(rms_).c_str() : f2s(referr_[i]).c_str(),
             v.rms ? c_.noresp_track_rms_rad : c_.noresp_track_err_rad, v.ticks);
    std::string s = std::string("TRACKING_LOST: ") + (v.rms ? std::string("RMS over the leg+waist joints ") : "joint " + names_[i] + " ") + b;
    if (!v.rms) { snprintf(b, sizeof b, " [limits: one joint > %.2g, RMS > %.2g, ticks=%d]", c_.noresp_track_err_rad, c_.noresp_track_rms_rad, c_.diverge_ticks); s += b; }
    else { snprintf(b, sizeof b, " [worst %s %s rad]", names_[i].c_str(), f2s(referr_[i]).c_str()); s += b; }
    return s;
  }
  const double e = v.hard ? worst_err_ : err_[i];
  const std::string head = "|q - q_cmd| " + f2s(e) + " rad > " + f2s(v.hard ? c_.noresp_hard_rad : noresp_err_rad) + " for " + std::to_string(v.ticks) + " ticks (command not followed)";
  std::string why;
  if (v.hard) why = " ABSOLUTE emergency (no approach / slew / reference exemption); worst joint " + (worst_ >= 0 ? names_[worst_] : std::string("?")) + " err " + f2s(worst_err_) + " rad";
  else if (v.forced) why = " SIM INJECT (forced)";
  else why = "; joint " + names_[i] + " not approaching the command (dq*sign(q_cmd-q) < " + f2s(c_.noresp_approach_rad_s) + " rad/s), static command (step < " + f2s(c_.noresp_cmd_step_rad) +
            " rad/tick), reference not in a fast transition (< " + f2s(c_.noresp_ref_speed_rad_s) + " rad/s), away from the reference (> " + f2s(c_.noresp_ref_err_rad) + " rad)";
  snprintf(b, sizeof b, " [limits err>%.2g hard>%.2g ticks=%d]", noresp_err_rad, c_.noresp_hard_rad, c_.diverge_ticks);
  return head + why + b + "; per-joint (err dq approach cmd_step ref_speed ref_err streak): " + counters_text(3);
}

Fault SafetyGuard::trip(Fault f, const std::string& detail, double t) {
  if (fault_ == Fault::NONE) { fault_ = f; events_.push_back({t, f, detail}); }
  return fault_;
}

Fault SafetyGuard::check_state(const Vec& q, const Vec& dq, const Vec& tau, const std::array<double, 4>& quat, const std::array<double, 3>& gyro, bool has_tick,
                               uint32_t tick, double age_s, double t) {
  char b[256];
  if (tripped()) return fault_;
  if (age_s > c_.state_stale_s) {
    snprintf(b, sizeof b, "lowstate age %.0f ms > %.0f ms", age_s * 1e3, c_.state_stale_s * 1e3);
    return trip(Fault::COMM_TIMEOUT, b, t);
  }
  if (has_tick) {
    if (have_tick_ && tick == last_tick_) {
      if (++same_tick_ >= c_.state_frozen_ticks) {
        snprintf(b, sizeof b, "tick %u unchanged for %d control ticks", tick, same_tick_);
        return trip(Fault::STATE_FROZEN, b, t);
      }
    } else same_tick_ = 0;
    last_tick_ = tick; have_tick_ = true;
  }
  bool finite = q.allFinite() && dq.allFinite() && tau.allFinite();
  for (double v : quat) finite = finite && std::isfinite(v);
  for (double v : gyro) finite = finite && std::isfinite(v);
  if (!finite) return trip(Fault::STATE_INVALID, "non-finite or mis-sized state", t);
  double qn = std::sqrt(quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3]);
  if (!(qn > 0.9 && qn < 1.1)) { snprintf(b, sizeof b, "IMU quaternion norm %.3f", qn); return trip(Fault::STATE_INVALID, b, t); }
  double qx = quat[1] / qn, qy = quat[2] / qn;
  // joint position beyond the hard limit (+tol). V2.11: the tolerance is per joint group (waist_roll / waist_pitch: limit_fault_tol_waist_rad, the G1 waist
  // overshoots its stop by ~0.08 rad under load); pos_lo / pos_hi themselves (the hardware limits, the command clip) are untouched.
  double worst = -1e9, worst_over = -1e9; int wi = 0;
  for (int i = 0; i < N; i++) {
    const double w = std::max(p_.pos_lo[i] - q[i], q[i] - p_.pos_hi[i]);
    if (w > worst) { worst = w; wi = i; }
    stats.min_q_margin = std::min(stats.min_q_margin, -w);
    worst_over = std::max(worst_over, w - limit_tol_[i]);
  }
  if (worst_over > 0) {
    snprintf(b, sizeof b, "%s q=%.3f outside [%.3f,%.3f] by %.3f (tolerance %.3f)", p_.names[wi].c_str(), q[wi], p_.pos_lo[wi], p_.pos_hi[wi], worst, limit_tol_[wi]);
    return trip(Fault::JOINT_LIMIT, b, t);
  }
  double rmax = 0; int ri = 0;
  for (int i = 0; i < N; i++) { double r = std::fabs(dq[i]) / speed_lim_[i]; if (r > rmax) { rmax = r; ri = i; } }
  stats.max_dq_ratio = std::max(stats.max_dq_ratio, rmax);
  if (rmax > c_.speed_fault_frac) {
    snprintf(b, sizeof b, "%s |dq|=%.2f rad/s > %.2f*%.1f", p_.names[ri].c_str(), std::fabs(dq[ri]), c_.speed_fault_frac, speed_lim_[ri]);
    return trip(Fault::JOINT_SPEED, b, t);
  }
  double temax = 0;
  for (int i = 0; i < N; i++) {
    double te = std::fabs(tau[i]) / p_.effort_lim[i];
    temax = std::max(temax, te);
    tau_count_[i] = te > c_.torque_meas_fault_frac ? tau_count_[i] + 1 : 0;
  }
  stats.max_tau_ratio = std::max(stats.max_tau_ratio, temax);
  for (int i = 0; i < N; i++)
    if (tau_count_[i] >= c_.torque_meas_fault_ticks) {
      snprintf(b, sizeof b, "%s |tau_est|=%.1f > effort %.0f for %d ticks", p_.names[i].c_str(), std::fabs(tau[i]), p_.effort_lim[i], tau_count_[i]);
      return trip(Fault::TORQUE_SUSTAINED, b, t);
    }
  double zz = 1.0 - 2.0 * (qx * qx + qy * qy);
  double tilt = std::acos(std::max(-1.0, std::min(1.0, zz)));
  stats.max_tilt = std::max(stats.max_tilt, tilt);
  if (tilt > c_.max_tilt_rad) { snprintf(b, sizeof b, "tilt %.2f rad > %.2f", tilt, c_.max_tilt_rad); return trip(Fault::TILT, b, t); }
  double g = std::sqrt(gyro[0] * gyro[0] + gyro[1] * gyro[1] + gyro[2] * gyro[2]);
  stats.max_gyro = std::max(stats.max_gyro, g);
  if (g > c_.max_gyro_rad_s) { snprintf(b, sizeof b, "|gyro| %.1f rad/s > %.1f", g, c_.max_gyro_rad_s); return trip(Fault::GYRO, b, t); }
  return Fault::NONE;
}

const char* clip_reason_text(uint8_t m) {
  static thread_local char b[96];
  b[0] = 0;
  auto add = [&](const char* n) { if (b[0]) strcat(b, "|"); strcat(b, n); };
  if (m & CLIP_POS) add("POS_LIMIT");
  if (m & CLIP_SLEW) add("SLEW");
  if (m & CLIP_TORQUE) add("TORQUE");
  if (m & CLIP_POS2) add("POS_LIMIT_AFTER_TORQUE");
  if (m & CLIP_KP) add("KP_CAP");
  return b;
}

CmdOut SafetyGuard::filter_command(const Vec& q_t_in, const Vec& kp_in, const Vec& kd_in, const Vec& q, const Vec& dq, double dt, double t, FilterTrace* tr, bool allow_ff) {
  CmdOut o;
  o.q = q_t_in; o.kp = kp_in; o.kd = kd_in; o.dq.setZero(); o.tau.setZero(); o.tau_train.setZero();  // dq_target forced 0, tau_ff 0 unless torque_ff
  if (!(q_t_in.allFinite() && kp_in.allFinite() && kd_in.allFinite())) { trip(Fault::CMD_INVALID, "non-finite command", t); throw GuardReject("non-finite command"); }
  stats.cmds++;
  if ((kp_in.array() < 0).any() || (kd_in.array() < 0).any()) { trip(Fault::CMD_INVALID, "negative gain", t); throw GuardReject("negative gain"); }
  Vec kp_before = o.kp;
  o.kp = o.kp.cwiseMin(kp_cap_);
  // 1) clip the target inside the joint limits with margin
  Vec lo = p_.pos_lo.array() + c_.pos_margin_rad, hi = p_.pos_hi.array() - c_.pos_margin_rad;
  Vec cl = o.q.cwiseMax(lo).cwiseMin(hi);
  if (cl != o.q) stats.pos_clipped++;
  Vec after_pos = cl;
  o.q = cl;
  // 2) target slew limit (seeded with the measured q when taking control)
  if (!have_prev_) { prev_target_ = q; have_prev_ = true; }
  Vec prev_before = prev_target_;
  Vec step = speed_lim_ * c_.target_speed_frac * dt;
  Vec sl = o.q.cwiseMax(prev_target_ - step).cwiseMin(prev_target_ + step);
  if (sl != o.q) stats.slew_clipped++;
  Vec after_slew = sl;
  o.q = sl;
  // 3) PD torque limit by shrinking the position error: tau = kp*e - kd*dq must stay within frac*effort
  bool tclip = false;
  Vec tau_pre = Vec::Zero(), tau_lim = Vec::Zero();
  std::array<bool, N> tclip_j{};
  for (int i = 0; i < N; i++) {
    if (o.kp[i] <= 0) continue;
    double Lt = c_.torque_cmd_frac * p_.effort_lim[i], a = o.kd[i] * dq[i];
    double e_lo = (-Lt + a) / o.kp[i], e_hi = (Lt + a) / o.kp[i], e = o.q[i] - q[i];
    tau_pre[i] = o.kp[i] * e - a;
    tau_lim[i] = Lt;
    double ec = std::max(e_lo, std::min(e_hi, e));
    if (ec != e) { tclip = true; tclip_j[i] = true; }
    o.q[i] = q[i] + ec;
  }
  if (tclip) stats.torque_clipped++;
  Vec after_torque = o.q;
  o.q = o.q.cwiseMax(lo).cwiseMin(hi);
  prev_target_ = o.q;
  // training-equivalent torque of the UNCLIPPED target (logged always); sent as feed-forward only with torque_ff
  for (int i = 0; i < N; i++) {
    const double Lt = c_.torque_cmd_frac * p_.effort_lim[i];
    const double want = std::max(-Lt, std::min(Lt, kp_in[i] * (q_t_in[i] - q[i]) - kd_in[i] * dq[i]));
    o.tau_train[i] = want;
    if (c_.torque_ff && allow_ff && o.kp[i] > 0) {
      const double have = o.kp[i] * (o.q[i] - q[i]) - o.kd[i] * dq[i];
      o.tau[i] = std::max(-Lt, std::min(Lt, want - have));
    }
  }
  if (tr) {
    tr->raw = q_t_in; tr->after_pos = after_pos; tr->after_slew = after_slew; tr->after_torque = after_torque; tr->final_q = o.q;
    tr->lo = lo; tr->hi = hi; tr->prev_target = prev_before; tr->slew_step = step; tr->tau_pre_nm = tau_pre; tr->tau_lim_nm = tau_lim;
    tr->n_clipped = 0; tr->any_mask = 0;
    for (int i = 0; i < N; i++) {
      uint8_t m = 0;
      if (after_pos[i] != q_t_in[i]) m |= CLIP_POS;
      if (after_slew[i] != after_pos[i]) m |= CLIP_SLEW;
      if (tclip_j[i]) m |= CLIP_TORQUE;  // (q + (target - q) differs from target by rounding: only a real torque clip counts)
      if (o.q[i] != after_torque[i]) m |= CLIP_POS2;
      if (o.kp[i] != kp_before[i]) m |= CLIP_KP;
      tr->mask[i] = m;
      if (m) tr->n_clipped++;
      tr->any_mask |= m;
    }
  }
  return o;
}

}  // namespace pm

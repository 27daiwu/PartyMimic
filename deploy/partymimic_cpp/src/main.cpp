// partymimic: single executable of the C++ PartyMimic G1 deployment.
//   partymimic service   remote-controller listener + voice + guardian/runner supervisor (what ./start.sh runs; READ-ONLY on the robot)
//   partymimic runner    one F1+F3 -> L1+A cycle (spawned by the service): load, check, take over, run the window, hand back
//   partymimic guardian  independent watchdog process (takes over if the runner dies / hangs)
//   partymimic release   operator hand-back of a robot stuck in user control
//   partymimic selfcheck offline checks (no robot connection)
//   partymimic logtool   offline log tools: finalize (salvage run_report after a crash) | check (integrity) | replay (bit-exact policy replay of obs.bin)
#include <unistd.h>

#include <climits>
#include <cmath>
#include <sys/utsname.h>

#include "pm/identity.hpp"
#include "pm/version.hpp"
#include <cstdio>
#include <cstring>

#include "pm/app.hpp"
#include "pm/audio.hpp"

namespace pm {

Paths Paths::resolve() {
  Paths p;
  if (const char* e = getenv("PM_ROOT")) p.root = e;
  else {
    char b[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
    std::string exe = n > 0 ? std::string(b, (size_t)n) : "";
    std::string dir = exe.substr(0, exe.find_last_of('/'));
    p.root = dir.substr(0, dir.find_last_of('/'));
  }
  p.config_yaml = getenv("PM_CONFIG") ? getenv("PM_CONFIG") : p.root + "/config.yaml";
  p.logs = getenv("PM_LOGS") ? getenv("PM_LOGS") : p.root + "/logs";
  p.cfg = Config::load(p.config_yaml, p.root);
  return p;
}

bool Paths::select_dance(const std::string& name, std::string& err) {
  if (!cfg.ok()) { err = cfg.err; return false; }
  const DanceCfg* d = name.empty() ? cfg.first_enabled() : cfg.find(name);
  if (d && !d->enabled) { err = "dance '" + d->name + "' is DISABLED in config.yaml (enabled: false): set enabled: true (and restart) to use it"; return false; }
  if (!d) { err = "unknown dance '" + name + "' (config.yaml dances: " + [&] { std::string s; for (auto& x : cfg.dances) s += (s.empty() ? "" : ", ") + x.name; return s; }() + ")"; return false; }
  dance.name = d->name; dance.onnx = root + "/" + d->onnx; dance.params = root + "/" + d->params; dance.motion = root + "/" + d->motion;
  dance.sha_onnx = d->sha_onnx; dance.sha_params = d->sha_params; dance.sha_motion = d->sha_motion; dance.run_s = d->run_s;
  identity_set_dance(d->name);
  return true;
}

bool Args::parse(int argc, char** argv, const std::set<std::string>& flag_names, std::string& err) {
  for (int i = 0; i < argc; i++) {
    std::string a = argv[i];
    if (a.rfind("--", 0) != 0) { err = "unexpected argument " + a; return false; }
    if (flag_names.count(a)) { flags.insert(a); continue; }
    if (i + 1 >= argc) { err = "missing value for " + a + " (an unknown option is read as \"--key value\"; value-less flags must be listed in flags_service/flags_runner/flags_guardian in app.hpp)"; return false; }
    kv[a] = argv[++i];
  }
  return true;
}

std::vector<std::string> guardian_cmdline(const GuardianCmd& c) {
  std::vector<std::string> a = {c.self, "guardian", "--iface", c.iface, "--domain", std::to_string(c.domain), "--report", c.report, "--max-run-s", "604800"};
  if (c.sim) a.push_back("--sim");
  if (!c.entry_fsm.empty()) { a.push_back("--entry-fsm"); a.push_back(c.entry_fsm); }
  if (!c.expect_id.empty()) { a.push_back("--expect-id"); a.push_back(c.expect_id); }  // the child refuses to run if it is another build / config than the service that starts it
  if (!c.dance.empty()) { a.push_back("--dance"); a.push_back(c.dance); }
  return a;
}
std::vector<std::string> runner_cmdline(const RunnerCmd& c) {
  std::vector<std::string> a = {c.self, "runner", "--iface", c.iface, "--domain", std::to_string(c.domain), "--run-s", std::to_string(c.run_s), "--ref-mode", c.ref_mode, "--authority-max", std::to_string(c.authority),
                                "--ramp-s", std::to_string(c.ramp_s), "--end-hold-s", std::to_string(c.end_hold_s),
                                "--wait-go", c.go_file, "--status-file", c.status_file};
  if (c.standby) { a.push_back("--standby"); a.push_back("--trigger-file"); a.push_back(c.trigger_file); }  // V1.5.1: pre-warmed runner; the run directory arrives with the trigger
  else { a.push_back("--run-dir"); a.push_back(c.run_dir); }
  if (c.allow_partial) a.push_back("--allow-partial-authority");
  if (c.check_only) a.push_back("--check-only");
  if (c.torque_ff) a.push_back("--torque-ff");
  if (c.no_torque_ff) a.push_back("--no-torque-ff");
  if (!c.entry_fsm.empty()) { a.push_back("--entry-fsm"); a.push_back(c.entry_fsm); }
  if (!c.mode_name.empty()) { a.push_back("--mode"); a.push_back(c.mode_name); }
  if (!c.announced_file.empty()) { a.push_back("--announced-file"); a.push_back(c.announced_file); }  // V1.6: the service reports "announcement finished" through this file
  if (!c.announce_wait_s.empty()) { a.push_back("--announce-wait-s"); a.push_back(c.announce_wait_s); }
  if (!c.unconfirmed_hold_s.empty()) { a.push_back("--unconfirmed-hold-s"); a.push_back(c.unconfirmed_hold_s); }
  if (c.sim) a.push_back("--sim");
  if (!c.expect_id.empty()) { a.push_back("--expect-id"); a.push_back(c.expect_id); }
  if (!c.dance.empty()) { a.push_back("--dance"); a.push_back(c.dance); }
  return a;
}

void Site::apply_to(SessionConfig& s) const {
  s.exit = exit;
  s.watchdog_s = watchdog_s;
  s.max_entry_tilt_rad = max_entry_tilt_rad;
  s.quiescent_dq = quiescent_dq;
  s.min_state_hz = min_state_hz;
}

Site Site::from_config(const Config& cfg) {
  Site s;
  const KV& kv = cfg.runtime;
  if (!cfg.ok()) { s.err = cfg.err; return s; }
  auto e = kv.ints("entry_fsm_allowed");
  if (!e.empty()) s.entry_allowed = e;
  s.oem_confirmed = kv.num("oem_lowcmd_confirmed", 0) != 0;
  s.oem_expected_writers = (int)kv.num("oem_lowcmd_expected_writers", -1);
  s.iface = kv.str("iface", "");
  if (s.iface == "auto") s.iface = "";
  s.run_s = kv.num("run_s", 1.0);
  s.authority = kv.num("authority", 0.3);
  s.ref_mode = kv.str("ref_mode", "running");
  s.ramp_s = kv.num("ramp_s", s.ramp_s);
  s.end_hold_s = kv.num("end_hold_s", s.end_hold_s);
  s.allow_partial_authority = kv.num("allow_partial_authority", 0) != 0;
  s.tts = kv.num("tts", 1) != 0;
  s.tts_volume = (int)kv.num("tts_volume", 100);
  s.lead_in_s = kv.num("lead_in_s", s.lead_in_s);
  s.settle_stable_s = kv.num("settle_stable_s", s.settle_stable_s);
  s.settle_timeout_s = kv.num("settle_timeout_s", s.settle_timeout_s);
  s.log_preroll_s = kv.num("log_preroll_s", s.log_preroll_s);
  s.log_post_exit_s = kv.num("log_post_exit_s", s.log_post_exit_s);
  s.log_mode = kv.str("log_mode", s.log_mode);
  s.log_trace_hz = (int)kv.num("log_trace_hz", s.log_trace_hz);
  s.log_fault_pre_s = kv.num("log_fault_pre_s", s.log_fault_pre_s);
  s.log_fault_post_s = kv.num("log_fault_post_s", s.log_fault_post_s);
  s.log_obs = kv.num("log_obs", 1) != 0;
  s.log_state_stream = kv.num("log_state_stream", 1) != 0;
  s.log_min_free_mb = kv.num("log_min_free_mb", s.log_min_free_mb);
  s.announce_wait_s = kv.num("announce_wait_s", s.announce_wait_s);
  s.announce_max_s = kv.num("announce_max_s", s.announce_max_s);
  s.announce_s_per_char = kv.num("announce_s_per_char", s.announce_s_per_char);
  s.standby_max = (int)kv.num("standby_max", s.standby_max);
  s.log_keep_runs = (int)kv.num("log_keep_runs", s.log_keep_runs);
  s.log_max_mb = kv.num("log_max_mb", s.log_max_mb);
  s.max_run_s = kv.num("max_run_s", s.max_run_s);
  s.max_authority = kv.num("max_authority", s.max_authority);
  s.watchdog_s = kv.num("watchdog_s", s.watchdog_s);
  s.max_entry_tilt_rad = kv.num("max_entry_tilt_rad", s.max_entry_tilt_rad);
  s.quiescent_dq = kv.num("quiescent_dq", s.quiescent_dq);
  s.min_state_hz = kv.num("min_state_hz", s.min_state_hz);
  GuardConfig& g = s.guard;
  g.state_stale_s = kv.num("state_stale_s", g.state_stale_s);
  g.state_frozen_ticks = (int)kv.num("state_frozen_ticks", g.state_frozen_ticks);
  g.limit_fault_tol_rad = kv.num("limit_fault_tol_rad", g.limit_fault_tol_rad);
  g.speed_fault_frac = kv.num("speed_fault_frac", g.speed_fault_frac);
  g.unknown_speed_limit = kv.num("unknown_speed_limit", g.unknown_speed_limit);
  g.torque_meas_fault_frac = kv.num("torque_meas_fault_frac", g.torque_meas_fault_frac);
  g.torque_meas_fault_ticks = (int)kv.num("torque_meas_fault_ticks", g.torque_meas_fault_ticks);
  g.max_tilt_rad = kv.num("max_tilt_rad", g.max_tilt_rad);
  g.max_gyro_rad_s = kv.num("max_gyro_rad_s", g.max_gyro_rad_s);
  g.pos_margin_rad = kv.num("pos_margin_rad", g.pos_margin_rad);
  g.target_speed_frac = kv.num("target_speed_frac", g.target_speed_frac);
  g.torque_cmd_frac = kv.num("torque_cmd_frac", g.torque_cmd_frac);
  g.diverge_rad = kv.num("diverge_rad", g.diverge_rad);
  g.diverge_ticks = (int)kv.num("diverge_ticks", g.diverge_ticks);
  g.loop_overrun_factor = kv.num("loop_overrun_factor", g.loop_overrun_factor);
  // V2.11 reference-aware NO_RESPONSE + per-group JOINT_LIMIT tolerance (all optional: existing config.yaml files keep working; see pm/guard.hpp)
  g.limit_fault_tol_waist_rad = kv.num("limit_fault_tol_waist_rad", g.limit_fault_tol_waist_rad);
  g.noresp_err_rad = kv.has("noresp_err_rad") ? kv.num("noresp_err_rad", g.noresp_err_rad) : g.diverge_rad;   // same threshold as the old key unless set explicitly
  g.noresp_approach_rad_s = kv.num("noresp_approach_rad_s", g.noresp_approach_rad_s);
  g.noresp_cmd_step_rad = kv.num("noresp_cmd_step_rad", g.noresp_cmd_step_rad);
  g.noresp_ref_speed_rad_s = kv.num("noresp_ref_speed_rad_s", g.noresp_ref_speed_rad_s);
  g.noresp_ref_err_rad = kv.num("noresp_ref_err_rad", g.noresp_ref_err_rad);
  g.noresp_hard_rad = kv.num("noresp_hard_rad", g.noresp_hard_rad);
  g.noresp_track_err_rad = kv.num("noresp_track_err_rad", g.noresp_track_err_rad);
  g.noresp_track_rms_rad = kv.num("noresp_track_rms_rad", g.noresp_track_rms_rad);
  g.torque_ff = kv.num("guard_torque_ff", 0) != 0;
  ExitConfig& x = s.exit;
  x.fallen_tilt_rad = kv.num("fallen_tilt_rad", x.fallen_tilt_rad);
  x.unstable_tilt_rad = kv.num("unstable_tilt_rad", x.unstable_tilt_rad);
  x.unstable_soft_tilt_rad = kv.num("unstable_soft_tilt_rad", x.unstable_soft_tilt_rad);
  x.unstable_gyro_rad_s = kv.num("unstable_gyro_rad_s", x.unstable_gyro_rad_s);
  x.unstable_tilt_rate_rad_s = kv.num("unstable_tilt_rate_rad_s", x.unstable_tilt_rate_rad_s);
  x.ref_aware_rate = kv.num("ref_aware_rate", x.ref_aware_rate ? 1 : 0) != 0;   // V2.11: ABS_RATE relative to the reference tilt rate
  x.unstable_debounce_samples = (int)kv.num("unstable_debounce_samples", x.unstable_debounce_samples);
  x.ref_aware = kv.num("ref_aware_unstable", x.ref_aware ? 1 : 0) != 0;
  x.unstable_hard_tilt_rad = kv.num("unstable_hard_tilt_rad", x.unstable_hard_tilt_rad);
  x.ref_dev_rad = kv.num("ref_dev_rad", x.ref_dev_rad);
  x.ref_dev_min_tilt_rad = kv.num("ref_dev_min_tilt_rad", x.ref_dev_min_tilt_rad);
  x.ref_dev_growth_rad_s = kv.num("ref_dev_growth_rad_s", x.ref_dev_growth_rad_s);
  x.ref_max_age_s = kv.num("ref_max_age_s", x.ref_max_age_s);
  x.attitude_max_age_s = kv.num("attitude_max_age_s", x.attitude_max_age_s);
  x.l2b_hold_s = kv.num("l2b_hold_s", x.l2b_hold_s);
  x.confirm_timeout_s = kv.num("exit_confirm_timeout_s", x.confirm_timeout_s);
  x.fsm_poll_s = kv.num("exit_fsm_poll_s", x.fsm_poll_s);
  x.dwell_s = kv.num("exit_dwell_s", x.dwell_s);
  x.stable_window_s = kv.num("exit_stable_window_s", x.stable_window_s);
  x.min_stable_polls = (int)kv.num("exit_min_stable_polls", x.min_stable_polls);
  x.mismatch_fail_s = kv.num("exit_mismatch_fail_s", x.mismatch_fail_s);
  x.unconfirmed_hold_s = kv.num("exit_unconfirmed_hold_s", x.unconfirmed_hold_s);
  x.hold_gain_scale = kv.num("exit_hold_gain_scale", x.hold_gain_scale);
  x.exit_owner_timeout_s = kv.num("exit_owner_timeout_s", x.exit_owner_timeout_s);
  static const char* known[] = {"entry_fsm_allowed", "oem_lowcmd_confirmed", "oem_lowcmd_expected_writers", "iface", "run_s", "authority", "ref_mode", "tts", "tts_volume", "max_run_s", "max_authority", "ramp_s", "end_hold_s", "allow_partial_authority",
      "watchdog_s", "max_entry_tilt_rad", "quiescent_dq", "min_state_hz", "state_stale_s", "state_frozen_ticks", "limit_fault_tol_rad", "speed_fault_frac", "unknown_speed_limit",
      "torque_meas_fault_frac", "torque_meas_fault_ticks", "max_tilt_rad", "max_gyro_rad_s", "pos_margin_rad", "target_speed_frac", "torque_cmd_frac", "diverge_rad", "diverge_ticks",
      "loop_overrun_factor", "limit_fault_tol_waist_rad", "noresp_err_rad", "noresp_approach_rad_s", "noresp_cmd_step_rad", "noresp_ref_speed_rad_s", "noresp_ref_err_rad", "noresp_hard_rad", "noresp_track_err_rad", "noresp_track_rms_rad", "ref_aware_rate", "fallen_tilt_rad", "unstable_tilt_rad", "unstable_soft_tilt_rad", "unstable_gyro_rad_s", "unstable_tilt_rate_rad_s", "unstable_debounce_samples", "ref_aware_unstable", "unstable_hard_tilt_rad", "ref_dev_rad", "ref_dev_min_tilt_rad", "ref_dev_growth_rad_s", "ref_max_age_s", "attitude_max_age_s",
      "l2b_hold_s", "exit_confirm_timeout_s", "exit_fsm_poll_s", "exit_dwell_s", "exit_stable_window_s", "exit_min_stable_polls", "exit_mismatch_fail_s", "exit_unconfirmed_hold_s",
      "exit_hold_gain_scale", "exit_owner_timeout_s", "log_preroll_s", "log_post_exit_s", "log_obs", "log_state_stream", "log_mode", "log_trace_hz", "log_fault_pre_s", "log_fault_post_s", "log_min_free_mb", "guard_torque_ff", "lead_in_s", "settle_stable_s", "settle_timeout_s", "announce_wait_s", "announce_max_s", "log_keep_runs", "log_max_mb", "announce_s_per_char", "standby_max", "package_id"};
  for (auto& kvp : kv.m) {
    bool k = false;
    for (const char* n : known) k = k || kvp.first == n;
    if (!k) s.warnings.push_back("unknown config.yaml runtime key '" + kvp.first + "' ignored");
  }
  // range checks (enforced, not advisory)
  auto bad = [&](const std::string& m) { if (s.err.empty()) s.err = m; };
  std::string er;
  if (!validate(s.guard, er)) bad("config.yaml runtime: " + er);
  if (!validate(s.exit, er)) bad("config.yaml runtime: " + er);
  if (!(std::isfinite(s.max_run_s) && s.max_run_s > 0)) bad("config.yaml runtime: max_run_s must be finite and > 0; set it to the longest configured dance window");
  if (!(s.ramp_s >= 0 && s.ramp_s <= 2.0)) bad("config.yaml runtime: ramp_s must be in [0, 2] s");
  if (!(s.end_hold_s >= 0 && s.end_hold_s <= 5.0)) bad("config.yaml runtime: end_hold_s must be in [0, 5] s");
  if (!(s.max_authority > 0 && s.max_authority <= ABS_MAX_AUTHORITY)) bad("config.yaml runtime: max_authority must be in (0, " + std::to_string(ABS_MAX_AUTHORITY) + "]");
  if (!(s.watchdog_s >= 0.05 && s.watchdog_s <= 0.5)) bad("config.yaml runtime: watchdog_s must be in [0.05, 0.5]");
  if (!(s.max_entry_tilt_rad >= 0.1 && s.max_entry_tilt_rad <= 0.8)) bad("config.yaml runtime: max_entry_tilt_rad must be in [0.1, 0.8]");
  if (!(s.quiescent_dq >= 0.1 && s.quiescent_dq <= 2.0)) bad("config.yaml runtime: quiescent_dq must be in [0.1, 2.0]");
  if (!(s.min_state_hz >= 15 && s.min_state_hz <= 500)) bad("config.yaml runtime: min_state_hz must be in [15, 500]");
  if (!(s.lead_in_s >= 0 && s.lead_in_s <= 3)) bad("config.yaml runtime: lead_in_s must be in [0, 3] s");
  if (!(s.settle_stable_s >= 0.3 && s.settle_stable_s <= 10)) bad("config.yaml runtime: settle_stable_s must be in [0.3, 10] s");
  if (!(s.settle_timeout_s >= 3 && s.settle_timeout_s <= 120)) bad("config.yaml runtime: settle_timeout_s must be in [3, 120] s");
  if (!(s.log_preroll_s >= 0 && s.log_preroll_s <= 10)) bad("config.yaml runtime: log_preroll_s must be in [0, 10] s");
  if (!(s.log_post_exit_s >= 0 && s.log_post_exit_s <= 15)) bad("config.yaml runtime: log_post_exit_s must be in [0, 15] s");
  if (!(s.log_min_free_mb >= 0 && s.log_min_free_mb <= 100000)) bad("config.yaml runtime: log_min_free_mb must be in [0, 100000]");
  if (!(s.announce_wait_s >= 0 && s.announce_wait_s <= 5)) bad("config.yaml runtime: announce_wait_s must be in [0, 5] s");
  if (!(s.announce_max_s >= 1 && s.announce_max_s <= 10)) bad("config.yaml runtime: announce_max_s must be in [1, 10] s");
  if (!(s.announce_s_per_char >= 0.1 && s.announce_s_per_char <= 1.0)) bad("config.yaml runtime: announce_s_per_char must be in [0.1, 1.0] s");
  if (!(s.standby_max >= 1 && s.standby_max <= 8)) bad("config.yaml runtime: standby_max must be an integer in [1, 8]");
  if (s.log_mode != "compact" && s.log_mode != "full") bad("config.yaml runtime: log_mode must be compact or full");
  if (!(s.log_trace_hz == 1 || s.log_trace_hz == 2 || s.log_trace_hz == 5 || s.log_trace_hz == 10 || s.log_trace_hz == 25 || s.log_trace_hz == 50)) bad("config.yaml runtime: log_trace_hz must be one of 1, 2, 5, 10, 25, 50");
  if (!(s.log_fault_pre_s >= 0.5 && s.log_fault_pre_s <= 5)) bad("config.yaml runtime: log_fault_pre_s must be in [0.5, 5] s");
  if (!(s.log_fault_post_s >= 0.2 && s.log_fault_post_s <= 3)) bad("config.yaml runtime: log_fault_post_s must be in [0.2, 3] s");
  if (!(s.log_keep_runs >= 1 && s.log_keep_runs <= 10000)) bad("config.yaml runtime: log_keep_runs must be an integer in [1, 10000]");
  if (!(s.log_max_mb >= 100 && s.log_max_mb <= 1000000)) bad("config.yaml runtime: log_max_mb must be in [100, 1000000]");
  return s;
}

bool GuardianAlive::read(const std::string& path, GuardianAlive& g) {
  KV kv;
  for (int i = 0; i < 4; i++) {  // tolerate a concurrent rewrite
    if (kv.load(path) && kv.has("t")) {
      g.t = kv.num("t", 0); g.pid = (int)kv.num("pid", 0); g.user_writers = (int)kv.num("user_writers", 0); g.iface = kv.str("iface", "");
      g.ppid = (int)kv.num("ppid", 0); g.pkg = kv.str("pkg", "");
      g.exit_phase = kv.str("exit_phase", "NONE"); g.exit_owner = kv.str("exit_owner", "none"); g.exit_t = kv.num("exit_t", 0);
      return true;
    }
    sleep_s(0.005);
  }
  return false;
}
void GuardianAlive::write(const std::string& path, const GuardianAlive& g) {
  char b[512];
  snprintf(b, sizeof b, "t %.6f\npid %d\nppid %d\npkg %s\niface %s\nuser_writers %d\nexit_phase %s\nexit_owner %s\nexit_t %.3f\n", g.t, g.pid, g.ppid, g.pkg.empty() ? "-" : g.pkg.c_str(), g.iface.c_str(), g.user_writers, g.exit_phase.c_str(), g.exit_owner.c_str(), g.exit_t);
  write_atomic(path, b);  // atomic: readers never see a half-written file
}

ArtifactHashes hash_artifacts(const Paths& p) {
  ArtifactHashes h;
  std::string x;
  auto hf = [&](const std::string& path) { return sha256_file(path, x) ? x : std::string("MISSING"); };
  char b[4096];
  ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
  h.exe = n > 0 ? hf(std::string(b, (size_t)n)) : "UNKNOWN";
  h.policy = hf(p.dance.onnx); h.params = hf(p.dance.params); h.motion = hf(p.dance.motion); h.config_yaml = hf(p.config_yaml);
  h.policy_ok = h.policy == p.dance.sha_onnx; h.params_ok = h.params == p.dance.sha_params; h.motion_ok = h.motion == p.dance.sha_motion;  // expected values = config.yaml `sha256:` of the dance
  return h;
}
std::string manifest_json(const Paths& p, const ArtifactHashes& h, const std::string& extra) {
  struct utsname u;
  uname(&u);
  char host[128] = {0};
  gethostname(host, sizeof host - 1);
  std::string s = "{" + jstr("schema", PM_LOG_SCHEMA) + "," + jstr("program_version", PM_VERSION) + "," + jstr("package_id", PM_PACKAGE_ID) + "," + jstr("framework_hash", PM_FRAMEWORK_HASH) + "," + jstr("deploy_cfg", PM_DEPLOY_CFG) + "," + jstr("dance", p.dance.name) + "," +
                  jstr("root", p.root) + "," + jstr("host", host) + "," + jstr("machine", u.machine) + "," + jstr("kernel", u.release) + "," + jnum("wall_at_write", wall()) + "," + jnum("mono_at_write", mono()) + "," +
                  "\"sha256\":{" + jstr("executable", h.exe) + "," + jstr("policy_onnx", h.policy) + "," + jstr("policy_params", h.params) + "," + jstr("motion_bin", h.motion) + "," + jstr("config_yaml", h.config_yaml) + "}," +
                  "\"expected\":{" + jstr("policy_onnx", p.dance.sha_onnx) + "," + jstr("policy_params", p.dance.sha_params) + "," + jstr("motion_bin", p.dance.sha_motion) + "}," +
                  jbool("policy_frozen_ok", h.policy_ok) + "," + jbool("params_frozen_ok", h.params_ok) + "," + jbool("motion_frozen_ok", h.motion_ok);
  if (!extra.empty()) s += "," + extra;
  return s + "}";
}

// installation check + the runtime-section range checks (the same checks every runner / guardian applies: a bad value is refused HERE, before anything starts)
static SealReport full_check(const Paths& p, bool include_assets, bool all_dances = true) {
  SealReport r = check_seal(p, include_assets, all_dances);
  if (p.cfg.ok()) { Site s = Site::from_config(p.cfg); if (!s.err.empty()) { r.ok = false; r.problems.push_back(s.err); } }
  return r;
}

bool identity_gate(const Paths& p, const std::string& expect_id, bool include_assets, std::string& why, bool all_dances) {
  SealReport r = full_check(p, include_assets, all_dances);
  if (!expect_id.empty() && expect_id != self_identity().package_id) { r.ok = false; r.problems.push_back("started by a process with identity " + expect_id + " but this process is " + self_identity().package_id + " (the executable or config.yaml changed after the service started: stop and start the service)"); }
  for (auto& w : r.warnings) logf("identity WARNING: %s", w.c_str());
  if (r.ok) return true;
  why = "VERSION MISMATCH: " + r.summary().substr(10) + "  [" + identity_line() + "]";
  return false;
}

int run_version(int argc, char** argv, const Paths&) {
  const Identity& i = self_identity();
  bool json = false;
  for (int k = 0; k < argc; k++) if (!strcmp(argv[k], "--json")) json = true;
  if (json) printf("{%s,%s,%s,%s}\n", jstr("version", i.version).c_str(), jstr("package_id", i.package_id).c_str(), jstr("executable_sha256", i.framework_hash).c_str(), jstr("config", i.deploy_cfg).c_str());
  else printf("%s\n", identity_line().c_str());
  return 0;
}

int run_check(int argc, char** argv, const Paths& p) {
  SealReport r = full_check(p, true);
  printf("%s | %s\n", identity_line().c_str(), r.summary().c_str());
  for (auto& w : r.warnings) printf("WARNING: %s\n", w.c_str());
  if (r.ok) {
    printf("  prepare: %s   (enters dance selection; nothing is loaded or armed)\n", p.cfg.prepare_text.c_str());
    for (auto& d : p.cfg.dances) {
      if (d.enabled) printf("  dance %-16s trigger %-8s window %5.1f s  %s model files OK (assets/manifest.sha256)\n", d.name.c_str(), d.trigger_text.c_str(), d.run_s, d.experimental ? "[EXPERIMENTAL, enabled]" : "");
      else printf("  dance %-16s trigger %-8s window %5.1f s  DISABLED (enabled: false: no trigger, not warmed, not verified)%s\n", d.name.c_str(), d.trigger_text.empty() ? "-" : d.trigger_text.c_str(), d.run_s, d.experimental ? " [EXPERIMENTAL]" : "");
    }
    {  // V2.6.1: dance music / LED strip status (information only: audio problems never fail `check`, never stop a dance)
      printf("  audio: LED strip %s (dancing RGB(%d,%d,%d), idle RGB(%d,%d,%d))\n", p.cfg.audio.light ? "on" : "off", DANCE_RGB[0], DANCE_RGB[1], DANCE_RGB[2], p.cfg.audio.idle_rgb[0], p.cfg.audio.idle_rgb[1], p.cfg.audio.idle_rgb[2]);
      for (auto& d : p.cfg.dances) {
        if (!d.enabled) continue;
        if (!d.audio.music) { printf("    music %-16s off\n", d.name.c_str()); continue; }
        std::vector<uint8_t> v; std::string e;
        const bool ok = load_pcm_file(p.root + "/audio/" + d.audio.pcm, d.audio.volume, v, e);
        if (ok) printf("    music %-16s audio/%s  %.1f s  offset %+.3f s  volume %d%%  OK\n", d.name.c_str(), d.audio.pcm.c_str(), (double)v.size() / PCM_BYTES_PER_S, d.audio.offset_s, d.audio.volume);
        else printf("    music %-16s audio/%s  PROBLEM: %s  (the dance runs without music)\n", d.name.c_str(), d.audio.pcm.c_str(), e.c_str());
      }
    }
    printf("  fixed: START x2 = hand back to WalkRun, L2+B = emergency PASSIVE (not configurable)\n");
  }
  return r.ok ? 0 : 2;
}

// read-only config.yaml queries for the shell scripts (start.sh): the scripts never parse YAML themselves
int run_cfg(int argc, char** argv, const Paths& p) {
  if (!p.cfg.ok()) { fprintf(stderr, "%s\n", p.cfg.err.c_str()); return 2; }
  const std::string what = argc > 0 ? argv[0] : "";
  if (what == "modes") {  // name ref run_s evidence voice description   (run_s: seconds; `dance` = the dance's own window)
    for (auto& m : p.cfg.modes) {
      char rs[32];
      if (m.dance_window) snprintf(rs, sizeof rs, "dance"); else snprintf(rs, sizeof rs, "%g", m.run_s);
      printf("%s %s %s %d %s %s\n", m.name.c_str(), m.check_only ? "check" : m.ref_mode.c_str(), rs, m.validated ? 1 : 0, "-", m.desc.c_str());  // 5th column kept as "-" (V2.5: modes are not spoken; start.sh and the packager rules still read six columns)
    }
    return 0;
  }
  if (what == "dances") { for (auto& d : p.cfg.dances) printf("%s %s %g %d %d\n", d.name.c_str(), d.trigger_text.empty() ? "-" : d.trigger_text.c_str(), d.run_s, d.enabled ? 1 : 0, d.experimental ? 1 : 0); return 0; }
  if (what == "prepare") { printf("%s\n", p.cfg.prepare_text.c_str()); return 0; }
  if (what == "get" && argc > 1) {  // runtime value (first token), "" when unset
    const std::string k = argv[1];
    if (p.cfg.runtime.has(k) && !p.cfg.runtime.m.at(k).empty()) printf("%s\n", p.cfg.runtime.m.at(k)[0].c_str());
    return 0;
  }
  fprintf(stderr, "usage: partymimic cfg modes | dances | get <runtime key>\n");
  return 2;
}

int run_procs(int argc, char** argv, const Paths& p) {
  bool sim = false, clean = false;
  for (int k = 0; k < argc; k++) { if (!strcmp(argv[k], "--sim")) sim = true; else if (!strcmp(argv[k], "--cleanup")) clean = true; }
  std::vector<ProcInfo> v = conflicting_procs(scan_procs(), (int)getpid(), sim, p.logs);
  if (v.empty()) { printf("no other %s partymimic service/runner/guardian process of this user%s\n", sim ? "sim" : "real-target", sim ? " (same logs dir)" : ""); return 0; }
  printf("%zu other partymimic process(es):\n%s", v.size(), procs_text(v).c_str());
  if (!clean) return 3;
  CleanupResult c = cleanup_stale(v, [] { return lock_probe(DEFAULT_LOCK).held; });
  for (auto& a : c.actions) printf("  %s\n", a.c_str());
  if (!c.refused.empty()) printf("REFUSED: %s\n", c.refused.c_str());
  for (auto& r : c.remaining) printf("  STILL RUNNING: %s\n", r.c_str());
  v = conflicting_procs(scan_procs(), (int)getpid(), sim, p.logs);
  printf("%s\n", v.empty() ? "clean: no other framework process remains" : "NOT clean: framework processes remain (see above)");
  return v.empty() ? 0 : 3;
}

void fast_exit(int rc) {
  RunLogger::flush_all(0.5);  // P5.1: queued log records reach the disk even on the fast exit path
  fflush(stdout);
  fflush(stderr);
  _exit(rc);
}

std::string jstr(const std::string& k, const std::string& v) { return "\"" + k + "\":\"" + json_escape(v) + "\""; }
std::string jnum(const std::string& k, double v) { char b[64]; snprintf(b, sizeof b, "%.9g", v); return "\"" + k + "\":" + b; }
std::string jbool(const std::string& k, bool v) { return "\"" + k + "\":" + (v ? "true" : "false"); }
std::string json_find_raw(const std::string& doc, const std::string& key) {
  size_t k = doc.find("\"" + key + "\":");
  if (k == std::string::npos) return "";
  k += key.size() + 3;
  while (k < doc.size() && doc[k] == ' ') k++;
  if (k < doc.size() && doc[k] == '"') {  // P5.2: a string value may contain ',' or '}' (refusal reasons do): end at the closing unescaped quote
    size_t i = k + 1;
    while (i < doc.size() && doc[i] != '"') i += doc[i] == '\\' ? 2 : 1;
    return doc.substr(k, std::min(doc.size(), i + 1) - k);
  }
  size_t e = doc.find_first_of(",}\n", k);
  return doc.substr(k, e == std::string::npos ? std::string::npos : e - k);
}
std::string json_find_string(const std::string& doc, const std::string& key) {
  std::string raw = json_find_raw(doc, key);
  if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') return raw.substr(1, raw.size() - 2);
  return raw;
}

}  // namespace pm

int main(int argc, char** argv) {
  using namespace pm;
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    printf("usage: partymimic service|runner|guardian|release|selfcheck|check|cfg|version|procs|logtool [options]   (normally started by ./start.sh)\n");
    return argc < 2 ? 2 : 0;
  }
  Paths p = Paths::resolve();
  identity_init(p);
  std::string cmd = argv[1];
  int rc;
  if (cmd == "service") rc = run_service(argc - 2, argv + 2, p);
  else if (cmd == "runner") rc = run_runner(argc - 2, argv + 2, p);
  else if (cmd == "guardian") rc = run_guardian(argc - 2, argv + 2, p);
  else if (cmd == "release") rc = run_release(argc - 2, argv + 2, p);
  else if (cmd == "selfcheck") rc = run_selfcheck(argc - 2, argv + 2, p);
  else if (cmd == "logtool") rc = run_logtool(argc - 2, argv + 2, p);
  else if (cmd == "version") rc = run_version(argc - 2, argv + 2, p);
  else if (cmd == "check") rc = run_check(argc - 2, argv + 2, p);
  else if (cmd == "cfg") rc = run_cfg(argc - 2, argv + 2, p);
  else if (cmd == "procs") rc = run_procs(argc - 2, argv + 2, p);
  else { fprintf(stderr, "unknown command %s\n", cmd.c_str()); return 2; }
  fflush(stdout);
  fflush(stderr);
  _exit(rc);  // DDS reader threads can keep the process alive after main() returned
}

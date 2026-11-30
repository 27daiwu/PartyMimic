// Build-time self-check of the DEPLOYED binary + config.yaml on this machine (robot computer or dev PC). It never opens a DDS connection and never touches the robot.
// Deliberately small (V2.3): the fixed framework's logic regression tests live in dev/ (not shipped). What is checked here is what can differ between installations:
//   1 platform        2 installation + config.yaml (sha256 of every dance's model files, one parameter set for the guardian)
//   3 every dance: parameters / motion load, planned timelines of every mode (lead-in + whole clip + hold inside the fail-safe)
//   4 every dance: ONNX loads, finite actions, compute time       5 LowCmd CRC layout vs the OFFICIAL SDK crc32_core
// Exit code 0 = no FAIL (WARN allowed), 1 = at least one FAIL.
#include <onnxruntime_c_api.h>
#include <sys/utsname.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <unitree/idl/hg/LowCmd_.hpp>
#if __has_include(<unitree/dds_wrapper/common/crc.h>)
#include <unitree/dds_wrapper/common/crc.h>
#define PM_HAVE_OFFICIAL_CRC 1
#endif

#include "pm/app.hpp"
#include "pm/identity.hpp"
#include "pm/link.hpp"
#include "pm/policy.hpp"
#include "pm/tts.hpp"
#include "pm/version.hpp"

namespace pm {
namespace {
int g_fail = 0, g_warn = 0;
void rec(const char* name, const char* status, const std::string& detail) {
  printf("[%-4s] %s: %s\n", status, name, detail.c_str());
  if (!strcmp(status, "FAIL")) g_fail++;
  if (!strcmp(status, "WARN")) g_warn++;
  fflush(stdout);
}
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char b[512];
  va_list ap;
  va_start(ap, f);
  vsnprintf(b, sizeof b, f, ap);
  va_end(ap);
  return b;
}
}  // namespace

int run_selfcheck(int argc, char** argv, const Paths& P0) {
  Paths P = P0;
  struct utsname u;
  uname(&u);
  rec("1.platform", "INFO", fmt("%s %s %s, ONNX Runtime %s, root %s, framework %s", u.sysname, u.release, u.machine, OrtGetApiBase()->GetVersionString(), P.root.c_str(), PM_VERSION));

  // ---- 2 installation + config.yaml
  SealReport sr = check_seal(P, true);
  for (auto& w : sr.warnings) rec("2.config", "WARN", w);
  if (!sr.ok) {
    for (auto& pr : sr.problems) rec("2.config", "FAIL", pr);
    printf("\nSELFCHECK FAIL\n");
    return 1;
  }
  Site site = Site::from_config(P.cfg);
  if (!site.err.empty()) { rec("2.config", "FAIL", site.err); printf("\nSELFCHECK FAIL\n"); return 1; }
  for (auto& w : site.warnings) rec("2.config", "WARN", w);
  std::string chords = "go " + P.cfg.go_text + "; ";
  for (auto& d : P.cfg.dances) chords += "load " + d.load_text + " -> " + d.name + "; ";
  rec("2.config", "PASS", fmt("config.yaml valid: %zu dance(s), %zu mode(s); every dance's onnx/params/motion == config.yaml sha256; one robot parameter set; keys: %sSTART x2 / L2+B fixed", P.cfg.dances.size(), P.cfg.modes.size(), chords.c_str()));
  {
    bool ok = true;
    for (auto& m : P.cfg.modes) ok = ok && tts_known(m.voice) && tts_char_count(m.voice) <= 6;
    rec("2.voice", ok ? "PASS" : "FAIL", ok ? "every mode voice phrase is one of the program's fixed phrases (<= 6 characters)" : "a mode voice phrase is not in the fixed phrase list (pm/tts.hpp)");
  }

  // ---- 3 / 4 per dance
  for (auto& d : P.cfg.dances) {
    std::string err;
    if (!P.select_dance(d.name, err)) { rec("3.load", "FAIL", err); continue; }
    Params params;
    Motion motion;
    if (!Params::load(P.dance.params, params, err) || !Motion::load(P.dance.motion, motion, err)) { rec("3.load", "FAIL", d.name + ": " + err); continue; }
    rec("3.assets", "PASS", fmt("%s: 29 joints, %d history steps, %zu future steps, %d motion frames @ %.0f Hz (%.2f s)", d.name.c_str(), params.history, params.future.size(), motion.T, motion.fps, motion.T / (double)motion.fps));
    {  // planned timelines (V1.5.1 rule): lead-in + the WHOLE clip + last-frame hold, never cut by the runner's own fail-safe
      bool ok = true;
      std::string det;
      for (auto& m : P.cfg.modes) {
        if (m.check_only) continue;
        const bool running = m.ref_mode == "running";
        const double run_s = m.dance_window ? d.run_s : (running ? std::min(m.run_s, d.run_s) : m.run_s);
        RunTimeline t = plan_timeline(motion, running, run_s, site.lead_in_s, site.end_hold_s);
        ok = ok && t.margin_s >= 0.5 && t.seg_frames <= t.clip_frames - 1 && t.window_over_tick >= 0 && run_s <= site.max_run_s + 1e-9;
        if (running && m.dance_window) {
          ok = ok && t.covers_whole_dance && t.last_frame_held && run_s * motion.fps >= (motion.T - 1) - 1e-6;
          det += fmt("mode %s: lead-in %.2f s + %.2f s dance, last frame at tick %d, hold %.2f s, fail-safe margin %.2f s; ", m.name.c_str(), t.lead_in_s, t.dance_s, t.window_over_tick, site.end_hold_s, t.margin_s);
        }
      }
      rec("3.timeline", ok ? "PASS" : "FAIL", d.name + ": " + (ok ? det + "every mode window inside the runner fail-safe and <= runtime.max_run_s" : "timeline check failed (window shorter than the dance, fail-safe margin < 0.5 s or run_s > max_run_s): " + det));
    }
    try {
      PolicyStack ps(params, motion, P.dance.onnx, getenv("PM_ORT_THREADS") ? atoi(getenv("PM_ORT_THREADS")) : 2);
      RobotSample s;
      for (int i = 0; i < N; i++) s.q[i] = (float)params.default_pos[i];
      ps.reset(s, false);
      std::vector<double> ms;
      bool finite = true;
      for (int i = 0; i < 80; i++) {
        double t0 = mono();
        PolicyOut o = ps.tick(s);
        ms.push_back(1e3 * (mono() - t0));
        for (int k = 0; k < N; k++) finite = finite && std::isfinite(o.action[k]);
      }
      ms.erase(ms.begin(), ms.begin() + 5);
      std::sort(ms.begin(), ms.end());
      const double p50 = ms[ms.size() / 2], p99 = ms[(size_t)(ms.size() * 0.99)], mx = ms.back();
      rec("4.policy", finite ? "PASS" : "FAIL", fmt("%s: ONNX loads, actions finite", d.name.c_str()));
      rec("4.tick_compute_time", p99 <= 15 ? "PASS" : (p99 <= 30 ? "WARN" : "FAIL"), fmt("%s: p50 %.2f / p99 %.2f / max %.2f ms (PASS p99<=15, WARN<=30; control period 20 ms, watchdog 100 ms)", d.name.c_str(), p50, p99, mx));
    } catch (const std::exception& e) {
      rec("4.policy", "FAIL", d.name + ": " + e.what());
    }
  }

  // ---- 5 CRC
  {
    using unitree_hg::msg::dds_::LowCmd_;
    LowCmd_ m;
    for (int i = 0; i < N; i++) {
      auto& c = m.motor_cmd()[i];
      c.mode() = 1; c.q() = 0.01f * (i + 1); c.dq() = -0.02f * i; c.tau() = 0.5f * (i % 3); c.kp() = 20.f + i; c.kd() = 1.f + 0.1f * i;
    }
    m.mode_machine() = 5;
    uint32_t mine = lowcmd_crc(m);
#ifdef PM_HAVE_OFFICIAL_CRC
    LowCmd_ m2 = m;
    uint32_t off = crc32_core((uint32_t*)&m2, (sizeof(LowCmd_) >> 2) - 1);
    rec("5.lowcmd_crc", (sizeof(LowCmd_) == 1004 && mine == off) ? "PASS" : "FAIL", fmt("sizeof(LowCmd_)=%zu, field-wise CRC 0x%08x %s official crc32_core 0x%08x", sizeof(LowCmd_), mine, mine == off ? "==" : "!=", off));
#else
    rec("5.lowcmd_crc", "WARN", fmt("official crc.h not installed here; field-wise CRC 0x%08x (sizeof(LowCmd_)=%zu)", mine, sizeof(LowCmd_)));
#endif
  }
  printf("\n%s: %d warn, %d fail\n", g_fail ? "SELFCHECK FAIL" : "SELFCHECK PASS", g_warn, g_fail);
  return g_fail ? 1 : 0;
}

}  // namespace pm

// Build-time self-check of the DEPLOYED binary + config.yaml on this machine (robot computer or dev PC). It never opens a DDS connection and never touches the robot.
// Deliberately small (V2.3): the fixed framework's logic regression tests live in dev/ (not shipped). What is checked here is what can differ between installations:
//   1 platform        2 installation + config.yaml (sha256 of every dance's model files, one parameter set for the guardian)
//   3 every dance: parameters / motion load, planned timelines of every mode (lead-in + whole clip + hold inside the fail-safe)
//   4 every dance: ONNX loads, finite actions, compute time       5 LowCmd CRC layout vs the OFFICIAL SDK crc32_core
// Exit code 0 = no FAIL (WARN allowed), 1 = at least one FAIL.
#include <filesystem>
#include <onnxruntime_c_api.h>
#include <sys/utsname.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>
#include <cmath>
#include <cstdio>

#include <unitree/idl/hg/LowCmd_.hpp>
#if __has_include(<unitree/dds_wrapper/common/crc.h>)
#include <unitree/dds_wrapper/common/crc.h>
#define PM_HAVE_OFFICIAL_CRC 1
#endif

#include "pm/audio.hpp"
#include "pm/runlog.hpp"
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
  std::string chords = "prepare " + P.cfg.prepare_text + "; ";
  for (auto& d : P.cfg.dances) chords += "trigger " + (d.enabled ? d.trigger_text : std::string("-")) + " -> " + d.name + (d.enabled ? "" : " (disabled)") + "; ";
  rec("2.config", "PASS", fmt("config.yaml valid: %zu dance(s), %zu mode(s); every dance's onnx/params/motion == assets/manifest.sha256; one robot parameter set; keys: %sSTART x2 / L2+B fixed", P.cfg.dances.size(), P.cfg.modes.size(), chords.c_str()));
  {  // 2.voice: exactly six whitelisted phrases, each short enough to be spoken in time; the Tts queue rules (non-blocking, de-duplication, emergency priority, bounded) are exercised with a fake speaker
    bool ok = tts_phrases().size() == 6;
    for (auto& ph : tts_phrases()) ok = ok && tts_char_count(ph) <= 12;
    rec("2.voice_phrases", ok ? "PASS" : "FAIL", fmt("%zu phrases: 程序启动成功 / 检查中 / 舞蹈准备就绪 / 开始舞蹈，请保持安全距离 / 急停 / 阻尼模式; GO phrase estimated %.1f s at the default %.2f s per character (announce_max_s %.1f s, announce_wait_s %.1f s after it)", tts_phrases().size(),
        tts_char_count(PH_GO) * site.announce_s_per_char + 0.3, site.announce_s_per_char, site.announce_max_s, site.announce_wait_s));
    if (site.announce_max_s < tts_char_count(PH_GO) * site.announce_s_per_char + 0.3 - 1e-9) rec("2.voice_phrases", "WARN", "announce_max_s is shorter than the estimated GO announcement: the take-over would wait only announce_max_s");
  }
  {
    std::atomic<int> spoken{0};
    std::vector<std::string> order;
    std::mutex om;
    Tts t;
    t.start_with([&](const std::string& s) { std::this_thread::sleep_for(std::chrono::milliseconds(150)); std::lock_guard<std::mutex> lk(om); order.push_back(s); spoken++; return 0; });
    double worst = 0;
    auto timed = [&](const std::string& s) { double t0 = mono(); t.say(s); worst = std::max(worst, mono() - t0); };
    timed(PH_STARTED);                     // taken by the worker at once (150 ms RPC in flight)
    sleep_s(0.03);
    timed(PH_CHECKING); timed(PH_READY); timed(PH_GO);   // queue <= 2: CHECKING is pushed out by GO
    const bool bounded = t.queued_now() <= 2;
    timed(PH_START2);                      // emergency: purges the queued normal phrases, goes first
    timed(PH_START2);                      // identical within 3 s: dropped
    t.say("检查失败");                     // not whitelisted: never spoken
    for (int i = 0; i < 100 && spoken.load() < 2; i++) sleep_s(0.05);
    sleep_s(0.5);
    bool ordered = order.size() >= 2 && order[0] == PH_STARTED && order[1] == PH_START2;
    int n_start2 = 0, n_bad = 0;
    for (auto& o : order) { n_start2 += o == PH_START2; n_bad += !tts_known(o); }
    const bool ok = bounded && ordered && n_start2 == 1 && n_bad == 0 && worst < 0.005;
    rec("2.voice_queue", ok ? "PASS" : "FAIL", fmt("worker speaks in its own thread (worst say() call %.0f us while the speaker blocks 150 ms); queue <= 2 %s; emergency first %s (spoken: %zu phrases, 急停 x%d); duplicate dropped; non-whitelisted phrase not spoken %s", worst * 1e6, bounded ? "OK" : "VIOLATED", ordered ? "OK" : "VIOLATED", order.size(), n_start2, n_bad ? "VIOLATED" : "OK"));
    t.stop(1.0);
  }
  {  // 2.audio: config audio blocks + every enabled music file (format / length) + the PCM gain path; information and WARN only: audio never decides whether a dance may run
    for (auto& d : P.cfg.dances) {
      if (!d.enabled || !d.audio.music) continue;
      std::vector<uint8_t> v; std::string e;
      if (load_pcm_file(P.root + "/audio/" + d.audio.pcm, d.audio.volume, v, e)) rec("2.audio", "PASS", fmt("dance %s: audio/%s %.1f s, offset %+.3f s, volume %d%%; dance %.1f s", d.name.c_str(), d.audio.pcm.c_str(), (double)v.size() / PCM_BYTES_PER_S, d.audio.offset_s, d.audio.volume, d.run_s));
      else rec("2.audio", "WARN", fmt("dance %s: music configured but audio/%s unusable (%s): this dance runs WITHOUT music", d.name.c_str(), d.audio.pcm.c_str(), e.c_str()));
      if (d.audio.offset_s < -site.lead_in_s - 1e-9) rec("2.audio", "WARN", fmt("dance %s: offset_s %.3f starts before the take-over (lead_in_s %.2f): the music starts at the take-over instead", d.name.c_str(), d.audio.offset_s, site.lead_in_s));
    }
  }
  {  // 2.async_run_logger: the run log (compact layout + fault snapshot) never blocks the control thread
    namespace fs = std::filesystem;
    const std::string dir = "/tmp/pm_selfcheck_log_" + std::to_string((long)getpid());
    fs::remove_all(dir);
    RunLogger lg;
    LogOptions lo;
    lo.dir = dir; lo.compact = true; lo.obs_bin = false; lo.state_stream = false; lo.install_crash_handlers = false; lo.dev_stall_s = 0.4; lo.tag = "selfcheck";
    for (int i = 0; i < N; i++) lo.joint_names.push_back("j" + std::to_string(i));
    lo.effort_lim.assign(N, 50.0); lo.pos_lo.assign(N, -3.0); lo.pos_hi.assign(N, 3.0);
    bool ok = lg.open(lo);
    double worst_us = 0, t_arm_us = 0;
    uint64_t lost = 0;
    if (ok) {
      std::unique_ptr<TickRec> r(new TickRec());
      for (int k = 0; k < 150; k++) {   // 3 s of 50 Hz ticks, the writer stalls once for 0.4 s after the first one
        r->n = (uint32_t)k; r->t_mono = mono(); r->t_rel = k * 0.02; r->tilt = 0.1f;
        const double a = mono();
        lg.tick(*r);
        worst_us = std::max(worst_us, (mono() - a) * 1e6);
        if (k == 120) { const double b = mono(); r->flags |= TF_FAULT_TICK; lg.tick(*r); lg.fault_arm(mono(), (uint32_t)k, "JOINT_SPEED", "selfcheck", "FAULT"); t_arm_us = (mono() - b) * 1e6; }
        sleep_s(0.004);
      }
      lg.flush(3.0);
      lg.close();
      lost = lg.stats().dropped_ticks;
    }
    const bool snap = fs::exists(dir + "/fault_snapshot.json") && fs::exists(dir + "/trace_compact.csv") && !fs::exists(dir + "/obs.bin") && !fs::exists(dir + "/state_stream.bin");
    rec("2.async_run_logger", (ok && worst_us < 500 && t_arm_us < 1000 && !lost && snap) ? "PASS" : "FAIL",
        fmt("compact logger: worst tick() call %.1f us while the writer stalled 0.4 s; tick + fault_arm %.1f us; dropped ticks %llu; trace_compact.csv + fault_snapshot.json written, no obs.bin / state_stream.bin", worst_us, t_arm_us, (unsigned long long)lost));
    fs::remove_all(dir);
  }

  // ---- 3 / 4 per dance
  for (auto& d : P.cfg.dances) {
    if (!d.enabled) { rec("3.assets", "INFO", d.name + ": disabled (enabled: false): not loaded, not verified"); continue; }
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
        ok = ok && t.arithmetic_ok && t.margin_s >= 0.5 && t.seg_frames <= t.clip_frames - 1 && t.window_over_tick >= 0 && run_s <= site.max_run_s + 1e-9;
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

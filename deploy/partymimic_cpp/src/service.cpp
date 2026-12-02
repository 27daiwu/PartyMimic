#include <cmath>
// Service: ONE process that listens to the remote controller, speaks, and manages the guardian and the runner.
//   F1+F3 (keys.prepare)   : enter dance SELECTION (SELECT_WAIT). Only a light service-side precheck (comm / guardian / lock / e-stop / attitude); nothing is loaded or armed, no timeout.
//   dance trigger chord    : (only in SELECT_WAIT, ONE per selection) load THAT dance + real-time admission (read-only) -> keys released -> announcement -> take-over from the factory WalkRun,
//                            run the dance window, hand back to WalkRun. A trigger in IDLE does nothing (L1+A is also a factory chord). After the run the service is IDLE: the next run needs F1+F3 again.
//   START x2      : at ANY stage: abort. Before ARM: nothing was ever sent. After ARM: the runner's own START handler stops + hands back (WalkRun if the
//                   attitude is normal, PASSIVE if severe/unknown) and the independent guardian is the backup.
// V1.6.1: after EVERY run (clean or not) the service settles back to IDLE by itself and keeps listening; READY has no timeout; no authorisation / acknowledgement exists. The next F1+F3 real-time admission refuses an unsafe state.
// V1.5.1 PRE-WARMED RUNNER: at start-up (and after every finished run) the service starts a runner in STANDBY (model loaded + warm-up + DDS monitors done, no lock / writer / RPC). F1+F3 then only
// writes the trigger file; the runner runs its real-time CHECKING and reports READY at once. If no standby runner is alive (starting up, crashed, disabled) F1+F3 starts a cold runner as before.
// Six short announcements only (G1 audio service, as in wbc_nx/remote_start; pm/tts.hpp): started / checking / READY / go / START x2 / L2+B. Everything else is logged only. THIS PROCESS NEVER WRITES TO THE ROBOT: its DDS link is read-only
// (it only subscribes rt/lowstate and calls the audio service); only the runner and the guardian (separate processes) can publish motion commands.
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "pm/app.hpp"
#include "pm/identity.hpp"
#include "pm/link.hpp"
#include "pm/logtool.hpp"
#include "pm/remote.hpp"
#include "pm/audio.hpp"
#include "pm/tts.hpp"
#include "pm/exit_policy.hpp"
#include "pm/version.hpp"
#include <sys/stat.h>

extern char** environ;

namespace pm {
namespace {

enum class St { IDLE, SELECT_WAIT, LOADING, READY, RUNNING, SETTLE };  // SETTLE: a run ended (normal OR abnormal); waiting for the runner / lock / guardian (+ WalkRun / attitude after a recoverable end) before IDLE. V1.6.1: no HOLD, no ack
const char* st_name(St s) {
  switch (s) { case St::IDLE: return "IDLE"; case St::SELECT_WAIT: return "SELECT_WAIT"; case St::LOADING: return "LOADING"; case St::READY: return "READY"; case St::RUNNING: return "RUNNING"; case St::SETTLE: return "SETTLE"; }
  return "?";
}
std::string rc_text(int rc) {
  switch (rc) {
    case 0: return "clean end"; case 1: return "runner crashed"; case 2: return "refused"; case 3: return "no lowstate";
    case 4: return "ARM failed (control could not be taken cleanly)"; case 5: return "EXIT UNCONFIRMED (robot may still be in user control!)";
    case 6: return "BLOCKED by real-time admission / GO refused"; case 10: return "fault / operator stop, WalkRun recovery confirmed";
    case 11: return "WALKRUN RECOVERY FAILED (rpc ok but fsm not in the WalkRun family / dropped to fsm 1: robot probably down)";
    case 12: return "EMERGENCY PASSIVE (e-stop file / remote L2+B)"; case 13: return "robot down / state untrusted: PASSIVE";
    case 7: return "CANCELLED while waiting to take over (announce_wait): control was never taken, nothing was sent";
  }
  return "exit code " + std::to_string(rc);
}

struct Act { enum K { NOTE, SAY, SPAWN, GO, TERMINATE, ESCALATE, CLEAN } k; std::string s; };
using Acts = std::vector<Act>;

struct MachineCfg { double load_timeout_s = 90, run_max_s = 90, abort_escalate_s = 2.5, settle_stable_s = 1.0, settle_timeout_s = 20.0; };
// what the service observes after a run (all read-only): fed to Machine::tick every loop
struct Settle { bool fsm_ok = false; double stable_s = 0; bool lock_free = false, guardian_ok = false, guardian_done = true; };  // guardian_done: no guardian take-over result is pending (the runner died in control)

// Pure state machine (no I/O): inputs are events, outputs are actions. (Port of fasttrack/supervisor.py Machine.)
class Machine {
 public:
  Machine(MachineCfg c, bool armed) : cfg(c), armed(armed) {}
  MachineCfg cfg;
  bool armed;
  St state = St::IDLE;
  double since = 0, deadline = -1, abort_deadline = -1;
  std::string settle_note, detail, guardian_why;  // guardian_why: set by the service (why the guardian is not alive: exact cause, not a generic text)
  bool user_abort = false, escalated = false, g_warned = false;
  // V1.8: while block_why is set (version mismatch / older build running / stale framework processes) F1+F3 and L1+A are refused (reason in the log, never spoken); a READY runner is cancelled (nothing was sent).
  std::string block_why;
  bool loading_blocked = false;   // the runner of this load reported BLOCKED/REFUSED/REPORTED: a later READY (from anything) is NOT accepted
  bool block_cancelled = false;
  bool exit_recoverable = false;  // set by the service from run_report.json before runner_exit(): WalkRun confirmed, no untrusted/emergency/fallen cause
  std::string settle_why;
  int last_rc = -1;
  void go(St s, double now) { state = s; since = now; }

  bool pre_go = false;             // RUNNING but the keys are not yet released / the announcement has not started: nothing is in control, START x2 simply terminates the prepared runner
  bool guardian_ok_now = true;     // set by the service before runner_status()
  // F1+F3: enter dance selection. `precheck_fail` = "" when the service-side precheck passed (comm fresh, guardian alive, control lock free, no e-stop latch, attitude normal).
  Acts chord_prepare(double now, const std::string& precheck_fail) {
    if (state == St::SETTLE) return {{Act::NOTE, "F1+F3 ignored: the last run just ended, waiting until " + settle_why + " (no ack needed, a few seconds)"}};
    if (state != St::IDLE) return {{Act::NOTE, std::string("F1+F3 ignored in state ") + st_name(state)}};
    if (!block_why.empty()) return {{Act::NOTE, "F1+F3 REFUSED (nothing was loaded, the robot is not touched): " + block_why}};
    if (!precheck_fail.empty()) return {{Act::NOTE, "F1+F3 precheck FAILED (still IDLE, nothing was loaded): " + precheck_fail}};
    user_abort = false; loading_blocked = false; block_cancelled = false;
    go(St::SELECT_WAIT, now);
    deadline = -1;  // no timeout: waits for a dance trigger / START x2 / L2+B
    return {{Act::NOTE, "F1+F3 accepted: precheck passed, waiting for a dance trigger chord (nothing is loaded or armed; no timeout; START x2 / L2+B cancel)"}, {Act::SAY, PH_CHECKING}, {Act::SAY, PH_READY}};
  }
  // a dance's own trigger chord: ONLY in SELECT_WAIT, ONE per selection
  Acts chord_trigger(const std::string& dance, const std::string& chord, double now, bool guardian_ok) {
    if (state != St::SELECT_WAIT) return {{Act::NOTE, "trigger " + chord + " (" + dance + ") ignored in state " + st_name(state) + (state == St::IDLE ? ": press F1+F3 first (a dance never starts without the preparation chord)" : "")}};
    if (!armed) { /* check mode: the runner only runs the read-only admission */ }
    if (!block_why.empty()) { go(St::IDLE, now); return {{Act::NOTE, "trigger " + chord + " REFUSED, back to IDLE (nothing was loaded): " + block_why}}; }
    if (!guardian_ok) { go(St::IDLE, now); return {{Act::NOTE, "trigger " + chord + " REFUSED, back to IDLE: guardian not alive - " + (guardian_why.empty() ? std::string("it is restarted automatically") : guardian_why)}}; }
    user_abort = false; loading_blocked = false; block_cancelled = false;
    go(St::LOADING, now);
    deadline = now + cfg.load_timeout_s;
    return {{Act::NOTE, "trigger " + chord + " accepted: dance " + dance + " - load + real-time admission, then keys released -> announcement -> take-over (no further confirmation)"}, {Act::SPAWN, ""}};
  }
  Acts cancel_select(double now, const char* why) {
    if (state != St::SELECT_WAIT) return {};
    go(St::IDLE, now);
    return {{Act::NOTE, std::string("dance selection cancelled (") + why + "): back to IDLE, nothing was loaded"}};
  }
  Acts start_double(double now) {
    if (state == St::SELECT_WAIT) { go(St::IDLE, now); return {{Act::NOTE, "START x2 in SELECT_WAIT: selection cancelled, back to IDLE (nothing was loaded)"}, {Act::SAY, PH_START2}}; }
    if (state == St::LOADING || state == St::READY) {
      user_abort = true;
      return {{Act::NOTE, "START x2: abort before control was taken"}, {Act::SAY, PH_START2}, {Act::TERMINATE, "START x2"}};
    }
    if (state == St::RUNNING && pre_go) { user_abort = true; pre_go = false; return {{Act::NOTE, "START x2 before the take-over sequence began: the prepared runner is cancelled (nothing was sent)"}, {Act::SAY, PH_START2}, {Act::TERMINATE, "START x2"}}; }
    if (state == St::RUNNING) {
      user_abort = true;
      abort_deadline = now + cfg.abort_escalate_s;
      return {{Act::NOTE, "START x2 during RUN: the runner stops by itself (guardian is the backup); watching for the hand-back"}, {Act::SAY, PH_START2}};
    }
    return {{Act::NOTE, std::string("START x2 in ") + st_name(state) + ": nothing to stop"}};
  }
  Acts runner_status(const std::string& phase, double now, bool ready_ok = true) {
    if (state == St::LOADING && (phase == "REPORTED" || phase == "REFUSED")) loading_blocked = true;  // V1.8: the admission of THIS load ended in a verdict: nothing may turn it into READY any more
    if (state == St::LOADING && phase == "READY" && (loading_blocked || !ready_ok))
      return {{Act::NOTE, loading_blocked ? "READY status IGNORED: this load already ended with a BLOCKED/REFUSED verdict (a status that does not belong to the admission result is never READY)" : "READY status IGNORED: it carries no passed-admission verdict (ready_ok)"}};
    if (state == St::LOADING && phase == "READY") {   // admission of THIS dance passed (ready_ok): the trigger IS the go: no READY hold, no stale READY can survive
      if (!armed) return {{Act::NOTE, "READY (check mode, read-only): model loaded, real-time admission passed; the robot is never taken over in this mode"}};
      if (!block_why.empty()) { user_abort = true; return {{Act::NOTE, "READY but blocked, the prepared runner is cancelled (nothing was sent): " + block_why}, {Act::TERMINATE, "blocked at READY"}}; }
      if (!guardian_ok_now) { user_abort = true; return {{Act::NOTE, "guardian not alive: aborting the prepared runner (nothing was sent)"}, {Act::TERMINATE, "guardian dead at READY"}}; }
      go(St::RUNNING, now);
      deadline = now + cfg.run_max_s;
      abort_deadline = -1;
      return {{Act::NOTE, "READY: model loaded, real-time admission passed -> take-over sequence (keys released -> announcement -> take-over); START x2 / L2+B cancel"}, {Act::GO, ""}};
    }
    return {};
  }
  Acts tick(double now, bool runner_alive, bool guardian_ok, const Settle& sx = Settle(), bool reported = false) {
    Acts a;
    if (state == St::SETTLE) {
      // V1.6.1: EVERY run end (normal or abnormal) returns to IDLE by itself, no ack, no confirmation. After a RECOVERABLE end we also wait for WalkRun + a quiet attitude; after any other end
      // (fall / emergency PASSIVE / robot down / unconfirmed recovery) only the process-level conditions count (runner ended, lock released, guardian ready): the robot may legitimately stay down until
      // someone stands it up, and the NEXT F1+F3 real-time admission (FSM in the WalkRun family, attitude, lock, e-stop file, guardian, ...) decides whether a new run may start.
      std::string miss;
      if (runner_alive) miss += "the runner process ends; ";
      if (exit_recoverable) {
        if (!sx.fsm_ok) miss += "WalkRun (fsm 500/801/802) is confirmed; ";
        if (sx.stable_s < cfg.settle_stable_s) { char b[96]; snprintf(b, sizeof b, "the attitude is quiet for %.1f s (now %.1f s); ", cfg.settle_stable_s, std::max(0.0, sx.stable_s)); miss += b; }
      }
      if (!sx.guardian_done) miss += "the guardian take-over of the dead runner is finished; ";
      if (!sx.lock_free) miss += "the control lock is released; ";
      if (!sx.guardian_ok) miss += "the guardian is ready; ";
      settle_why = miss.empty() ? "ready" : miss;
      if (miss.empty()) {
        go(St::IDLE, now);
        a.push_back({Act::NOTE, exit_recoverable ? "SETTLED: WalkRun confirmed, attitude quiet, lock released, guardian ready -> IDLE (F1+F3 may be pressed again; control is never taken automatically)"
                                                 : "SETTLED (abnormal end: " + detail + "): runner ended, lock released, guardian ready -> IDLE. The next F1+F3 admission checks the robot state (FSM / attitude / e-stop) by itself."});
        a.push_back({Act::CLEAN, ""});
      } else if (runner_alive && now - since > cfg.settle_timeout_s) {  // never IDLE with a live runner: stop it (it only finishes its post-exit recording) and keep waiting
        a.push_back({Act::NOTE, "SETTLE: the runner process is still alive " + std::to_string((int)cfg.settle_timeout_s) + " s after the run ended: SIGTERM (it only finishes its post-exit recording)"});
        a.push_back({Act::TERMINATE, "settle timeout"});
        since = now;
      } else if (now - since > cfg.settle_timeout_s) {
        go(St::IDLE, now);
        a.push_back({Act::NOTE, "SETTLE timeout after " + std::to_string((int)cfg.settle_timeout_s) + " s, still waiting until: " + miss + "(" + detail + ") -> IDLE anyway (no ack needed); the next F1+F3 admission decides whether a new run may start"});
        a.push_back({Act::CLEAN, ""});
      }
      return a;
    }
    if (state == St::SELECT_WAIT && !block_why.empty()) { go(St::IDLE, now); a.push_back({Act::NOTE, "dance selection cancelled (nothing was loaded): " + block_why}); return a; }
    if (state == St::RUNNING && pre_go && !block_why.empty() && runner_alive && !block_cancelled) {
      block_cancelled = true; user_abort = true; pre_go = false;
      a.push_back({Act::NOTE, "take-over cancelled before it began (nothing was sent): " + block_why});
      a.push_back({Act::TERMINATE, "blocked before take-over"});
    }
    if (state == St::READY && !block_why.empty() && runner_alive && !block_cancelled) {  // V1.8: a block appeared while READY (stale process / replaced file): cancel the prepared runner, nothing was sent
      block_cancelled = true; user_abort = true;
      a.push_back({Act::NOTE, "READY cancelled (nothing was sent): " + block_why});
      a.push_back({Act::TERMINATE, "blocked while READY"});
    }
    if ((state == St::LOADING || state == St::READY) && deadline >= 0 && now > deadline && runner_alive) {
      a.push_back({Act::NOTE, std::string(st_name(state)) + " timed out (no runner status within the deadline): the prepared runner is stopped, nothing was sent"});
      a.push_back({Act::TERMINATE, "timeout"});
      deadline = -1; user_abort = true;
    }
    if (state == St::RUNNING && !reported) {  // P5.3: once the runner REPORTED the hand-back it only finishes its post-exit recording: no escalation / run-time limit applies any more
      if (deadline >= 0 && now > deadline && runner_alive) { a.push_back({Act::ESCALATE, "runner exceeded the maximum run time"}); deadline = -1; escalated = true; }
      if (abort_deadline >= 0 && now > abort_deadline && runner_alive) { a.push_back({Act::ESCALATE, "runner did not finish the START x2 hand-back in time"}); abort_deadline = -1; escalated = true; }
      if (!guardian_ok && runner_alive && !g_warned) {
        g_warned = true;
        a.push_back({Act::NOTE, "CRITICAL: guardian died while the runner is in control: stopping the runner"});
        a.push_back({Act::TERMINATE, "guardian dead"});
      }
    }
    return a;
  }
  Acts runner_exit(int rc, double now) {
    last_rc = rc;
    St was = state;
    deadline = abort_deadline = -1;
    g_warned = false;
    std::string txt = rc_text(rc);
    if (was == St::LOADING || was == St::READY) {
      go(St::IDLE, now);
      return {{Act::NOTE, "runner ended before taking control (rc=" + std::to_string(rc) + ": " + txt + "); service back to IDLE"}, {Act::CLEAN, ""}};
    }
    if (was == St::RUNNING) {
      if (rc == 6) { go(St::IDLE, now); return {{Act::NOTE, "GO refused (rc=6: " + txt + "); nothing was sent; back to IDLE"}, {Act::CLEAN, ""}}; }
      if (rc == 7) { go(St::IDLE, now); return {{Act::NOTE, "take-over CANCELLED before control was taken (rc=7: " + txt + "); the robot was never touched; back to IDLE"}, {Act::CLEAN, ""}}; }  // V1.6 announce_wait
      // V1.6.1: normal end, operator stop, fault, fall, emergency PASSIVE, escalation: ALL go SETTLE -> IDLE without any acknowledgement (no HOLD state any more). Nothing is taken over automatically.
      const bool was_escalated = escalated; escalated = false;
      go(St::SETTLE, now);
      settle_why = "runner / lock / guardian are confirmed";
      const bool normal = (rc == 0 || rc == 10) && exit_recoverable && !was_escalated;
      if (normal)
        return {{Act::NOTE, "RUN FINISHED rc=" + std::to_string(rc) + ": " + txt + (rc == 10 ? (user_abort ? " (operator START x2, hand-back confirmed)" : " (recoverable fault, WalkRun recovery confirmed)") : "") +
                                "; settling (no ack needed): waiting for WalkRun / attitude / lock / guardian"}};
      exit_recoverable = false;  // the recoverable-only conditions (WalkRun / attitude) do not apply to an abnormal end
      return {{Act::NOTE, "RUN FINISHED rc=" + std::to_string(rc) + ": " + txt + (was_escalated ? " [escalated: the e-stop latch written by the service is cleared when settled]" : "") + (detail.empty() ? "" : " [" + detail + "]") +
                              " - ABNORMAL end; settling (no ack needed): waiting for runner / lock / guardian, then IDLE"}};
    }
    return {{Act::NOTE, "runner exit rc=" + std::to_string(rc) + " in " + st_name(was)}};
  }
};

// ------------------------------------------------------------------ child processes (posix_spawn, own process group; remote_start style)
struct Child {
  pid_t pid = -1;
  std::string name;
  int rc = 0;
  bool alive() const { return pid > 0; }
};

bool spawn_child(Child& c, const std::vector<std::string>& args, const std::string& log_path, const std::string& cwd) {
  std::vector<char*> argv;
  for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
  argv.push_back(nullptr);
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addopen(&fa, 1, log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);   // V2.6.2: a child's stdout file is overwritten on every spawn (standby.out used to grow with every run)
  posix_spawn_file_actions_adddup2(&fa, 1, 2);
  posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 29)
  if (!cwd.empty()) posix_spawn_file_actions_addchdir_np(&fa, cwd.c_str());
#endif
  posix_spawnattr_t at;
  posix_spawnattr_init(&at);
  posix_spawnattr_setflags(&at, POSIX_SPAWN_SETPGROUP);
  posix_spawnattr_setpgroup(&at, 0);
  pid_t pid = -1;
  int rc = posix_spawn(&pid, args[0].c_str(), &fa, &at, argv.data(), environ);
  posix_spawnattr_destroy(&at);
  posix_spawn_file_actions_destroy(&fa);
  if (rc != 0) { logf("posix_spawn failed for %s: %s", c.name.c_str(), strerror(rc)); return false; }
  c.pid = pid;
  return true;
}
bool reap(Child& c) {
  if (c.pid <= 0) return false;
  int status = 0;
  pid_t r = waitpid(c.pid, &status, WNOHANG);
  if (r == c.pid) {
    c.rc = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    c.pid = -1;
    return true;
  }
  if (r < 0 && errno == ECHILD) { c.rc = 1; c.pid = -1; return true; }
  return false;
}
void term_child(Child& c, const std::string& why) {
  if (c.pid > 0) { killpg(c.pid, SIGTERM); logf("SIGTERM -> pid %d (%s)", (int)c.pid, why.c_str()); }
}

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

struct Ev { enum K { KEYS, PREPARE, TRIGGER, START2, DAMP, KT } k; double t; uint16_t keys; uint8_t b2, b3; int dance = -1; };  // dance: index into config.yaml dances (TRIGGER); KT = a --keytest chord (dance = slot index)

class Service {
 public:
  Service(const Args& a, const Paths& P, const Site& site) : a_(a), P_(P), site_(site) {
    sim_ = a.has("--sim");
    iface_ = sim_ ? "lo" : a.get("--iface", site.iface);
    domain_ = sim_ ? SIM_DOMAIN : (int)a.num("--domain", 0);
    armed_ = !(sim_ && a.has("--not-armed"));  // V1.6.1: always armed (the only unarmed case is the read-only check mode / the dev flag --not-armed under --sim)
    run_s_ = a.num("--run-s", site.run_s);
    authority_ = a.num("--authority-max", site.authority);
    ref_mode_ = a.get("--ref-mode", site.ref_mode);
    ramp_s_ = a.num("--ramp-s", site.ramp_s);
    end_hold_s_ = a.num("--end-hold-s", site.end_hold_s);
    allow_partial_ = a.has("--allow-partial-authority") || site.allow_partial_authority;
    torque_ff_ = a.has("--torque-ff"); no_torque_ff_ = a.has("--no-torque-ff");
    standby_disabled_ = a.has("--no-standby");  // V1.5.1: no pre-warmed runner (F1+F3 then loads model + DDS itself)
    default_dance_ = P.cfg.first_enabled()->name; cur_dance_ = default_dance_; keytest_ = a.has("--keytest");
    explicit_run_s_ = a.kv.count("--run-s") != 0;
    if (a.kv.count("--mode")) {  // a named test mode (config.yaml modes) sets the window and the reference mode; explicit options override it (and then it is NOT the validated envelope)
      const std::string want = a.get("--mode");
      const ModeSpec* m = P.cfg.mode(want);
      if (!m) { mode_err_ = "unknown mode '" + want + "' (see config.yaml modes)"; }
      else {
        mode_ = *m; have_mode_ = true;
        mode_overrides_ = a.kv.count("--run-s") || a.kv.count("--ref-mode") || a.kv.count("--authority-max");
        if (!a.kv.count("--ref-mode")) ref_mode_ = mode_.ref_mode;
        if (mode_.check_only) armed_ = false;
      }
    }
    run_s_ = window_for(*P.cfg.first_enabled());
    run_s_max_ = 0;
    for (auto& d : P.cfg.dances) if (d.enabled) run_s_max_ = std::max(run_s_max_, window_for(d));
    m_ = std::unique_ptr<Machine>(new Machine(MachineCfg{90, run_s_max_ + 60.0, 2.5, site.settle_stable_s, site.settle_timeout_s}, armed_));
    self_ = P.root + "/build/partymimic";
    char b[4096];
    ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
    if (n > 0) self_ = std::string(b, (size_t)n);
  }

  int run();

 private:
  void log_state(const std::string& msg) { logf("[%s] %s", st_name(m_->state), msg.c_str()); svc_event("state_note", jstr("state", st_name(m_->state)) + "," + jstr("msg", msg)); }
  // P5.1: structured service timeline (logs/service_events.jsonl + the current run dir): chords, state changes, voice, child processes
  void svc_event(const std::string& kind, const std::string& fields = "") {
    std::lock_guard<std::mutex> lk(sev_m_);
    char b[160];
    snprintf(b, sizeof b, "{\"t_mono\":%.6f,\"wall\":%.4f,\"kind\":\"%s\"", mono(), wall(), kind.c_str());
    std::string line = b + std::string(",\"src\":\"service\"") + (fields.empty() ? std::string() : "," + fields) + "}\n";
    // V2.6: ONE event stream per run - the service's events of a run go into that run's events.jsonl (next to the runner's); everything is also kept in logs/service_events.jsonl (service timeline)
    // V2.6.2: written ONCE: into the active run's events.jsonl, or into logs/service_events.jsonl when no run is active (no duplicate copy of every event)
    for (const std::string& f : {run_dir_.empty() || !run_active_ ? P_.logs + "/service_events.jsonl" : run_dir_ + "/events.jsonl"}) {
      FILE* fp = fopen(f.c_str(), "a");
      if (fp) { fputs(line.c_str(), fp); fclose(fp); }
    }
  }
  uint64_t say_(const std::string& text, const char* why = "", bool force = false) {  // ONLY the six whitelisted phrases (pm/tts.hpp) are ever spoken; everything else is logged by its own log line
    svc_event("voice", jstr("text", text) + "," + jstr("why", why) + "," + jstr("state", st_name(m_->state)));
    if (tts_emergency(text)) av_.end_run(std::string("emergency announcement: ") + text);   // V2.6.1: START x2 / L2+B end the dance: music stops + idle colour at once (non-blocking; the voice worker waits for the stop before it speaks)
    return tts_.say(text, force);
  }
  void write_state();
  std::string precheck();           // F1+F3: light service-side precheck ("" = passed); the dance's full real-time admission runs in the runner at the trigger
  void log_chord_table();
  void write_start(const char* result, const std::string& reason);   // logs/start_<pid>.json: ONE result per service start (listening | monitor_only | failed) read by start.sh
  bool start_reported_ = false;
  void on_lowstate(const LinkState& st);
  bool guardian_ok();
  bool guardian_ok_running();
  void ensure_guardian();
  void on_guardian_ended();
  void spawn_runner();
  void spawn_standby();
  void spawn_spare();               // V2.5: one more pre-warmed standby (another dance), sequentially, only while IDLE
  void poll_spares(double now);
  void stop_pool(const char* why);
  bool adopt_spare(const std::string& dance);
  RunnerCmd runner_cmd(const std::string& dance) const;
  void do_acts(const Acts& acts);
  void report_summary(int rc, bool user_abort, St was);
  void record_mode_pass();
  void reset_run_state();      // P5.3: clear everything a finished run leaves behind (go / status files, phase, abort + escalation flags, pending announcements)
  Settle settle_status();
  static bool fault_recoverable(const std::string& fault) {  // the exit cause leaves the robot standing under WalkRun and the state trustworthy
    static const char* bad[] = {"COMM_TIMEOUT", "STATE_FROZEN", "STATE_INVALID", "FSM_CHANGED", "LOCK_LOST", "SWITCH_FAILED", "ESTOP", "REMOTE_DAMP", "TILT"};
    for (const char* b : bad) if (fault == b) return false;
    return true;
  }
  void tick_children();
  void handle_event(const Ev& ev);

  Args a_;
  Paths P_;
  Site site_;
  bool sim_ = false, armed_ = false;
  std::string iface_, ref_mode_, self_;
  double ramp_s_ = 0.3, end_hold_s_ = 0.5;
  bool allow_partial_ = false, torque_ff_ = false, no_torque_ff_ = false;
  int domain_ = 0;
  double run_s_ = 0, run_s_max_ = 0, authority_;
  bool explicit_run_s_ = false;
  std::string default_dance_, cur_dance_, standby_dance_;   // cur_dance_ = the dance of the last load chord; standby_dance_ = the dance the pre-warmed runner holds
  // window (seconds of dance) of a dance: explicit --run-s > mode (`dance` = the dance's own window; running clips never longer than the dance) > config.yaml runtime run_s
  double window_for(const DanceCfg& d) const {
    if (explicit_run_s_) return a_.num("--run-s", site_.run_s);
    if (have_mode_) return mode_.dance_window ? d.run_s : (mode_.ref_mode == "running" ? std::min(mode_.run_s, d.run_s) : mode_.run_s);
    return site_.run_s;
  }
  std::unique_ptr<Machine> m_;
  std::mutex sev_m_;
  bool run_active_ = false, reported_voiced_ = false;
  ModeSpec mode_;
  bool have_mode_ = false, mode_overrides_ = false;
  std::string mode_err_;
  Tts tts_;
  std::mutex qm_;
  std::deque<Ev> q_;
  std::condition_variable qcv_;
  Child runner_, guardian_;
  std::string run_dir_, runner_phase_, guardian_report_, last_result_ = "NONE", last_final_mode_ = "NONE";
  int last_final_fsm_ = -1;
  bool last_recovery_ok_ = false, pending_guardian_report_ = false;
  double pending_guardian_t_ = 0;
  double guardian_last_restart_ = 0, guardian_started_t_ = 0, guardian_backoff_s_ = 1.0;
  int guardian_quick_fails_ = 0;
  bool guardian_fatal_ = false, guardian_fatal_said_ = false;
  std::string guardian_why_, guardian_log_;
  std::atomic<double> last_lowstate_{0}, quiet_since_{0};  // quiet_since_: mono() since when tilt < 0.15 rad and |gyro_xy| < 1.5 rad/s (0 = not quiet)
  std::atomic<double> last_tilt_{0}, last_gyro_{0};
  std::atomic<uint16_t> last_keys_{0};
  uint16_t prev_keys_ = 0;
  std::vector<std::pair<int, std::unique_ptr<ChordDetector>>> chords_trig_;   // one per ENABLED dance (config.yaml dances[].trigger): (dance index, detector)
  std::unique_ptr<ChordDetector> chord_prep_;                                  // keys.prepare
  std::vector<std::pair<std::string, std::unique_ptr<ChordDetector>>> chords_kt_;   // --keytest: prepare + the 8 trigger slots
  bool keytest_ = false;
  std::atomic<double> free_since_{0}, last_full_release_{0}, select_entered_{0};  // key release tracking (DDS thread): since when no key is down / last time all keys had been up for >= 0.2 s / when SELECT_WAIT was entered
  std::atomic<bool> select_wait_{false};
  StartDoubleClick dbl_;
  DampCombo damp_;                          // L2+B: the same debounced rule as the control session (only while control is taken); the service only SPEAKS it, the runner does the PASSIVE exit
  std::atomic<bool> in_control_{false};     // runner phase GO_WAIT / ARM / RUN (set by the main loop)
  FILE* keysf_ = nullptr;
  std::string state_file_, status_file_, go_file_, trigger_file_;
  bool escalation_latched_ = false;  // the e-stop latch file was written by THIS service (escalation): it is removed again when the service has settled (V1.6.1)
  bool standby_proc_ = false, standby_disabled_ = false;  // standby_proc_: the live runner process is a pre-warmed one that has not been triggered yet
  double next_standby_t_ = 0, standby_spawn_t_ = 0;
  struct Spare { Child c; std::string dance, status_file, trigger_file; double t_spawn = 0; std::string phase; bool dying = false; };
  std::map<std::string, Spare> pool_;           // pre-warmed standbys of the NON-default dances (the default dance's standby is runner_ while idle)
  std::map<std::string, int> spare_fails_;
  std::set<std::string> spare_disabled_;
  double next_spare_t_ = 0;
  int standby_quick_fails_ = 0;
  bool pending_go_ = false;
  double pending_go_t0_ = 0;
  // ---- V2.6.1 dance music + LED strip (pm/audio.hpp). The runner publishes <run>/dance_t0.json right after the take-over; everything audio runs in the Audio worker threads of THIS process.
  Audio av_;
  bool av_on_ = false;
  struct AvRun { bool armed = false, t0_seen = false; std::string run_dir, dance; double t_arm = 0; } avr_;
  void av_start();
  void av_arm();
  void av_poll(double now);
  void release_gate();
  void announce_gate();   // V1.6: "开始执行" finished? -> ANNOUNCED file (the runner then waits announce_wait_s and takes over)
  // V1.6 announce_wait: GO file written -> runner in phase GO_WAIT (monitoring, NOT in control) -> announcement -> ANNOUNCED file -> runner waits announce_wait_s -> re-verification -> take-over
  struct GoPhase { bool on = false; uint64_t ticket = 0; double t0 = 0; } go_ph_;
  std::string announced_file_;
  // ---- V1.8 identity / residue guards
  std::string guardian_last_ts_;
  std::string identity_fatal_;            // latched: version / artifact mismatch (restart needed after the files are fixed)
  bool binary_replaced_ = false;
  std::string conflict_why_, exe_sig0_, pkgfile0_;
  double next_scan_t_ = 0;
  int cur_runner_pid_ = 0;
  bool summary_logged_ = false;
  std::set<int> foreign_status_pids_;
  std::string exe_sig() const;
  void scan_environment(double now);
  void refresh_block();
  void latch_identity(const std::string& why, bool say_it);
};

std::string Service::exe_sig() const {
  struct stat sb;
  char b[96];
  if (::stat(self_.c_str(), &sb) != 0) return "missing";
  snprintf(b, sizeof b, "%llu:%lld:%lld", (unsigned long long)sb.st_ino, (long long)sb.st_size, (long long)sb.st_mtime);
  return b;
}
void Service::latch_identity(const std::string& why, bool say_it) {
  if (identity_fatal_.empty()) {
    identity_fatal_ = why;
    logf("CRITICAL: %s", why.c_str());
    logf("The service refuses F1+F3 / L1+A from now on (nothing is taken over). Fix the installation (one package only), then ./start.sh --restart.");
    svc_event("identity_mismatch", jstr("why", why));
    (void)say_it;  // logged only (CRITICAL line above + service_events.jsonl identity_mismatch): version / identity problems are never spoken
  }
  refresh_block();
}
void Service::refresh_block() {
  std::string why;
  if (!identity_fatal_.empty()) why = identity_fatal_;
  else if (binary_replaced_) { why = "VERSION MISMATCH: the executable / config.yaml on disk changed after this service started (an OLDER service over newer files, or config.yaml was edited): the identity differs from this service. Stop it (./start.sh --stop) and start the installed one"; }
  else if (!conflict_why_.empty()) why = conflict_why_;
  m_->block_why = why;
}
// every 3 s (not while a run is in control): is another framework process around (an older service / guardian / runner), did our own files change under us?
void Service::scan_environment(double now) {
  if (now < next_scan_t_) return;
  next_scan_t_ = now + 3.0;
  if (m_->state == St::RUNNING) return;
  std::string cw;
  std::vector<ProcInfo> v = conflicting_procs(scan_procs(), (int)getpid(), sim_, P_.logs);
  if (!v.empty()) cw = "STALE / FOREIGN framework process(es) are running next to this service (two frameworks share the remote controller, the control lock and the guardian heartbeat):\n" + procs_text(v) + "  -> ./start.sh --restart (cautious clean-up), or stop them by hand";
  if (cw != conflict_why_) {
    const bool appeared = conflict_why_.empty() && !cw.empty();
    conflict_why_ = cw;
    if (!cw.empty()) { logf("CRITICAL: %s", cw.c_str()); svc_event("foreign_processes", jstr("detail", cw)); (void)appeared; }
    else logf("the foreign / stale framework processes are gone: F1+F3 allowed again");
  }
  const bool rep = exe_sig() != exe_sig0_ || [&] { std::string h; return sha256_file(P_.config_yaml, h) ? h != pkgfile0_ : true; }();  // pkgfile0_ = sha256 of config.yaml at service start
  if (rep && !binary_replaced_) {
    binary_replaced_ = true;
    logf("CRITICAL: the executable (%s) or config.yaml changed on disk after this service started (restart the service to apply a new config.yaml)", self_.c_str());
    svc_event("binary_replaced", jstr("exe", self_));
  }
  refresh_block();
}

// F1+F3 precheck (service side, read-only, instant): lowstate fresh, my guardian alive, control lock free, no e-stop latch, attitude normal. The runner repeats and extends all checks at the trigger.
std::string Service::precheck() {
  if (!armed_) return "";
  const double age = last_lowstate_.load() > 0 ? mono() - last_lowstate_.load() : -1;
  if (age < 0 || age > 0.5) return "no fresh rt/lowstate (age " + (age < 0 ? std::string("none") : std::to_string(age) + " s") + "): check the robot network / interface";
  if (guardian_fatal_) return "guardian cannot start: " + guardian_why_;
  if (!guardian_ok()) return "guardian not alive: " + (guardian_why_.empty() ? std::string("it is restarted automatically; try again in a few seconds") : guardian_why_);
  if (lock_probe(DEFAULT_LOCK).held) return "the control lock is held by another process (another controller / an unfinished run)";
  if (file_exists(DEFAULT_ESTOP)) return "the e-stop latch /tmp/partymimic_cpp_ESTOP exists (./start.sh --clear-estop removes it)";
  const double tilt = last_tilt_.load();
  if (!(tilt < site_.max_entry_tilt_rad)) return "attitude not normal: tilt " + std::to_string(tilt) + " rad >= " + std::to_string(site_.max_entry_tilt_rad) + " rad";
  return "";
}

void Service::write_start(const char* result, const std::string& reason) {
  if (start_reported_) return;
  start_reported_ = true;
  ::mkdir(P_.logs.c_str(), 0775);
  write_atomic(P_.logs + "/start_" + std::to_string((int)getpid()) + ".json", "{" + jnum("pid", getpid()) + "," + jstr("result", result) + "," + jstr("reason", reason) + "," + jnum("wall", wall()) + "}\n");
}

void Service::log_chord_table() {
  logf("keys: prepare %s -> dance selection (nothing armed); START x2 = hand back to WalkRun; L2+B = emergency PASSIVE (fixed)", P_.cfg.prepare_text.c_str());
  for (auto& d : P_.cfg.dances) {
    if (d.enabled) logf("dance %s%s%s: trigger %s (after %s)  window %.1f s  (%s)", d.name.c_str(), d.name == default_dance_ ? " [default, pre-warmed first]" : "", d.experimental ? " [EXPERIMENTAL]" : "", d.trigger_text.c_str(), P_.cfg.prepare_text.c_str(), window_for(d), d.onnx.c_str());
    else logf("dance %s: DISABLED (enabled: false): no trigger %s, not warmed, files not verified%s", d.name.c_str(), d.trigger_text.empty() ? "-" : d.trigger_text.c_str(), d.experimental ? " [EXPERIMENTAL]" : "");
  }
}

void Service::write_state() {
  char b[2600];
  double age = last_lowstate_.load() > 0 ? mono() - last_lowstate_.load() : -1;
  snprintf(b, sizeof b,
           "{\"state\":\"%s\",\"since\":%.3f,\"time\":%.3f,\"settle_why\":\"%s\",\"armed\":%s,\"target\":\"%s\",\"interface\":\"%s\",\"guardian_alive\":%s,\"lowstate_age_s\":%.3f,\"last_rc\":%d,\"pressed\":\"%s\",\"pid\":%d,"
           "\"last_result\":\"%s\",\"last_final_mode\":\"%s\",\"last_final_fsm\":%d,\"last_recovery_ok\":%s,\"guardian_fatal\":%s,\"guardian_why\":\"%s\",\"mode\":\"%s\",\"run_s\":%.2f,\"ref_mode\":\"%s\",\"standby\":\"%s\",\"version\":\"%s\",\"package_id\":\"%s\",\"blocked\":\"%s\"}",
           st_name(m_->state), m_->since, wall(), json_escape(m_->state == St::SETTLE ? m_->settle_why : std::string()).c_str(), armed_ ? "true" : "false", sim_ ? "sim" : "real", iface_.c_str(), guardian_ok() ? "true" : "false", age, m_->last_rc,
           keys_text(last_keys_.load()).c_str(), (int)getpid(), json_escape(last_result_).c_str(), json_escape(last_final_mode_).c_str(), last_final_fsm_, last_recovery_ok_ ? "true" : "false", guardian_fatal_ ? "true" : "false", json_escape(guardian_why_).c_str(),
           have_mode_ ? mode_.name.c_str() : "custom", run_s_, ref_mode_.c_str(),
           !runner_.alive() || !standby_proc_ ? (standby_disabled_ ? "disabled" : "none") : (runner_phase_ == "STANDBY" ? "ready" : "loading"), PM_VERSION, PM_PACKAGE_ID, json_escape(m_->block_why.substr(0, 160)).c_str());
  write_atomic(state_file_, b);
}

void Service::on_lowstate(const LinkState& st) {  // DDS reader thread: cheap, no I/O
  last_lowstate_ = mono();
  {  // attitude quietness for the post-run settle (read-only)
    double tilt = tilt_of_quat(st.quat), gxy = std::hypot(st.gyro[0], st.gyro[1]);
    last_tilt_ = std::isfinite(tilt) ? tilt : 9.9; last_gyro_ = gxy;
    const bool quiet = std::isfinite(tilt) && tilt < 0.15 && gxy < 1.5;
    if (quiet) { if (quiet_since_.load() == 0) quiet_since_ = st.arrival; } else quiet_since_ = 0;
  }
  uint16_t k = keys_from_wireless(st.wireless);
  double t = st.arrival;
  std::vector<Ev> evs;
  if (k != prev_keys_) { evs.push_back({Ev::KEYS, t, k, st.wireless[2], st.wireless[3]}); prev_keys_ = k; last_keys_ = k; }
  if (k == 0) { if (free_since_.load() == 0) free_since_ = t; if (t - free_since_.load() >= 0.2) last_full_release_ = t; } else free_since_ = 0;
  if (keytest_) { for (size_t i = 0; i < chords_kt_.size(); i++) if (chords_kt_[i].second->feed(t, k)) evs.push_back({Ev::KT, t, k, 0, 0, (int)i}); }
  else {
    if (chord_prep_->feed(t, k)) evs.push_back({Ev::PREPARE, t, k, 0, 0});
    for (auto& ct : chords_trig_) if (ct.second->feed(t, k)) evs.push_back({Ev::TRIGGER, t, k, 0, 0, ct.first});
  }
  if (dbl_.feed(t, start_pressed(k))) evs.push_back({Ev::START2, t, k, 0, 0});
  if (!keytest_ && damp_.feed(t, k, in_control_.load() || select_wait_.load())) evs.push_back({Ev::DAMP, t, k, 0, 0});
  if (evs.empty()) return;
  std::lock_guard<std::mutex> lk(qm_);
  for (auto& e : evs) q_.push_back(e);
  qcv_.notify_one();
}

bool Service::guardian_ok() {
  GuardianAlive g;
  if (!GuardianAlive::read(GUARDIAN_ALIVE, g)) return false;
  return wall() - g.t < GUARDIAN_MAX_AGE_S && guardian_.alive() && g.iface == iface_ && g.pid == (int)guardian_.pid && (g.pkg.empty() || g.pkg == "-" || g.pkg == PM_PACKAGE_ID);  // V1.8: only MY guardian counts
}
bool Service::guardian_ok_running() {  // tolerant liveness for the in-control phase: process alive and heartbeat < 3 s old
  GuardianAlive g;
  if (!GuardianAlive::read(GUARDIAN_ALIVE, g)) return false;
  return guardian_.alive() && wall() - g.t < 3.0 && g.pid == (int)guardian_.pid;
}

// P4.1: the guardian is restarted with a BACKOFF and never in an endless 1 Hz loop. A guardian that exits with rc 2 (bad arguments / configuration: deterministic, a restart
// can never help) latches guardian_fatal_ at once; any other very short life (<5 s) is retried with 1,2,4,8,16 s backoff and latches after 5 quick failures. The reason
// (last line of the guardian log) is logged, stored in state.json ("guardian_fatal") and quoted in the F1+F3 refusal instead of a generic "guardian not alive".
void Service::ensure_guardian() {
  if (guardian_.alive() || guardian_fatal_) return;
  double now = mono();
  if (now - guardian_last_restart_ < std::max(1.0, guardian_backoff_s_)) return;
  guardian_last_restart_ = now;
  guardian_.name = "guardian";
  std::string ts = timestamp_compact();
  if (ts == guardian_last_ts_) ts += "_b";  // V1.8: two guardians started within one second must never share a log file
  guardian_last_ts_ = ts;
  guardian_report_ = P_.logs + "/guardian/guardian_" + ts + ".json";
  guardian_log_ = P_.logs + "/guardian/guardian_" + ts + ".log";
  GuardianCmd gc;
  gc.self = self_; gc.iface = iface_; gc.domain = domain_; gc.report = guardian_report_; gc.sim = sim_; gc.expect_id = PM_PACKAGE_ID; gc.dance = default_dance_;
  if (a_.kv.count("--entry-fsm")) gc.entry_fsm = a_.get("--entry-fsm");
  std::vector<std::string> args = guardian_cmdline(gc);
  if (sim_ && getenv("PM_TEST_GUARDIAN_ARGS")) {  // DEV ONLY (--sim): extra raw guardian arguments, to test the failure path of the start-up
    std::string x = getenv("PM_TEST_GUARDIAN_ARGS"); size_t p = 0;
    while (p < x.size()) { size_t q = x.find(' ', p); if (q == std::string::npos) q = x.size(); if (q > p) args.push_back(x.substr(p, q - p)); p = q + 1; }
  }
  if (spawn_child(guardian_, args, guardian_log_, P_.root)) {
    guardian_started_t_ = mono();
    logf("guardian started pid %d -> logs/guardian/guardian_%s.log", (int)guardian_.pid, ts.c_str());
  } else {
    guardian_why_ = "posix_spawn failed for the guardian";
    if (++guardian_quick_fails_ >= 5) { guardian_fatal_ = true; guardian_why_ += " (5 attempts)"; }
    guardian_backoff_s_ = std::min(30.0, std::pow(2.0, guardian_quick_fails_));
  }
}

void Service::on_guardian_ended() {
  double life = mono() - guardian_started_t_;
  std::string last;  // last non-empty line of the guardian's own log (its stderr is redirected there)
  { std::string doc; if (read_file(guardian_log_, doc)) { size_t e = doc.find_last_not_of(" \r\n"); if (e != std::string::npos) { size_t b = doc.find_last_of('\n', e); last = doc.substr(b == std::string::npos ? 0 : b + 1, e - (b == std::string::npos ? 0 : b + 1) + 1); } } }
  if (last.size() > 220) last = last.substr(0, 220);
  if (life >= 5.0) { guardian_quick_fails_ = 0; guardian_backoff_s_ = 1.0; guardian_why_ = "guardian ended after " + std::to_string((int)life) + " s (rc=" + std::to_string(guardian_.rc) + "); restarting"; return; }
  ++guardian_quick_fails_;
  guardian_why_ = "guardian exited after " + std::to_string((int)(life * 1000)) + " ms with rc=" + std::to_string(guardian_.rc) + (last.empty() ? "" : ": " + last);
  if (guardian_.rc == 2 || guardian_quick_fails_ >= 5) {
    guardian_fatal_ = true;
    logf("ERROR: guardian cannot start (%s). The restart loop is STOPPED (%s). Fix the cause and restart the service; F1+F3 stays refused until then.", guardian_why_.c_str(), guardian_.rc == 2 ? "rc 2 = bad arguments/configuration, a restart cannot help" : "5 consecutive quick failures");
    guardian_fatal_said_ = true;  // (was a voice phrase; now the ERROR line above is the record)
  } else {
    guardian_backoff_s_ = std::min(30.0, std::pow(2.0, guardian_quick_fails_));
    logf("WARNING: %s; retry %d/5 in %.0f s", guardian_why_.c_str(), guardian_quick_fails_, guardian_backoff_s_);
  }
}

RunnerCmd Service::runner_cmd(const std::string& dance) const {
  RunnerCmd rc;
  rc.dance = dance;
  rc.expect_id = PM_PACKAGE_ID; rc.self = self_; rc.iface = iface_; rc.domain = domain_; rc.run_s = window_for(*P_.cfg.find(dance)); rc.ref_mode = ref_mode_; rc.authority = authority_; rc.ramp_s = ramp_s_; rc.end_hold_s = end_hold_s_;
  rc.go_file = go_file_; rc.status_file = status_file_; rc.sim = sim_; rc.allow_partial = allow_partial_;
  if (have_mode_) rc.mode_name = mode_.name;
  rc.announced_file = announced_file_;
  if (a_.kv.count("--announce-wait-s")) rc.announce_wait_s = a_.get("--announce-wait-s");  // DEV/test override of site.conf announce_wait_s (the runner range-checks it)
  rc.check_only = !armed_; rc.torque_ff = torque_ff_; rc.no_torque_ff = no_torque_ff_;  // an unarmed service (check mode) only ever runs the read-only check
  if (a_.kv.count("--entry-fsm")) rc.entry_fsm = a_.get("--entry-fsm");
  if (a_.kv.count("--unconfirmed-hold-s")) rc.unconfirmed_hold_s = a_.get("--unconfirmed-hold-s");
  return rc;
}

// V1.5.1: a pre-warmed runner (see the top of this file and runner.cpp). It never takes control by itself: it idles until the trigger file exists.
void Service::spawn_standby() {
  if (standby_disabled_ || runner_.alive() || guardian_fatal_ || !identity_fatal_.empty()) return;
  const double now = mono();
  if (now < next_standby_t_) return;
  status_file_ = P_.logs + "/runner_status.json"; trigger_file_ = P_.logs + "/TRIGGER";   // (an adopted spare of another dance used its own pair of files)
  ::unlink(go_file_.c_str());
  ::unlink(announced_file_.c_str());
  ::unlink(trigger_file_.c_str());
  ::unlink(status_file_.c_str());
  runner_phase_.clear();
  runner_.name = "runner";
  standby_dance_ = default_dance_;
  RunnerCmd rc = runner_cmd(standby_dance_);
  rc.standby = true; rc.trigger_file = trigger_file_;
  std::string out = P_.logs + "/standby.out";
  struct stat sb;
  if (::stat(out.c_str(), &sb) == 0 && sb.st_size > (4 << 20)) ::unlink(out.c_str());  // bounded
  if (!spawn_child(runner_, runner_cmdline(rc), out, P_.root)) { next_standby_t_ = now + 10; return; }
  standby_proc_ = true; run_active_ = false; standby_spawn_t_ = now; cur_runner_pid_ = (int)runner_.pid; foreign_status_pids_.clear();
  svc_event("standby_spawn", jnum("pid", runner_.pid));
  logf("standby runner started pid %d (model load + warm-up + DDS monitors happen now, before any F1+F3) -> logs/standby.out", (int)runner_.pid);
}

// ---- V2.5 pre-warmed standby per dance. While idle: the default dance's standby is runner_, the other dances' standbys live in pool_ (one process each: model loaded + warm-up done + DDS monitors armed;
// NO lock, NO command writer, NO RPC - exactly the standby of V1.5.1, only more of them). Each has its OWN status / trigger file, so a trigger can only reach the runner it is addressed to.
// A load chord of a pre-warmed dance makes that process the current runner_ (the others are stopped: one runner at a time during the check and the run); the integrity checks at the trigger are
// untouched (the runner re-hashes the artifacts and re-checks everything after the trigger, exactly as before). After the run has settled, the standbys are started again, one after the other.
void Service::spawn_spare() {
  if (!identity_fatal_.empty() || guardian_fatal_) return;
  const double now = mono();
  if (now < next_spare_t_) return;
  for (auto& kv : pool_) if (kv.second.phase != "STANDBY" && !kv.second.dying) return;   // one model load at a time
  if ((int)pool_.size() + 1 >= site_.standby_max) return;
  for (auto& d : P_.cfg.dances) {
    if (!d.enabled || d.name == default_dance_ || pool_.count(d.name) || spare_disabled_.count(d.name)) continue;
    Spare sp;
    sp.dance = d.name; sp.status_file = P_.logs + "/runner_status_" + d.name + ".json"; sp.trigger_file = P_.logs + "/TRIGGER_" + d.name; sp.t_spawn = now;
    ::unlink(sp.status_file.c_str()); ::unlink(sp.trigger_file.c_str());
    RunnerCmd rc = runner_cmd(d.name);
    rc.standby = true; rc.trigger_file = sp.trigger_file; rc.status_file = sp.status_file;
    sp.c.name = "runner";
    const std::string out = P_.logs + "/standby_" + d.name + ".out";
    struct stat sb;
    if (::stat(out.c_str(), &sb) == 0 && sb.st_size > (4 << 20)) ::unlink(out.c_str());
    if (!spawn_child(sp.c, runner_cmdline(rc), out, P_.root)) { next_spare_t_ = now + 10; return; }
    svc_event("standby_spawn", jnum("pid", sp.c.pid) + "," + jstr("dance", d.name));
    logf("standby runner for dance '%s' started pid %d (pre-warm, sequential) -> logs/standby_%s.out", d.name.c_str(), (int)sp.c.pid, d.name.c_str());
    pool_[d.name] = sp;
    next_spare_t_ = now + 0.5;
    return;
  }
}

void Service::poll_spares(double now) {
  for (auto it = pool_.begin(); it != pool_.end();) {
    Spare& sp = it->second;
    if (reap(sp.c)) {
      const double life = now - sp.t_spawn;
      if (!sp.dying) {
        logf("standby runner of dance '%s' ended after %.1f s before any trigger (rc=%d); control was never touched", sp.dance.c_str(), life, sp.c.rc);
        svc_event("standby_exit", jnum("rc", sp.c.rc) + "," + jnum("life_s", life) + "," + jstr("dance", sp.dance));
        if (life < 10.0 && ++spare_fails_[sp.dance] >= 3) { spare_disabled_.insert(sp.dance); logf("WARNING: the standby of dance '%s' failed 3 times within 10 s: its pre-warming is DISABLED (that dance loads cold; see logs/standby_%s.out)", sp.dance.c_str(), sp.dance.c_str()); }
        next_spare_t_ = now + std::min(30.0, std::pow(2.0, spare_fails_[sp.dance]));
      }
      ::unlink(sp.status_file.c_str()); ::unlink(sp.trigger_file.c_str());
      it = pool_.erase(it);
      continue;
    }
    if (!sp.dying) {
      std::string st;
      if (read_file(sp.status_file, st)) {
        const int spid = atoi(json_find_raw(st, "pid").c_str());
        const std::string ph = json_find_string(st, "phase"), spkg = json_find_string(st, "pkg");
        if ((spid == 0 || spid == (int)sp.c.pid) && (spkg.empty() || spkg == PM_PACKAGE_ID) && !ph.empty() && ph != sp.phase) {
          sp.phase = ph;
          svc_event("standby_phase", jstr("dance", sp.dance) + "," + jstr("phase", ph));
          if (ph == "STANDBY") { logf("standby of dance '%s' is ready (%.2f s after its start)", sp.dance.c_str(), now - sp.t_spawn); spare_fails_[sp.dance] = 0; }
          if (ph == "REFUSED") logf("standby runner of dance '%s' REFUSED: %s", sp.dance.c_str(), json_find_string(st, "reason").c_str());
        }
      }
    }
    ++it;
  }
}

void Service::stop_pool(const char* why) {
  for (auto& kv : pool_) if (!kv.second.dying) { kv.second.dying = true; term_child(kv.second.c, std::string("standby of '") + kv.first + "': " + why); }
}

bool Service::adopt_spare(const std::string& dance) {
  auto it = pool_.find(dance);
  if (it == pool_.end() || it->second.dying || it->second.phase != "STANDBY" || !it->second.c.alive()) return false;
  // the default dance's standby (runner_) is not needed any more for this load: stop it (it never held control)
  logf("load chord of dance '%s': its pre-warmed standby (pid %d) takes over; the standby of '%s' is stopped", dance.c_str(), (int)it->second.c.pid, standby_dance_.c_str());
  term_child(runner_, "dance switch (another pre-warmed standby is used)");   // an idle standby never held the lock / control: it ends on SIGTERM at once; reaped in the background (poll_spares)
  Spare old; old.c = runner_; old.c.name = "runner"; old.dance = standby_dance_; old.dying = true; old.status_file = status_file_; old.trigger_file = trigger_file_;
  ::unlink(trigger_file_.c_str());
  Spare sp = it->second;
  pool_.erase(it);
  pool_["~old" + std::to_string((int)old.c.pid)] = old;
  runner_ = sp.c; runner_.name = "runner";
  status_file_ = sp.status_file; trigger_file_ = sp.trigger_file;
  standby_dance_ = dance; standby_proc_ = true; runner_phase_ = "STANDBY"; cur_runner_pid_ = (int)runner_.pid;
  svc_event("standby_adopted", jstr("dance", dance) + "," + jnum("pid", runner_.pid));
  return true;
}

void Service::spawn_runner() {
  std::string ts = timestamp_compact();
  run_dir_ = P_.logs + "/runs/" + ts;
  ::mkdir(run_dir_.c_str(), 0775);
  ::unlink(go_file_.c_str());
  ::unlink(announced_file_.c_str());
  go_ph_ = GoPhase();
  std::string latest = P_.logs + "/latest";
  if (runner_.alive() && standby_proc_ && standby_dance_ != cur_dance_ && adopt_spare(cur_dance_)) {}   // V2.5: the other dance has its own pre-warmed runner: it takes over the role of runner_
  if (runner_.alive() && standby_proc_ && standby_dance_ != cur_dance_) {  // the load chord of ANOTHER dance than the pre-warmed one: stop the idle standby (it never held control) and start a cold runner for that dance
    logf("load chord of dance '%s' but the pre-warmed runner holds '%s': standby runner stopped, cold runner for '%s'", cur_dance_.c_str(), standby_dance_.c_str(), cur_dance_.c_str());
    term_child(runner_, "dance switch");
    for (double t_end = mono() + 8.0; runner_.alive() && mono() < t_end;) { reap(runner_); sleep_s(0.02); }
    if (runner_.alive()) { killpg(runner_.pid, SIGKILL); for (double t_end = mono() + 2.0; runner_.alive() && mono() < t_end;) { reap(runner_); sleep_s(0.02); } }  // an idle standby runner never held the lock / control
    standby_proc_ = false; runner_phase_.clear(); ::unlink(trigger_file_.c_str());
  }
  stop_pool("a load is starting: one runner at a time during the check and the run");
  if (runner_.alive() && standby_proc_) {  // F1+F3 on a pre-warmed runner: only the trigger (the run directory travels in it)
    ::unlink(latest.c_str());
    if (symlink(run_dir_.c_str(), latest.c_str()) != 0) {}
    reported_voiced_ = false; run_active_ = true; standby_proc_ = false; summary_logged_ = false;
    svc_event("runner_spawn", jstr("run_dir", run_dir_) + "," + jstr("mode", have_mode_ ? mode_.name : "custom") + "," + jstr("via", "standby_trigger") + "," + jstr("standby_phase", runner_phase_));
    write_atomic(trigger_file_, "{" + jstr("run_dir", run_dir_) + "," + jnum("runner_pid", (double)runner_.pid) + "," + jnum("wall", wall()) + "," + jnum("t_mono", mono()) + "}\n");
    logf("pre-warmed runner pid %d triggered -> logs/runs/%s/ (standby phase was %s)", (int)runner_.pid, ts.c_str(), runner_phase_.empty() ? "?" : runner_phase_.c_str());
    return;
  }
  ::unlink(status_file_.c_str());
  runner_phase_.clear();
  runner_.name = "runner";
  RunnerCmd rc = runner_cmd(cur_dance_);
  rc.run_dir = run_dir_;
  run_active_ = true; reported_voiced_ = false; standby_proc_ = false; summary_logged_ = false; foreign_status_pids_.clear();
  svc_event("runner_spawn", jstr("run_dir", run_dir_) + "," + jstr("mode", have_mode_ ? mode_.name : "custom") + "," + jstr("via", "cold_start"));
  std::vector<std::string> args = runner_cmdline(rc);
  if (!spawn_child(runner_, args, run_dir_ + "/runner.out", P_.root)) { m_->state = St::IDLE; run_active_ = false; return; }
  cur_runner_pid_ = (int)runner_.pid;
  ::unlink(latest.c_str());
  if (symlink(run_dir_.c_str(), latest.c_str()) != 0) {}
  logf("runner started (cold: no pre-warmed runner available) pid %d -> logs/runs/%s/", (int)runner_.pid, ts.c_str());
}

void Service::do_acts(const Acts& acts) {
  for (auto& a : acts) {
    switch (a.k) {
      case Act::NOTE: log_state(a.s); break;
      case Act::SAY: say_(a.s); break;
      case Act::SPAWN: spawn_runner(); break;
      case Act::GO:  // the GO file is written only after every key is released (the factory remote also sees L1+A): see release_gate()
        pending_go_ = true; pending_go_t0_ = mono(); m_->pre_go = true;
        log_state("take-over requested: waiting for all keys to be released (>= 0.25 s) before the announcement starts");
        break;
      case Act::TERMINATE: term_child(runner_, a.s); break;
      case Act::CLEAN: reset_run_state(); break;
      case Act::ESCALATE:
        logf("CRITICAL ESCALATE: %s -> e-stop latch + SIGTERM to the runner (guardian backup stays active)", a.s.c_str());
        write_atomic(DEFAULT_ESTOP, "service escalation " + std::to_string(wall()) + "\n");
        escalation_latched_ = true;
        term_child(runner_, a.s);
        break;
    }
  }
}

Settle Service::settle_status() {
  Settle x;
  x.fsm_ok = last_recovery_ok_ && (last_final_fsm_ == 500 || last_final_fsm_ == 801 || last_final_fsm_ == 802) && last_final_mode_ == "WALKRUN";
  const double age = last_lowstate_.load() > 0 ? mono() - last_lowstate_.load() : 1e9;
  x.stable_s = (age < 0.3 && quiet_since_.load() > 0) ? mono() - quiet_since_.load() : 0;
  x.lock_free = !lock_probe(DEFAULT_LOCK).held;
  x.guardian_ok = guardian_ok() && !guardian_fatal_;
  x.guardian_done = !pending_guardian_report_;
  return x;
}

// ---------------------------------------------------------------------------------------------------- V2.6.1 dance music + LED strip
void Service::av_start() {
  AudioOptions ao;
  ao.enabled = armed_ && !keytest_ && !a_.has("--no-audio");
  ao.audio_dir = P_.root + "/audio"; ao.logs_dir = P_.logs;
  ao.g = P_.cfg.audio;
  for (auto& d : P_.cfg.dances) if (d.enabled) ao.dances.emplace_back(d.name, d.audio);
  ao.event = [this](const std::string& kind, const std::string& fields) { svc_event(kind, fields); };
  ao.tts_busy = [this] { return tts_.busy(); };
  av_.start(ao);
  av_on_ = ao.enabled;
  if (!av_on_) { logf("[audio] disabled (%s)", !armed_ ? "check mode: never dances" : keytest_ ? "--keytest" : "--no-audio"); return; }
  tts_.set_pre_speak([this](const std::string&) { av_.end_run("emergency announcement", 0.5); });   // the music is stopped BEFORE 急停 / 阻尼模式 is handed to the audio service
  int n_music = 0;
  for (auto& d : P_.cfg.dances) if (d.enabled && d.audio.music) { n_music++; logf("[audio] dance %s: music %s offset %.3f s volume %d%%", d.name.c_str(), d.audio.pcm.c_str(), d.audio.offset_s, d.audio.volume); }
  logf("[audio] light %s (dance colour RGB(%d,%d,%d), idle colour RGB(%d,%d,%d)); %d dance(s) with music; stream chunk %.2f s, lead %.2f s", ao.g.light ? "on" : "off", DANCE_RGB[0], DANCE_RGB[1], DANCE_RGB[2],
       ao.g.idle_rgb[0], ao.g.idle_rgb[1], ao.g.idle_rgb[2], n_music, ao.g.chunk_s, ao.g.lead_s);
  av_.prepare_all();
  av_.recover_light();
}

// GO (keys released, announcement starts): from now on the runner's dance_t0.json of THIS run is accepted. A mode with a paused reference (hold / exit) never dances: no music, no light.
void Service::av_arm() {
  if (!av_on_) return;
  av_.prepare(cur_dance_);   // re-check the file of this dance (changed on disk -> reloaded now, before the announcement)
  avr_ = AvRun();
  avr_.armed = ref_mode_ == "running";
  avr_.run_dir = run_dir_; avr_.dance = cur_dance_; avr_.t_arm = mono();
  if (!avr_.armed) svc_event("audio_skipped", jstr("why", "reference mode is " + ref_mode_ + ": no dance, no music, no light"));
}

// every main-loop pass (<= 20 ms): pick up the runner's dance start, and end the audio of a run that is over - whatever the cause (normal end, START x2, L2+B, fault, runner crash, cancel, service state change)
void Service::av_poll(double now) {
  if (!av_on_ || !avr_.armed) return;
  if (!avr_.t0_seen && !avr_.run_dir.empty()) {
    std::string doc;
    if (read_file(avr_.run_dir + "/dance_t0.json", doc)) {
      const int rp = atoi(json_find_raw(doc, "runner_pid").c_str());
      const std::string dn = json_find_string(doc, "dance");
      if (rp != cur_runner_pid_ || dn != avr_.dance) {
        logf("[audio] dance_t0.json ignored: written by runner pid %d dance '%s', expected pid %d dance '%s'", rp, dn.c_str(), cur_runner_pid_, avr_.dance.c_str());
        svc_event("audio_t0_ignored", jnum("pid", rp) + "," + jstr("dance", dn));
        avr_.t0_seen = true;   // never retried: a foreign file is not this run's
      } else {
        avr_.t0_seen = true;
        RunSchedule sc;
        sc.token = avr_.run_dir; sc.dance = avr_.dance;
        sc.t_take = atof(json_find_raw(doc, "t_take_mono").c_str());
        sc.t_dance0 = atof(json_find_raw(doc, "t_dance0_mono").c_str());
        sc.failsafe_s = atof(json_find_raw(doc, "failsafe_s").c_str());
        if (!(sc.t_dance0 > 0) || !(sc.t_take > 0)) { logf("[audio] dance_t0.json unreadable: %s", doc.c_str()); svc_event("audio_t0_ignored", jstr("why", "unreadable")); }
        else {
          char tb[96]; snprintf(tb, sizeof tb, "\"t_take_mono\":%.6f,\"t_dance0_mono\":%.6f", sc.t_take, sc.t_dance0);
          svc_event("dance_t0", std::string(tb) + "," + jnum("seen_after_t_take_ms", (now - sc.t_take) * 1e3) + "," + jnum("until_dance0_s", sc.t_dance0 - now) + "," + jnum("failsafe_s", sc.failsafe_s));
          av_.begin_run(sc);
        }
      }
    }
  }
  std::string why;
  if (!runner_.alive()) why = "runner process ended";
  else if (runner_phase_ == "EXIT" || runner_phase_ == "REPORTED") why = "runner phase " + runner_phase_ + " (dance over, operator exit or fault)";
  else if (m_->state != St::RUNNING) why = std::string("service state ") + st_name(m_->state);
  if (!why.empty()) { av_.end_run(why); avr_.armed = false; }
}

void Service::reset_run_state() {
  ::unlink(go_file_.c_str());
  ::unlink(announced_file_.c_str());
  go_ph_ = GoPhase();
  ::unlink(trigger_file_.c_str());
  ::unlink(status_file_.c_str());
  runner_phase_.clear();
  pending_go_ = false; pending_go_t0_ = 0; m_->pre_go = false;
  pending_guardian_report_ = false; summary_logged_ = false;
  if (escalation_latched_ && !runner_.alive()) {  // the latch the SERVICE wrote at an escalation is removed once the run has settled; an operator latch (./start.sh --estop) is never touched
    std::string d;
    if (read_file(DEFAULT_ESTOP, d) && d.rfind("service escalation", 0) == 0) { ::unlink(DEFAULT_ESTOP); logf("e-stop latch written by the service escalation removed (run settled)"); }
    escalation_latched_ = false;
  }
  m_->user_abort = false; m_->escalated = false; m_->g_warned = false; m_->exit_recoverable = false; m_->deadline = m_->abort_deadline = -1;
  if (site_.log_mode != "full" && !run_dir_.empty() && file_exists(run_dir_ + "/console.log")) ::unlink((run_dir_ + "/runner.out").c_str());   // V2.6 compact: runner.out duplicates console.log
  { const std::string rs = rotate_logs(P_.logs, site_.log_keep_runs, site_.log_max_mb, run_dir_); if (!rs.empty()) logf("%s", rs.c_str()); }
    svc_event("run_state_cleared", jstr("note", "go/status files removed, phase + abort/escalation flags reset; the next runner is a new process (fresh Policy history, previous action and reference index)"));
}

// one line per finished run + the voice announcement of the outcome (details: logs/runs/<time>/run_report.json)
void Service::report_summary(int rc, bool user_abort, St was) {
  std::string doc;
  m_->detail.clear();
  if (!read_file(run_dir_ + "/run_report.json", doc)) {
    logf("no run_report.json (runner rc=%d)", rc);
    if (rc >= 0 && !run_dir_.empty()) {  // P5.1: the runner died without a report: rebuild one from the log files (CRASH_NO_REPORT) + anomaly summary
      FinalizeResult fr = finalize_run(run_dir_, "", "service salvage (runner rc=" + std::to_string(rc) + ")");
      logf("salvaged run_report.json from the logs: %s (%d fail, %d warn) -> %s/anomaly_summary.txt", fr.level.c_str(), fr.n_fail, fr.n_warn, run_dir_.c_str());
      svc_event("run_salvaged", jstr("run_dir", run_dir_) + "," + jnum("runner_rc", rc));
    }
    if (rc > 0) {
      if (was == St::RUNNING && guardian_.alive() && (runner_phase_ == "ARM" || runner_phase_ == "RUN" || runner_phase_ == "EXIT")) {  // the runner died in control: the guardian runs the SAME exit policy; its result decides what is said
        pending_guardian_report_ = true; pending_guardian_t_ = mono();
        logf("runner ended without a report: waiting for the guardian take-over result (%s)", guardian_report_.c_str());
      } else logf("the runner ended without a report and was not in control (rc=%d): nothing was sent", rc);
    }
    return;
  }
  {  // V1.8: the report must be the one of MY runner (a shared run directory used to mix two runners' files: BLOCKED + READY of different processes)
    const std::string rp = json_find_raw(doc, "runner_pid"), pk = json_find_string(doc, "package_id");
    if ((!rp.empty() && atoi(rp.c_str()) != cur_runner_pid_) || (!pk.empty() && pk != PM_PACKAGE_ID)) {
      logf("CRITICAL: run_report.json in %s was written by runner pid %s package %s, not by my runner (pid %d, package %s): IGNORED (two framework instances share this directory)", run_dir_.c_str(), rp.c_str(), pk.c_str(), cur_runner_pid_, PM_PACKAGE_ID);
      return;
    }
  }
  std::string result = json_find_string(doc, "result"), reason = json_find_string(doc, "exit_reason"), fault = json_find_string(doc, "fault"), mode = json_find_string(doc, "requested_mode");
  bool confirmed = json_find_raw(doc, "exit_confirmed") == "true", took = json_find_raw(doc, "took_control") == "true", rec_ok = json_find_raw(doc, "recovery_ok") == "true";
  m_->exit_recoverable = took && rec_ok && (result == "COMPLETED" || result == "EXITED_WALKRUN") && fault_recoverable(fault);
  last_result_ = result; last_final_mode_ = json_find_string(doc, "final_mode"); last_final_fsm_ = atoi(json_find_raw(doc, "final_fsm").c_str()); last_recovery_ok_ = rec_ok;
  const bool first_summary = !summary_logged_;
  if (!summary_logged_) {  // logged once per run (the report is read at REPORTED and again at the runner exit)
    summary_logged_ = true;
    logf("run result=%s reason=%s fault=%s requested_mode=%s final_mode=%s final_fsm=%d recovery_ok=%d entry_fsm=%s", result.c_str(), reason.c_str(), fault.c_str(), mode.c_str(), last_final_mode_.c_str(), last_final_fsm_,
         (int)rec_ok, json_find_raw(doc, "entry_fsm").c_str());
  }
  m_->detail = "result " + result + ", final_fsm " + std::to_string(last_final_fsm_) + ", final_mode " + last_final_mode_ + ", recovery_ok " + (rec_ok ? "true" : "false");
  if (took && !rec_ok && result != "EMERGENCY_PASSIVE" && result != "COMPLETED")
    logf("!!! RECOVERY NOT CONFIRMED (%s): the OEM is in fsm %d (%s), not the requested %s. Check the robot, read logs/runs/*/run_report.json, the next F1+F3 admission decides (no ack needed)", result.c_str(), last_final_fsm_, last_final_mode_.c_str(), mode.c_str());
  size_t pos = 0;
  while (first_summary && (pos = doc.find("\"pass\":false", pos)) != std::string::npos) {  // BLOCKED items (logged once per run, like the result line)
    size_t s = doc.rfind("{\"item\":\"", pos);
    if (s != std::string::npos) logf("  BLOCKED item: %s", doc.substr(s, doc.find('}', pos) - s).c_str());
    pos += 12;
  }
  // V2.5: the result is NEVER spoken. The line above ("run result=... reason=... fault=... recovery_ok=...") + the BLOCKED items + run_report.json / field_summary.txt are the record.
  (void)confirmed; (void)user_abort; (void)took; (void)rc;
}

// logs/mode_pass.jsonl: one line per finished run of a named mode; start.sh refuses a mode whose prerequisite mode has no pass record (the test ORDER).
// PASS = the mode ran to its planned end with a CONFIRMED WalkRun hand-back and the anomaly summary has no FAIL (mode "exit": an operator START x2 stop counts as the planned end).
void Service::record_mode_pass() {
  std::string doc;
  if (!have_mode_ || run_dir_.empty() || !read_file(run_dir_ + "/run_report.json", doc)) return;
  const std::string result = json_find_string(doc, "result"), reason = json_find_string(doc, "exit_reason");
  size_t an = doc.find("\"anomaly\":{\"level\":\"");
  const std::string level = an == std::string::npos ? "UNKNOWN" : doc.substr(an + 20, doc.find('"', an + 20) - an - 20);
  const bool recovery = json_find_raw(doc, "recovery_ok") == "true";
  const bool took = json_find_raw(doc, "took_control") == "true";
  const bool recordable = took || result == "REFUSED" || result == "BLOCKED" || result == "GO_REFUSED" || result == "CHECK_PASSED";
  if (!recordable) return;  // aborted before control: nothing to record
  const bool planned = result == "COMPLETED" || result == "CHECK_PASSED" || (mode_.name == "exit" && result == "EXITED_WALKRUN" && reason.rfind("REMOTE_STOP", 0) == 0);
  const bool pass = planned && (recovery || !took) && level != "FAIL" && !mode_overrides_;
  char b[900];
  snprintf(b, sizeof b, "{\"wall\":%.3f,\"mode\":\"%s\",\"result\":\"%s\",\"exit_reason\":\"%s\",\"recovery_ok\":%s,\"anomaly\":\"%s\",\"pass\":%s,\"overrides\":%s,\"run_dir\":\"%s\"}\n", wall(), mode_.name.c_str(), result.c_str(),
           json_escape(reason).c_str(), recovery ? "true" : "false", level.c_str(), pass ? "true" : "false", mode_overrides_ ? "true" : "false", json_escape(run_dir_).c_str());
  FILE* f = fopen((P_.logs + "/mode_pass.jsonl").c_str(), "a");  // HISTORY for the menu / the record only: it never gates a start (P5.2)
  if (f) { fputs(b, f); fclose(f); }
  logf("mode %s: %s (result %s, anomaly %s) -> logs/mode_pass.jsonl (history only)", mode_.name.c_str(), pass ? "PASS recorded" : "NOT passed", result.c_str(), level.c_str());
}

// GO is written only once every key has been released for 0.25 s: the factory remote receives the same L1+A, and the runner must not take control
// while a factory chord is still being evaluated. Not released within 3 s -> the prepared runner is cancelled.
void Service::release_gate() {
  if (!pending_go_) return;
  double now = mono();
  if (!runner_.alive()) { pending_go_ = false; return; }
  const double free_for = (last_keys_.load() == 0 && free_since_.load() > 0) ? now - free_since_.load() : 0;   // keys are tracked continuously: a release that happened during the admission counts at once
  if (free_for >= 0.25) {
    {
      // V1.6: GO now means "keys released, start the announcement": the runner enters GO_WAIT (monitoring, robot NOT taken over), the service says 开始执行, and only after the announcement has FINISHED
      // (+ announce_wait_s, measured by the runner) does the runner re-verify and take over. See announce_gate().
      ::unlink(announced_file_.c_str());
      go_ph_ = GoPhase();
      go_ph_.on = true; go_ph_.t0 = now; m_->pre_go = false;
      char b[160];
      snprintf(b, sizeof b, "{\"wall\":%.3f,\"runner_pid\":%d,\"announce\":1,\"announce_max_s\":%.2f}\n", wall(), (int)runner_.pid, site_.announce_max_s);
      write_atomic(go_file_, b);
      pending_go_ = false;
      log_state("keys released, announcing 开始舞蹈，请保持安全距离; the runner takes control only after the announcement finished + announce_wait_s (ARM -> take-over -> motion window -> hand-back)");
      av_arm();
      go_ph_.ticket = say_(PH_GO, "go", true);  // force: the take-over waits for THIS announcement
      svc_event("announce_begin", jstr("text", PH_GO) + "," + jnum("ticket", (double)go_ph_.ticket) + "," + jnum("announce_max_s", site_.announce_max_s) + "," + jnum("announce_wait_s", site_.announce_wait_s));
    }
  }
  if (pending_go_ && now - pending_go_t0_ > 3.0) {
    pending_go_ = false;
    m_->user_abort = true;
    m_->pre_go = false;
    log_state("GO cancelled: keys were not released within 3 s (the prepared runner is stopped, nothing was sent)");
    term_child(runner_, "GO keys not released");
  }
}

// V1.6: the audio service has no playback-finished callback. Finished = TtsMaker returned + estimated speaking time (Tts::status().est_done), but NEVER later than announce_max_s after the
// announcement began (hard cap: the wait cannot hang). No audio / TTS disabled / RPC rejected -> finished at once. The runner (not the service) then waits announce_wait_s and re-verifies everything.
void Service::announce_gate() {
  if (!go_ph_.on) return;
  const double now = mono();
  if (!runner_.alive()) { go_ph_.on = false; svc_event("announce_abandoned", jstr("why", "runner ended")); return; }
  SayStatus s = tts_.status(go_ph_.ticket);
  const char* via = nullptr;
  if (go_ph_.ticket == 0 || !s.known) via = "no_tts";
  else if (s.dropped) via = "dropped";
  else if (s.rpc_done && now >= s.est_done) via = s.audio && s.rc == 0 ? "estimated" : (s.audio ? "rpc_rejected" : "no_audio");
  if (!via && now - go_ph_.t0 >= site_.announce_max_s) via = "cap";
  if (!via) return;
  char b[320];
  snprintf(b, sizeof b, "{\"wall\":%.3f,\"via\":\"%s\",\"announce_s\":%.3f,\"rpc_rc\":%d,\"est_play_s\":%.3f}\n", wall(), via, now - go_ph_.t0, s.rc, s.est_play_s);
  write_atomic(announced_file_, b);
  svc_event("announce_done", jstr("via", via) + "," + jnum("announce_s", now - go_ph_.t0) + "," + jnum("rpc_rc", s.rc) + "," + jnum("rpc_ms", s.rpc_done ? (s.t_rpc_end - s.t_rpc_start) * 1e3 : -1) + "," + jnum("est_play_s", s.est_play_s) + "," +
                           jnum("announce_wait_s", site_.announce_wait_s));
  log_state(std::string("announcement finished (") + via + ", " + std::to_string(now - go_ph_.t0) + " s): the runner waits announce_wait_s, re-verifies, then takes over");
  go_ph_.on = false;
}

void Service::tick_children() {
  double now = mono();
  if (runner_.alive()) {
    std::string st;
    if (read_file(status_file_, st)) {
      std::string ph = json_find_string(st, "phase");
      // V1.8: a status that does not come from MY runner (pid) or from my package is never used (the old design trusted whatever file was there: a second framework instance could turn a BLOCKED into READY)
      const int spid = atoi(json_find_raw(st, "pid").c_str());
      const std::string spkg = json_find_string(st, "pkg");
      if (!ph.empty() && ((spid != 0 && spid != (int)runner_.pid) || (!spkg.empty() && spkg != PM_PACKAGE_ID))) {
        if (foreign_status_pids_.insert(spid).second) {
          logf("CRITICAL: runner_status.json is written by pid %d (package %s) but my runner is pid %d (package %s): IGNORED. Another framework instance is writing the same files (./start.sh --restart)", spid, spkg.empty() ? "?" : spkg.c_str(), (int)runner_.pid, PM_PACKAGE_ID);
          svc_event("foreign_status", jnum("pid", spid) + "," + jstr("pkg", spkg) + "," + jstr("phase", ph));
        }
        ph.clear();
      }
      if (!ph.empty() && ph != runner_phase_) {
        runner_phase_ = ph;
        svc_event("runner_phase", jstr("phase", ph));
        if (ph == "REFUSED") {
          const std::string why = json_find_string(st, "reason");
          logf("runner REFUSED: %s", why.c_str());
          if (why.rfind("VERSION MISMATCH", 0) == 0 || why.rfind("ARTIFACT MISMATCH", 0) == 0) latch_identity(why.rfind("VERSION", 0) == 0 ? why : "VERSION MISMATCH: " + why, !reported_voiced_);
        }
        m_->guardian_ok_now = guardian_ok_running() || guardian_ok();
        do_acts(m_->runner_status(ph, now, json_find_raw(st, "ready_ok") == "true"));
        if (ph == "REPORTED" && !reported_voiced_) report_summary(-1, m_->user_abort, m_->state);  // P5.1: announce the REAL result as soon as the report exists (the runner keeps recording the post-exit state for a few more seconds)
      }
    }
    if (!run_active_ && reap(runner_)) {  // V1.5.1: the pre-warmed runner ended before any trigger (signal / no lowstate / refusal / crash): nothing was ever sent
      const double life = now - standby_spawn_t_;
      logf("standby runner ended after %.1f s before any trigger (rc=%d); control was never touched", life, runner_.rc);
      svc_event("standby_exit", jnum("rc", runner_.rc) + "," + jnum("life_s", life));
      standby_proc_ = false; runner_phase_.clear();
      if (life < 10.0) {
        if (++standby_quick_fails_ >= 3) { standby_disabled_ = true; logf("WARNING: the standby runner failed %d times within 10 s: pre-warming is DISABLED (F1+F3 starts a cold runner; see logs/standby.out)", standby_quick_fails_); }
        next_standby_t_ = now + std::min(30.0, std::pow(2.0, standby_quick_fails_));
      } else { standby_quick_fails_ = 0; next_standby_t_ = now + 1.0; }
    } else if (run_active_ && reap(runner_)) {
      int rc = runner_.rc;
      bool ua = m_->user_abort;
      St was = m_->state;
      report_summary(rc, ua, was);
      record_mode_pass();
      svc_event("runner_exit", jnum("rc", rc) + "," + jstr("result", last_result_));
      run_active_ = false;
      Acts acts = m_->runner_exit(rc, now);
      do_acts(acts);
      ::unlink(go_file_.c_str());
    }
  }
  if (guardian_.alive() && reap(guardian_)) {
    logf("guardian ended (rc=%d); see logs/guardian/", guardian_.rc);
    on_guardian_ended();
    std::string gdoc;
    if (!guardian_report_.empty() && read_file(guardian_report_, gdoc) && json_find_string(gdoc, "action") == "take_over") {
      std::string res = json_find_string(gdoc, "result");
      logf("guardian take-over result=%s requested_mode=%s final_mode=%s final_fsm=%s recovery_ok=%s (%s)", res.c_str(), json_find_string(gdoc, "requested_mode").c_str(), json_find_string(gdoc, "final_mode").c_str(),
           json_find_raw(gdoc, "final_fsm").c_str(), json_find_raw(gdoc, "recovery_ok").c_str(), json_find_string(gdoc, "reason").c_str());
      last_result_ = "GUARDIAN_" + res; last_final_mode_ = json_find_string(gdoc, "final_mode"); last_final_fsm_ = atoi(json_find_raw(gdoc, "final_fsm").c_str()); last_recovery_ok_ = json_find_raw(gdoc, "recovery_ok") == "true";
      if (!run_dir_.empty()) {  // keep the guardian's take-over next to the crashed run
        write_atomic(run_dir_ + "/guardian_report.json", gdoc);
        std::string gdir = json_find_string(gdoc, "log_dir");
        if (!gdir.empty()) { ::unlink((run_dir_ + "/guardian_takeover").c_str()); if (symlink(gdir.c_str(), (run_dir_ + "/guardian_takeover").c_str()) != 0) {} }
        svc_event("guardian_takeover", jstr("result", res) + "," + jstr("run_dir", run_dir_) + "," + jstr("log_dir", gdir));
      }
      if (pending_guardian_report_) pending_guardian_report_ = false;  // result logged above (guardian take-over result=...)
      if (m_->state == St::SETTLE) m_->detail += " [guardian: " + res + ", final fsm " + std::to_string(last_final_fsm_) + "]";
    } else if (pending_guardian_report_) { pending_guardian_report_ = false; logf("guardian ended without a take-over report: the runner crash is recorded by the salvaged run_report.json"); }
  }
  if (pending_guardian_report_ && now - pending_guardian_t_ > 40.0) { pending_guardian_report_ = false; logf("CRITICAL: no guardian take-over result within 40 s after the runner died in control: check the robot (logs/guardian/)"); }
}

void Service::handle_event(const Ev& ev) {
  double now = mono();
  bool gok = guardian_ok();
  switch (ev.k) {
    case Ev::KEYS:
      svc_event("keys", jnum("keys", ev.keys) + "," + jstr("text", keys_text(ev.keys)) + "," + jnum("byte2", ev.b2) + "," + jnum("byte3", ev.b3));
      if (keysf_) {
        fprintf(keysf_, "%s %.3f byte2=0x%02x byte3=0x%02x keys=%s\n", timestamp_compact().c_str(), wall(), ev.b2, ev.b3, keys_text(ev.keys).c_str());
        fflush(keysf_);
      }
      break;
    case Ev::PREPARE: {
      log_state("prepare chord " + P_.cfg.prepare_text + " detected");
      svc_event("prepare_chord", jstr("state", st_name(m_->state)));
      m_->guardian_why = guardian_why_;
      Acts a = m_->chord_prepare(now, precheck());
      if (m_->state == St::SELECT_WAIT) { select_entered_ = ev.t; select_wait_ = true; }
      do_acts(a);
      break;
    }
    case Ev::TRIGGER: {
      const DanceCfg& d = P_.cfg.dances[ev.dance];
      log_state("trigger chord " + d.trigger_text + " detected (dance " + d.name + ")");
      svc_event("trigger_chord", jstr("dance", d.name) + "," + jstr("chord", d.trigger_text) + "," + jstr("state", st_name(m_->state)));
      if (m_->state == St::SELECT_WAIT && last_full_release_.load() <= select_entered_.load()) {   // the preparation chord and the trigger chord must be separated by a full key release
        log_state("trigger " + d.trigger_text + " ignored: all keys must be released after F1+F3 before a dance chord (release everything, then press the dance chord)");
        break;
      }
      if (m_->state == St::SELECT_WAIT) { cur_dance_ = d.name; svc_event("dance_selected", jstr("dance", cur_dance_)); }
      m_->guardian_why = guardian_why_;
      do_acts(m_->chord_trigger(d.name, d.trigger_text, now, gok));
      break;
    }
    case Ev::KT: log_state("KEYTEST: recognised chord " + chords_kt_[ev.dance].first + " (exact set, held >= 0.15 s); nothing is armed"); break;
    case Ev::START2: log_state("START double-click detected"); do_acts(m_->start_double(now)); break;
    case Ev::DAMP:
      if (m_->state == St::SELECT_WAIT) {   // L2+B before any dance was started: cancel the selection (nothing was loaded or armed)
        do_acts(m_->cancel_select(now, "L2+B"));
        say_(PH_DAMP, "l2b");
        break;
      }
      log_state("L2+B detected during control: emergency PASSIVE (damping) is executed by the runner; spoken once");
      svc_event("l2b_detected", jstr("phase", runner_phase_));
      say_(PH_DAMP, "l2b");
      break;
  }
}

int Service::run() {
  ::mkdir(P_.logs.c_str(), 0775);
  for (const char* d : {"/runs", "/guardian"}) ::mkdir((P_.logs + d).c_str(), 0775);
  state_file_ = P_.logs + "/state.json"; status_file_ = P_.logs + "/runner_status.json"; go_file_ = P_.logs + "/GO"; trigger_file_ = P_.logs + "/TRIGGER"; announced_file_ = P_.logs + "/ANNOUNCED";
  int lockfd = ::open((P_.logs + "/service.lock").c_str(), O_RDWR | O_CREAT, 0664);
  if (lockfd < 0 || ::flock(lockfd, LOCK_EX | LOCK_NB) != 0) { std::string who; read_file(P_.logs + "/service.pid", who); fprintf(stderr, "another partymimic service (pid %s) already holds %s/service.lock: refusing to start a second one (./start.sh --stop)\n", who.empty() ? "?" : who.c_str(), P_.logs.c_str()); write_start("failed", "another partymimic service (pid " + (who.empty() ? std::string("?") : who) + ") already runs: ./start.sh --stop"); return 2; }
  // V1.8: ONE service per machine (real) / sim universe, locked in /tmp (a replaced logs/ directory used to make logs/service.lock useless: an old V1.6 service and the new one ran side by side)
  static int lock2 = -1;
  lock2 = ::open(service_lock_path(sim_).c_str(), O_RDWR | O_CREAT, 0666);
  if (lock2 < 0 || ::flock(lock2, LOCK_EX | LOCK_NB) != 0) {
    std::string who; read_file(service_lock_path(sim_), who);
    fprintf(stderr, "another partymimic service (pid %s) already holds %s: refusing to start a second one (./start.sh --stop)\n", who.empty() ? "?" : who.c_str(), service_lock_path(sim_).c_str());
    write_start("failed", "another partymimic service (pid " + (who.empty() ? std::string("?") : who) + ") already runs: ./start.sh --stop");
    return 2;
  }
  { char b[32]; int n = snprintf(b, sizeof b, "%d\n", (int)getpid()); if (::ftruncate(lock2, 0) == 0 && ::write(lock2, b, (size_t)n) < 0) {} }
  { char b[32]; snprintf(b, sizeof b, "%d", (int)getpid()); write_atomic(P_.logs + "/service.pid", b); }
  for (const char* f : {"/service.log", "/service_events.jsonl", "/keys.log"}) {   // V2.6.2: bounded service-level logs (the run directories have their own rotation)
    struct stat sb;
    const std::string fp = P_.logs + f;
    if (::stat(fp.c_str(), &sb) == 0 && sb.st_size > (4 << 20)) ::rename(fp.c_str(), (fp + ".1").c_str());
  }
  log_set_file(P_.logs + "/service.log");
  log_set_tag("");
  {  // Identity gate: config.yaml valid, one installation, every dance's model files == config.yaml sha256. Mismatch = refuse to start (nothing is spawned, nothing is sent).
    std::string why;
    logf("identity: %s", identity_line().c_str());
    if (!identity_gate(P_, "", true, why, true)) {
      logf("REFUSED TO START: %s", why.c_str());
      fprintf(stderr, "service: %s\n", why.c_str());
      write_start("failed", why);
      return 2;
    }
    std::vector<ProcInfo> st = conflicting_procs(scan_procs(), (int)getpid(), sim_, P_.logs);
    if (!st.empty()) {
      logf("WARNING: %zu other partymimic framework process(es) of this user are alive (an older service/guardian/runner left over?):\n%s", st.size(), procs_text(st).c_str());
      if (a_.has("--cleanup-stale")) {
        CleanupResult c = cleanup_stale(st, [] { return lock_probe(DEFAULT_LOCK).held; });
        for (auto& x : c.actions) logf("cleanup: %s", x.c_str());
        if (!c.refused.empty()) logf("cleanup REFUSED: %s", c.refused.c_str());
        st = conflicting_procs(scan_procs(), (int)getpid(), sim_, P_.logs);
      }
      if (!st.empty()) {
        logf("REFUSED TO START: stale framework processes remain (listed above). Two frameworks on one robot share the remote controller, TRIGGER/GO files, the control lock and the guardian heartbeat. Stop them: ./start.sh --restart");
        fprintf(stderr, "service: stale partymimic processes are running:\n%s  -> ./start.sh --restart (it does the cautious clean-up itself)\n", procs_text(st).c_str());
        write_start("failed", "stale partymimic processes are running (cleanup refused or incomplete): " + procs_text(st));
        return 2;
      }
      logf("cleanup done: no other framework process remains");
    }
    exe_sig0_ = exe_sig();
    { std::string h; if (sha256_file(P_.config_yaml, h)) pkgfile0_ = h; }
  }
  keysf_ = fopen((P_.logs + "/keys.log").c_str(), "a");
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_signal;
  sigemptyset(&sa.sa_mask);
  for (int s : {SIGTERM, SIGINT, SIGHUP}) sigaction(s, &sa, nullptr);
  signal(SIGPIPE, SIG_IGN);

  if (!mode_err_.empty()) { fprintf(stderr, "service: %s\n", mode_err_.c_str()); logf("service: %s", mode_err_.c_str()); write_start("failed", mode_err_); return 2; }
  if (iface_.empty()) iface_ = detect_robot_iface();   // V2.6: the service finds the 192.168.123.x interface itself
  if (iface_.empty()) { fprintf(stderr, "service: no 192.168.123.x interface found: --iface IFACE required\n"); write_start("failed", "no 192.168.123.x network interface found: give --iface IFACE"); return 2; }
  if (!sim_ && iface_ == "lo") { fprintf(stderr, "service: the loopback interface is only for the test robot (--sim); give the robot network interface\n"); write_start("failed", "loopback interface is only for --sim"); return 2; }
  logf("service starting: target=%s iface=%s domain=%d entry_fsm=%s armed=%d run_s=%.2f ref=%s authority=%.2f", sim_ ? "sim" : "real", iface_.c_str(), domain_,
       a_.kv.count("--entry-fsm") ? a_.get("--entry-fsm").c_str() : "config.yaml", (int)armed_, run_s_, ref_mode_.c_str(), authority_);
  log_chord_table();
  if (!site_.err.empty()) logf("CONFIG ERROR in config.yaml: %s  (every runner will REFUSE until it is fixed)", site_.err.c_str());
  for (auto& w : site_.warnings) logf("WARNING: %s", w.c_str());
  if (run_s_ > LEGACY_MAX_RUN_S + 1e-9 || authority_ > LEGACY_MAX_AUTHORITY + 1e-9)
    logf("WARNING: run_s=%.2f / authority=%.2f EXCEED the legacy real-robot caps (%.1f s / %.1f); allowed only if config.yaml runtime max_run_s=%.2f / max_authority=%.2f permit it (compile-time limits %.0f s / %.1f)", run_s_, authority_, LEGACY_MAX_RUN_S, LEGACY_MAX_AUTHORITY, site_.max_run_s, site_.max_authority, ABS_MAX_RUN_S, ABS_MAX_AUTHORITY);
  if (!armed_) logf("CHECK MODE (not armed): F1+F3 runs the read-only load + checks and reports READY/BLOCKED (control is never taken); L1+A does nothing.");

  chord_prep_.reset(new ChordDetector(P_.cfg.prepare_keys));
  for (size_t i = 0; i < P_.cfg.dances.size(); i++) if (P_.cfg.dances[i].enabled) chords_trig_.emplace_back((int)i, new ChordDetector(P_.cfg.dances[i].trigger_keys));
  if (keytest_) {   // --keytest: listen-only; every slot chord + the prepare chord are recognised and logged, nothing is armed, no runner / guardian / standby is started, nothing is spoken
    armed_ = false;
    chords_kt_.emplace_back(P_.cfg.prepare_text, new ChordDetector(P_.cfg.prepare_keys));
    for (const char* slot : {"L1+A", "L1+B", "L1+X", "L1+Y", "R1+A", "R1+B", "R1+X", "R1+Y", "L2+A", "L2+X", "L2+Y", "R2+A", "R2+B", "R2+X", "R2+Y", "L1+UP", "L1+DOWN", "L1+LEFT", "L1+RIGHT", "R1+UP", "R1+DOWN", "R1+LEFT", "R1+RIGHT"}) { uint16_t bits = 0; std::string e; parse_chord(slot, bits, e); chords_kt_.emplace_back(slot, new ChordDetector(bits)); }
    logf("KEYTEST MODE: listening only. Press each chord (hold ~0.3 s, then release everything): the recognised chord is logged as 'KEYTEST: recognised chord ...' and shown in logs/keys.log. The robot is never touched.");
  }
  LinkOpts lo;
  lo.rpc = false;          // this process never calls the sport service: it cannot switch control
  lo.observe_cmd = false;  // and never creates a command writer
  Link link(iface_, domain_, lo);
  link.add_state_listener([this](const LinkState& st) { on_lowstate(st); });
  tts_.start(site_.tts && !a_.has("--no-tts") && !keytest_, site_.tts_volume, site_.announce_s_per_char);
  av_start();
  if (!keytest_) say_(PH_STARTED, "start");
  if (have_mode_) {
    logf("test mode: %s (%s) ref=%s run_s=%.2f validated=%d%s%s", mode_.name.c_str(), mode_.desc.c_str(), ref_mode_.c_str(), run_s_, (int)mode_.validated, mode_.check_only ? " CHECK ONLY (never armed)" : "", mode_overrides_ ? " [explicit options override the mode: not the validated envelope]" : "");
  }
  svc_event("service_start", jstr("mode", have_mode_ ? mode_.name : "custom") + "," + jstr("iface", iface_) + "," + jbool("armed", armed_) + "," + jnum("run_s", run_s_) + "," + jstr("ref_mode", ref_mode_));

  double t_state = 0, t_g = 0, t_pool = 0;
  const double t_start = mono();
  { const std::string rs = rotate_logs(P_.logs, site_.log_keep_runs, site_.log_max_mb, ""); if (!rs.empty()) logf("%s", rs.c_str()); }
  scan_environment(0);
  if (!keytest_) ensure_guardian();
  while (!g_stop) {
    {
      std::unique_lock<std::mutex> lk(qm_);
      if (q_.empty()) qcv_.wait_for(lk, std::chrono::milliseconds(20));
      while (!q_.empty()) {
        Ev e = q_.front();
        q_.pop_front();
        lk.unlock();
        handle_event(e);
        lk.lock();
      }
    }
    double now = mono();
    scan_environment(now);
    tick_children();
    select_wait_ = m_->state == St::SELECT_WAIT;
    release_gate();
    announce_gate();
    // the guardian ends by itself once the runner has handed control back ("normal end"): that is NOT a failure while the runner is in/after EXIT
    // P5.3 race fix: the guardian ends BY ITSELF as soon as the runner released the lock ("normal end"). That is only a failure while the runner is still IN CONTROL (ARM / RUN); in EXIT, REPORTED
    // (post-exit recording) or later it is expected - the old rule (phase == EXIT only) killed a healthy runner in its post-exit window with a false CRITICAL.
    in_control_ = runner_phase_ == "GO_WAIT" || runner_phase_ == "ARM" || runner_phase_ == "RUN";   // L2+B is spoken from the go announcement on (during GO_WAIT the runner cancels, from ARM on it damps)
    const bool in_control = runner_phase_ == "ARM" || runner_phase_ == "RUN" || runner_phase_ == "GO_WAIT";  // GO_WAIT (V1.6): not in control yet, but a dead guardian must cancel the take-over
    do_acts(m_->tick(now, runner_.alive(), guardian_ok_running() || !in_control, m_->state == St::SETTLE ? settle_status() : Settle(), runner_phase_ == "REPORTED"));
    av_poll(now);
    if (now - t_g > 0.5) { t_g = now; if (!keytest_) ensure_guardian(); }
    const bool idle_like = m_->state == St::IDLE || m_->state == St::SELECT_WAIT;   // standbys keep warming while the operator selects a dance
    if (!keytest_ && idle_like && !run_active_ && !runner_.alive() && !pending_go_) spawn_standby();  // V1.5.1: model + DDS pre-warm at start-up and after every finished run
    if (now - t_pool > 0.1) {   // V2.5: the other dances' standbys (one after the other, only while IDLE and after the default dance's standby is ready)
      t_pool = now;
      poll_spares(now);
      if (!keytest_ && !standby_disabled_ && site_.standby_max > 1 && idle_like && !run_active_ && !pending_go_ && runner_.alive() && standby_proc_ && runner_phase_ == "STANDBY") spawn_spare();
    }
    if (now - t_state > 0.5) { t_state = now; write_state(); }
    if (!start_reported_) {   // ONE result per start: listening (armed, guardian alive, fresh lowstate) | monitor_only (check mode / --keytest) | failed
      const bool state_ok = last_lowstate_.load() > 0 && now - last_lowstate_.load() < 1.0;
      if (guardian_fatal_ && !keytest_) write_start("failed", "guardian cannot start: " + guardian_why_);
      else if (!identity_fatal_.empty()) write_start("failed", identity_fatal_);
      else if (state_ok && keytest_) write_start("monitor_only", "--keytest: listening only, nothing is armed");
      else if (state_ok && guardian_ok()) {
        if (!armed_) write_start("monitor_only", "check mode: read-only admission only, nothing is armed");
        else write_start("listening", "ready: guardian alive, rt/lowstate fresh; F1+F3 -> dance trigger");
      } else if (now - t_start > 20.0) write_start("failed", std::string(state_ok ? "" : "no rt/lowstate within 20 s (check the robot network / --iface)") + (guardian_ok() ? "" : (state_ok ? "" : "; ") + std::string("guardian not alive: ") + guardian_why_));
    }
  }
  logf("service stopping");
  av_.end_run("service stop");   // music + LED strip first: the hand-back below can take seconds
  if (runner_.alive()) {
    term_child(runner_, "service stop");
    double t_end = mono() + 25;
    while (runner_.alive() && mono() < t_end) { reap(runner_); sleep_s(0.05); }
    if (runner_.alive()) logf("CRITICAL: runner did not exit within 25 s after SIGTERM (guardian still active)");
  }
  stop_pool("service stop");
  for (double t_end = mono() + 3.0; mono() < t_end;) { bool any = false; for (auto& kv : pool_) { reap(kv.second.c); any = any || kv.second.c.alive(); } if (!any) break; sleep_s(0.02); }
  for (auto& kv : pool_) if (kv.second.c.alive()) killpg(kv.second.c.pid, SIGKILL);   // idle standbys only: never held control
  St s = m_->state;
  if (guardian_.alive() && (s == St::IDLE || s == St::SETTLE || s == St::READY || s == St::LOADING)) term_child(guardian_, "service stop");
  tts_.stop(5.0);
  av_.shutdown(3.0);
  write_state();
  fast_exit(0);
}

}  // namespace

int run_service(int argc, char** argv, const Paths& P0) {
  Paths P = P0;
  Args a;
  std::string err;
  if (!a.parse(argc, argv, flags_service(), err)) { fprintf(stderr, "service: %s\n", err.c_str()); return 2; }
  if (!P.select_dance("", err)) { fprintf(stderr, "service: %s\n", err.c_str()); log_set_file(P.logs + "/service.log"); ::mkdir(P.logs.c_str(), 0775); logf("REFUSED TO START: %s", err.c_str());
    write_atomic(P.logs + "/start_" + std::to_string((int)getpid()) + ".json", "{" + jnum("pid", getpid()) + "," + jstr("result", "failed") + "," + jstr("reason", err) + "}\n"); return 2; }
  Site site = Site::from_config(P.cfg);
  Service s(a, P, site);
  return s.run();
}

}  // namespace pm

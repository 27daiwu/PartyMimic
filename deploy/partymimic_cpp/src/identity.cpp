#include "pm/identity.hpp"

#include <dirent.h>
#include <sys/types.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstring>
#include <map>
#include <set>

#include "pm/app.hpp"
#include "pm/policy.hpp"
#include "pm/util.hpp"
#include "pm/version.hpp"

namespace pm {

namespace {
Identity g_id;
bool g_id_set = false;
std::string exe_path() {
  char b[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
  return n > 0 ? std::string(b, (size_t)n) : std::string();
}
}  // namespace

void identity_init(const Paths& p) {
  Identity i;
  i.version = PM_VERSION;
  std::string exe_hex;
  if (!sha256_file(exe_path(), exe_hex)) exe_hex = "unknown-executable";
  const std::string key = exe_hex + ":" + (p.cfg.file_sha256.empty() ? std::string("no-config") : p.cfg.file_sha256);
  i.package_id = sha256_hex(key.data(), key.size()).substr(0, 16);
  i.framework_hash = exe_hex;
  i.deploy_cfg = p.cfg.package.empty() ? "unnamed" : p.cfg.package;
  g_id = i; g_id_set = true;
}
void identity_set_dance(const std::string& name) { g_id.policy_name = name; }
const Identity& self_identity() { return g_id; }
const char* pm_package_id() { return g_id.package_id.c_str(); }
const char* pm_framework_hash() { return g_id.framework_hash.c_str(); }
const char* pm_deploy_cfg() { return g_id.deploy_cfg.c_str(); }
const char* pm_policy_name() { return g_id.policy_name.c_str(); }
std::string identity_line() {
  const Identity& i = self_identity();
  return i.version + " package " + i.package_id + " exe " + i.framework_hash.substr(0, 12) + " config " + i.deploy_cfg + (i.policy_name.empty() ? std::string() : " dance " + i.policy_name);
}

std::string SealReport::summary() const {
  if (ok) return "OK (framework " + std::string(PM_VERSION) + ", config.yaml valid)";
  std::string s = "MISMATCH: ";
  for (size_t i = 0; i < problems.size(); i++) s += (i ? "; " : "") + problems[i];
  return s;
}

SealReport check_seal(const Paths& p, bool include_assets, bool all_dances) {
  SealReport r;
  auto bad = [&](const std::string& m) { r.ok = false; r.problems.push_back(m); };
  if (!g_id_set) bad("identity not initialised");
  if (!p.cfg.ok()) bad("config.yaml INVALID: " + p.cfg.err);
  for (auto& w : p.cfg.warnings) r.warnings.push_back(w);
  {  // files of an OLDER package unpacked over this directory (V1.6 authorize.sh / authz.conf, V1.8 seal files, the pre-V2.3 config/*.conf, per-package generated headers)
    static const char* old[] = {"authorize.sh", "config/authz.conf", "src/authz.cpp", "PACKAGE.SHA256", "PACKAGE_ID.json", "config/site.conf", "config/modes.conf", "include/pm/frozen.hpp",
                                "include/pm/selfcheck_golden.hpp", "assets/policy.onnx", "assets/policy_params.txt", "assets/motion.bin", "assets/fk_chain.txt", "assets/SHA256SUMS", "config/identity.conf"};
    for (const char* f : old) if (file_exists(p.root + "/" + f)) bad(std::string("file ") + f + " belongs to an OLDER package (unpacked over this directory?): use a FRESH directory");
  }
  if (include_assets && p.cfg.ok()) {
    for (auto& d : p.cfg.dances) {
      if (!d.enabled) continue;                                   // a DISABLED dance is never verified or loaded (enable it by editing config.yaml)
      if (!all_dances && d.name != p.dance.name) continue;        // a runner verifies only ITS dance (the service verified all of them at start-up)
      struct { const std::string* path; const std::string* want; const char* what; } fs[] = {{&d.onnx, &d.sha_onnx, "onnx"}, {&d.params, &d.sha_params, "params"}, {&d.motion, &d.sha_motion, "motion"}};
      for (auto& f : fs) {
        std::string got;
        if (!sha256_file(p.root + "/" + *f.path, got)) bad("dance " + d.name + ": " + *f.path + " is missing");
        else if (got != *f.want) bad("dance " + d.name + ": " + *f.path + " sha256 " + got.substr(0, 12) + " != assets/manifest.sha256 " + f.want->substr(0, 12) + " (edited or replaced model file; if the replacement is intended, delete its line in assets/manifest.sha256)");
      }
    }
  }
  std::vector<const DanceCfg*> en;
  if (p.cfg.ok()) for (auto& d : p.cfg.dances) if (d.enabled) en.push_back(&d);
  if (all_dances && include_assets && p.cfg.ok() && r.ok && en.size() > 1) {  // the guardian / release tool hold the robot with ONE parameter set: every ENABLED dance of a config must share the robot-level numbers (checked once, by the service)
    Params ref;
    std::string e;
    if (!Params::load(p.root + "/" + en[0]->params, ref, e)) bad("dance " + en[0]->name + ": " + e);
    else for (size_t k = 1; k < en.size(); k++) {
      Params q;
      if (!Params::load(p.root + "/" + en[k]->params, q, e)) { bad("dance " + en[k]->name + ": " + e); continue; }
      const bool same = q.names == ref.names && q.kp.isApprox(ref.kp, 0) && q.kd.isApprox(ref.kd, 0) && q.pos_lo.isApprox(ref.pos_lo, 0) && q.pos_hi.isApprox(ref.pos_hi, 0) && q.vel_lim.isApprox(ref.vel_lim, 0) &&
                        q.effort_lim.isApprox(ref.effort_lim, 0) && q.vel_known == ref.vel_known;
      if (!same) bad("dance " + en[k]->name + ": kp / kd / limits differ from dance " + en[0]->name + " (the guardian holds the robot with one parameter set: all enabled dances of one config.yaml must share them)");
    }
  }
  return r;
}

// ------------------------------------------------------------------ /proc scan
namespace {
std::string slurp(const std::string& p, size_t cap = 1 << 16) {
  std::string s;
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) return s;
  char b[4096];
  size_t n;
  while ((n = fread(b, 1, sizeof b, f)) > 0 && s.size() < cap) s.append(b, n);
  fclose(f);
  return s;
}
std::vector<std::string> split0(const std::string& s) {
  std::vector<std::string> v;
  size_t p = 0;
  while (p < s.size()) { size_t e = s.find('\0', p); if (e == std::string::npos) e = s.size(); v.push_back(s.substr(p, e - p)); p = e + 1; }
  return v;
}
std::string real_dir(const std::string& p) {
  char b[PATH_MAX];
  return realpath(p.c_str(), b) ? std::string(b) : p;
}
int ppid_of(int pid) {
  std::string st = slurp("/proc/" + std::to_string(pid) + "/stat", 4096);
  size_t rp = st.rfind(')');
  if (rp == std::string::npos) return -1;
  int ppid = -1; char state;
  if (sscanf(st.c_str() + rp + 1, " %c %d", &state, &ppid) != 2) return -1;
  return ppid;
}
bool is_descendant(int pid, int anc) {
  for (int p = pid, guard = 0; p > 1 && guard < 64; guard++) { if (p == anc) return true; p = ppid_of(p); if (p < 0) return false; }
  return false;
}
}  // namespace

std::vector<ProcInfo> scan_procs() {
  std::vector<ProcInfo> out;
  DIR* d = opendir("/proc");
  if (!d) return out;
  const uid_t me = getuid();
  const double now = wall();
  while (dirent* e = readdir(d)) {
    if (!isdigit((unsigned char)e->d_name[0])) continue;
    const int pid = atoi(e->d_name);
    const std::string base = std::string("/proc/") + e->d_name;
    struct stat sb;
    if (stat(base.c_str(), &sb) != 0 || sb.st_uid != me) continue;
    char eb[PATH_MAX];
    ssize_t n = readlink((base + "/exe").c_str(), eb, sizeof eb - 1);
    if (n <= 0) continue;
    std::string exe(eb, (size_t)n);
    bool deleted = false;
    if (exe.size() > 10 && exe.compare(exe.size() - 10, 10, " (deleted)") == 0) { deleted = true; exe.resize(exe.size() - 10); }
    const std::string bn = exe.substr(exe.find_last_of('/') == std::string::npos ? 0 : exe.find_last_of('/') + 1);
    if (bn != "partymimic") continue;
    std::vector<std::string> av = split0(slurp(base + "/cmdline"));
    if (av.size() < 2) continue;
    const std::string& role = av[1];
    if (role != "service" && role != "runner" && role != "guardian" && role != "release") continue;
    ProcInfo p;
    p.pid = pid; p.ppid = ppid_of(pid); p.role = role; p.exe = exe; p.deleted = deleted;
    for (auto& a : av) if (a == "--sim") p.sim = true;
    std::string logs, root;
    for (auto& kv : split0(slurp(base + "/environ", 1 << 20))) {
      if (kv.rfind("PM_LOGS=", 0) == 0) logs = kv.substr(8);
      else if (kv.rfind("PM_ROOT=", 0) == 0) root = kv.substr(8);
    }
    if (logs.empty()) {
      if (root.empty()) { std::string dir = exe.substr(0, exe.find_last_of('/')); root = dir.substr(0, dir.find_last_of('/')); }
      logs = root + "/logs";
    }
    p.logs_dir = real_dir(logs);
    p.age_s = std::max(0.0, now - (double)sb.st_ctime);
    for (size_t i = 1; i < av.size() && i < 8; i++) p.cmd += (i > 1 ? " " : "") + av[i];
    out.push_back(p);
  }
  closedir(d);
  std::sort(out.begin(), out.end(), [](const ProcInfo& a, const ProcInfo& b) { return a.pid < b.pid; });
  return out;
}

std::vector<ProcInfo> conflicting_procs(const std::vector<ProcInfo>& all, int self_pid, bool sim, const std::string& logs_dir) {
  std::vector<ProcInfo> v;
  const std::string mylogs = real_dir(logs_dir);
  for (auto& p : all) {
    if (p.pid == self_pid || is_descendant(p.pid, self_pid)) continue;
    if (p.sim != sim) continue;
    if (sim && p.logs_dir != mylogs) continue;
    v.push_back(p);
  }
  return v;
}

std::string procs_text(const std::vector<ProcInfo>& v) {
  std::string s;
  for (auto& p : v) {
    char b[600];
    snprintf(b, sizeof b, "  pid %d (ppid %d) %s%s age %.0f s%s exe %s%s logs %s | %s\n", p.pid, p.ppid, p.role.c_str(), p.sim ? " [sim]" : "", p.age_s, p.deleted ? " [EXECUTABLE REPLACED ON DISK = older build]" : "", p.exe.c_str(), p.deleted ? " (deleted)" : "", p.logs_dir.c_str(), p.cmd.c_str());
    s += b;
  }
  return s;
}

namespace {
bool alive(int pid) { return kill(pid, 0) == 0 || errno == EPERM; }
bool wait_gone(int pid, double s) { for (double t = mono() + s; mono() < t; sleep_s(0.05)) { if (!alive(pid)) return true; std::string st = slurp("/proc/" + std::to_string(pid) + "/stat", 256); if (st.find(") Z") != std::string::npos) return true; } return !alive(pid); }
}  // namespace

CleanupResult cleanup_stale(const std::vector<ProcInfo>& victims, const std::function<bool()>& lock_held, double term_wait_s) {
  CleanupResult r;
  if (victims.empty()) return r;
  if (lock_held && lock_held()) {
    r.ok = false;
    r.refused = "the exclusive control lock is HELD: a runner may be driving the robot right now. Nothing was touched (never kill while in control; use the remote START x2 / L2+B, then retry)";
    for (auto& p : victims) r.remaining.push_back("pid " + std::to_string(p.pid) + " " + p.role);
    return r;
  }
  auto pass = [&](const std::string& role) {
    for (auto& p : victims) {
      if (p.role != role) continue;
      if (!alive(p.pid)) continue;
      if (lock_held && lock_held()) { r.ok = false; r.refused = "the control lock became held during the clean-up: stopped"; return; }
      kill(p.pid, SIGTERM);
      char b[200];
      snprintf(b, sizeof b, "SIGTERM -> %s pid %d (age %.0f s%s)", p.role.c_str(), p.pid, p.age_s, p.deleted ? ", older build" : "");
      r.actions.push_back(b);
      if (!wait_gone(p.pid, role == "guardian" ? 4.0 : term_wait_s)) {
        if (role != "service" && !(lock_held && lock_held())) {
          kill(p.pid, SIGKILL);
          r.actions.push_back("SIGKILL -> " + p.role + " pid " + std::to_string(p.pid) + " (SIGTERM ignored; control lock free)");
          wait_gone(p.pid, 2.0);
        }
      }
      if (alive(p.pid) && !slurp("/proc/" + std::to_string(p.pid) + "/stat", 256).empty() && slurp("/proc/" + std::to_string(p.pid) + "/stat", 256).find(") Z") == std::string::npos) {
        r.ok = false;
        r.remaining.push_back("pid " + std::to_string(p.pid) + " " + p.role + (role == "service" ? " (a service is never SIGKILLed: stop it by hand)" : ""));
      } else r.actions.push_back("verified gone: " + p.role + " pid " + std::to_string(p.pid));
    }
  };
  pass("service");
  pass("runner");
  pass("guardian");
  pass("release");
  return r;
}

}  // namespace pm

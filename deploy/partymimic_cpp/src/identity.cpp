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

#include "pm/util.hpp"
#include "pm/version.hpp"

namespace pm {

const Identity& self_identity() {
  static const Identity id = [] {
    Identity i;
    i.version = PM_VERSION; i.package_id = PM_PACKAGE_ID; i.framework_hash = PM_FRAMEWORK_HASH; i.deploy_cfg = PM_DEPLOY_CFG; i.policy_name = PM_POLICY_NAME;
    i.sealed = i.package_id != "dev-unsealed";
    return i;
  }();
  return id;
}
std::string identity_line() {
  const Identity& i = self_identity();
  return i.version + " package " + i.package_id + " framework " + i.framework_hash.substr(0, 12) + " deploy " + i.deploy_cfg + " policy " + i.policy_name;
}

std::string SealReport::summary() const {
  if (ok) return std::string("OK (") + (sealed ? "sealed package " : "unsealed development tree, --sim only") + ")";
  std::string s = "MISMATCH: ";
  for (size_t i = 0; i < problems.size(); i++) s += (i ? "; " : "") + problems[i];
  return s;
}

std::string read_site_package_id(const std::string& site_conf) {
  KV kv;
  if (!kv.load(site_conf)) return "";
  return kv.str("package_id", "");
}

namespace {
std::string json_str(const std::string& doc, const std::string& key) {
  size_t k = doc.find("\"" + key + "\"");
  if (k == std::string::npos) return "";
  k = doc.find(':', k);
  if (k == std::string::npos) return "";
  k = doc.find('"', k);
  if (k == std::string::npos) return "";
  size_t e = doc.find('"', k + 1);
  return e == std::string::npos ? "" : doc.substr(k + 1, e - k - 1);
}
bool runtime_critical(const std::string& rel, bool include_assets) {
  static const char* exact[] = {"start.sh", "stop.sh", "ack.sh", "status.sh", "export_logs.sh", "build.sh", "config/modes.conf", "assets/fk_chain.txt", "assets/SHA256SUMS", "include/pm/version.hpp"};
  for (const char* e : exact) if (rel == e) return true;
  return include_assets && (rel == "assets/policy.onnx" || rel == "assets/policy_params.txt" || rel == "assets/motion.bin");
}
}  // namespace

SealReport check_seal(const std::string& root, bool sim, bool include_assets) { return check_seal_as(self_identity(), root, sim, include_assets); }
SealReport check_seal_as(const Identity& me, const std::string& root, bool sim, bool include_assets) {
  SealReport r;
  r.sealed = me.sealed;
  auto bad = [&](const std::string& m) { r.ok = false; r.problems.push_back(m); };
  std::string doc;
  const bool have_file = read_file(root + "/PACKAGE_ID.json", doc);
  if (have_file) r.package_id_file = json_str(doc, "package_id");
  r.package_id_site = read_site_package_id(root + "/config/site.conf");
  if (!me.sealed) {
    if (!sim) bad("this executable is an UNSEALED development build (no package id compiled in): it refuses the real robot; use the executable built from a ./pm package zip");
    // --sim (loopback robot, nothing can move): a development executable next to a sealed package tree (dev/exit_paths.sh PM_ROOT_OVERRIDE) is only a warning
    if (have_file && r.package_id_file != me.package_id) r.warnings.push_back("PACKAGE_ID.json (package " + r.package_id_file + ") does not belong to this unsealed development executable");
    return r;
  }
  if (!have_file) { bad("PACKAGE_ID.json missing (this executable is package " + me.package_id + ")"); return r; }
  if (r.package_id_file != me.package_id) bad("PACKAGE_ID.json is package " + r.package_id_file + " but the executable is package " + me.package_id + " (old/new files mixed in " + root + ")");
  const std::string fv = json_str(doc, "framework_version"), fh = json_str(doc, "framework_hash");
  if (fv != me.version) bad("PACKAGE_ID.json framework_version " + fv + " != executable " + me.version);
  if (fh != me.framework_hash) bad("PACKAGE_ID.json framework_hash " + fh.substr(0, 12) + " != executable " + me.framework_hash.substr(0, 12));
  {  // site.conf may legitimately be tuned on site (oem baseline ...): its content differing from the packaged one is a WARNING, its package_id line is the binding
    const std::string want = json_str(doc, "site_conf_sha256");
    std::string sc;
    if (!want.empty() && read_file(root + "/config/site.conf", sc)) {
      std::string stripped, ln;
      std::istringstream is(sc);
      while (std::getline(is, ln)) if (ln.rfind("package_id", 0) != 0) stripped += ln + "\n";
      if (sha256_hex(stripped.data(), stripped.size()) != want) r.warnings.push_back("config/site.conf was edited after packaging (content differs from the packaged one; package_id line is intact)");
    }
  }
  if (r.package_id_site != me.package_id) bad("config/site.conf package_id '" + (r.package_id_site.empty() ? std::string("<none>") : r.package_id_site) + "' != executable " + me.package_id + " (config from another package)");
  std::string man;
  if (!read_file(root + "/PACKAGE.SHA256", man)) { bad("PACKAGE.SHA256 missing"); return r; }
  std::istringstream in(man);
  std::string line;
  int checked = 0;
  std::set<std::string> seen;
  while (std::getline(in, line)) {
    size_t sp = line.find("  ");
    if (sp != 64) continue;
    const std::string want = line.substr(0, 64), rel = line.substr(sp + 2);
    if (!runtime_critical(rel, include_assets)) continue;
    seen.insert(rel);
    std::string got;
    if (!sha256_file(root + "/" + rel, got)) { bad(rel + " is missing (listed in PACKAGE.SHA256)"); continue; }
    checked++;
    if (got != want) bad(rel + " differs from the package manifest (edited, or another package's file)");
  }
  {  // files of an OLDER package left in the directory (unzip over an existing install keeps them: authorize.sh, config/authz.conf, src/authz.cpp of V1.6 ...): anything in the code / script / config
     // directories that PACKAGE.SHA256 does not list is a mixed install
    std::set<std::string> listed;
    std::istringstream in2(man);
    std::string l2;
    while (std::getline(in2, l2)) if (l2.size() > 66 && l2.compare(64, 2, "  ") == 0) listed.insert(l2.substr(66));
    for (const char* dir : {"", "src", "config", "include", "include/pm"}) {
      const std::string d = root + (*dir ? "/" : "") + dir;
      if (DIR* dp = opendir(d.c_str())) {
        while (dirent* e = readdir(dp)) {
          const std::string n = e->d_name, rel = std::string(dir) + (*dir ? "/" : "") + n;
          if (n[0] == '.' || e->d_type == DT_DIR) continue;
          if (*dir == 0 && n.size() > 3 && n.compare(n.size() - 3, 3, ".sh") != 0) continue;  // top level: scripts only (README, CMakeLists, logs, build.* are not code of the package)
          if (*dir == 0 && n.size() <= 3) continue;
          if (rel == "config/site.conf" || listed.count(rel)) continue;
          if (std::string(dir) == "include" && n != "gamepad.hpp") continue;
          bad("file " + rel + " is not part of this package (left over from an OLDER package unpacked over this directory?)");
        }
        closedir(dp);
      }
    }
  }
  for (const char* must : {"start.sh", "stop.sh", "config/modes.conf", "include/pm/version.hpp"})
    if (!seen.count(must)) bad(std::string(must) + " is not listed in PACKAGE.SHA256");
  if (checked == 0) bad("PACKAGE.SHA256 lists no runtime file");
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

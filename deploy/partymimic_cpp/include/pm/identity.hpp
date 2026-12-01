// Identity of THIS installation and the framework-process scan. No DDS, no robot access: safe to call before anything else exists.
//
// V2.3 (fixed deployment template): there is ONE framework (version string PM_VERSION) and ONE editable config.yaml. The identity of a process is derived at start-up:
//   package_id = first 16 hex of sha256( sha256(executable) + ":" + sha256(config.yaml) )
// service / runner / guardian / release hand it to each other (--expect-id) and refuse to run when they disagree, i.e. when the executable was replaced or config.yaml was edited AFTER the
// service started (stop + start the service to apply a new config). Assets are verified against the sha256 values recorded in config.yaml (per dance), not against constants compiled in.
// WHY (field log, V1.8 ROOT_CAUSE.md): an old service/guardian/standby-runner stayed alive after new files were unpacked over the same directory; two frameworks then shared the fixed
// runtime files (runner_status.json / TRIGGER / GO / guardian.alive / control lock) and the same remote controller. The process scan / cleanup below is unchanged.
#pragma once
#include <functional>
#include <string>
#include <vector>

namespace pm {

struct Paths;
struct Identity { std::string version, package_id, framework_hash /*sha256 of the executable*/, deploy_cfg /*config.yaml `package`*/, policy_name /*selected dance*/; bool sealed = true; };
void identity_init(const Paths& p);   // computed once per process, right after Paths::resolve()
void identity_set_dance(const std::string& name);
const Identity& self_identity();
std::string identity_line();          // "V2.3.0 package <id> exe <hash12> config <label> dance <name>"
// macros keep the (many) call sites readable: they are plain runtime strings now
const char* pm_package_id();
const char* pm_framework_hash();
const char* pm_deploy_cfg();
const char* pm_policy_name();
#define PM_PACKAGE_ID (::pm::pm_package_id())
#define PM_FRAMEWORK_HASH (::pm::pm_framework_hash())
#define PM_DEPLOY_CFG (::pm::pm_deploy_cfg())
#define PM_POLICY_NAME (::pm::pm_policy_name())

struct SealReport {
  bool ok = true;
  std::vector<std::string> problems;  // every disagreement, human readable
  std::vector<std::string> warnings;
  std::string summary() const;        // "OK ..." | "MISMATCH: a; b; ..."
};
// Installation check: config.yaml valid and for this framework version, no file of an OLDER package left in the directory (authorize.sh, config/*.conf, PACKAGE.SHA256 ...),
// and, when include_assets, every dance's model files present with the sha256 recorded in config.yaml.
SealReport check_seal(const Paths& p, bool include_assets, bool all_dances = true);  // all_dances=false: only the selected dance's files are hashed (a runner verifies its own dance; the service verified all enabled dances at start-up)

// ---- process scan (/proc)
struct ProcInfo {
  int pid = 0, ppid = 0;
  std::string role;       // service | runner | guardian | release
  std::string exe;        // resolved executable path ("" unknown)
  std::string logs_dir;   // PM_LOGS of the process (else <exe dir>/../logs)
  bool deleted = false;   // the executable file was replaced/removed after the process started
  bool sim = false;
  double age_s = 0;
  std::string cmd;        // short command line
};
std::vector<ProcInfo> scan_procs();  // every partymimic service|runner|guardian|release process of this user (the caller filters)
// the processes that conflict with a service of (sim, logs_dir): real target = every non-sim one (shared robot, shared /tmp locks); sim = the --sim ones with the same logs dir. self_pid and its
// whole descendant tree are never reported.
std::vector<ProcInfo> conflicting_procs(const std::vector<ProcInfo>& all, int self_pid, bool sim, const std::string& logs_dir);
std::string procs_text(const std::vector<ProcInfo>& v);

struct CleanupResult { bool ok = true; std::vector<std::string> actions, remaining; std::string refused; };
// Cautious, verifiable clean-up of OUR stale processes: never while the control lock is held (a runner may be in control: nothing is touched, refused is set); services first (SIGTERM, wait; never
// SIGKILL a service), then runners, then guardians (SIGTERM, wait, SIGKILL only when the lock is free and SIGTERM did not work); every kill is verified by re-scanning /proc.
CleanupResult cleanup_stale(const std::vector<ProcInfo>& victims, const std::function<bool()>& lock_held, double term_wait_s = 10.0);

}  // namespace pm

// V1.8 package identity, seal check and framework-process scan. No DDS, no robot access: safe to call before anything else exists.
//
// WHY (field log logs.zip, ROOT_CAUSE.md): an old V1.6 service/guardian/standby-runner stayed alive after the V1.6.1 files were unpacked over the same directory. Two frameworks then shared the
// same fixed files (runner_status.json / TRIGGER / GO / guardian.alive / control lock) and the same remote controller.
// RULES:
//   * the executable carries ONE package id (version.hpp, written at packaging time). The package carries PACKAGE_ID.json (identity) + PACKAGE.SHA256 (every shipped file except config/site.conf), site.conf
//     carries `package_id <id>`. service / runner / guardian / release refuse to start (rc 2, exact reason in the log) if any of these disagree, or if the process that started them (--expect-id) is another build.
//   * an unsealed development build (package id "dev-unsealed") only runs with --sim.
//   * only processes of this program (executable name `partymimic`, sub-command service|runner|guardian|release, same user) are ever looked at; stale ones are cleaned up cautiously (see cleanup_stale).
#pragma once
#include <functional>
#include <string>
#include <vector>

namespace pm {

struct Identity { std::string version, package_id, framework_hash, deploy_cfg, policy_name; bool sealed = false; };
const Identity& self_identity();  // compiled in
std::string identity_line();      // one line for logs: "V1.8.0 package <id> framework <hash12> deploy <cfg> policy <name>"

struct SealReport {
  bool ok = true;
  bool sealed = false;                // false = development tree (no package id compiled in)
  std::string package_id_file;        // PACKAGE_ID.json "package_id" ("" = no file)
  std::string package_id_site;        // site.conf "package_id" ("" = none)
  std::vector<std::string> problems;  // every disagreement, human readable
  std::vector<std::string> warnings;  // non-fatal (site.conf edited after packaging, unsealed tree in --sim next to a sealed package)
  std::string summary() const;        // "OK ..." | "MISMATCH: a; b; ..."
};
// Cross-check of the executable's compiled-in identity against the files in `root` (+ the assets when include_assets).
// sim=true allows the unsealed development build. runtime files verified against PACKAGE.SHA256: scripts, config/modes.conf, fk_chain/SHA256SUMS, include/pm/version.hpp, PACKAGE_ID.json (+ assets).
SealReport check_seal(const std::string& root, bool sim, bool include_assets);
SealReport check_seal_as(const Identity& me, const std::string& root, bool sim, bool include_assets);  // same with an explicit compiled-in identity (selfcheck 7m, tests)
std::string read_site_package_id(const std::string& site_conf);  // helper (tests)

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

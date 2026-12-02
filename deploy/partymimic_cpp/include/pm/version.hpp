// Program identity (recorded in manifest.json / run_report.json of every run). ONE fixed framework: dances, key bindings, model paths and runtime parameters live in config.yaml
// (see pm/config.hpp); the per-process package id (executable + config.yaml hash) is computed at start-up (pm/identity.hpp), nothing is generated per package any more.
#pragma once
namespace pm {
constexpr const char* PM_VERSION = "V2.6.1";
constexpr const char* PM_LOG_SCHEMA = "pm-run-log-5";  // 5: V2.6 compact layout (trace_compact.csv, fault_snapshot.json, merged events stream; manifest log_mode) --   // 4: + trace columns trk_ref_rms trk_cmd_rms grav_err sat_n tau_ratio_max tau_cmd_ratio_max (derived on the writer thread, appended). 3: + trace columns dance_frame / dance_t / seg (appended: older readers keep working), log_stats_ver 2
constexpr const char* PM_BUILD_STAMP = __DATE__ " " __TIME__;
}  // namespace pm

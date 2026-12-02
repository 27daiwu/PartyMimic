// config.yaml: THE single configuration of the fixed deployment template (dances + key bindings + model paths + runtime parameters + test modes).
//
//   framework: V2.5.0              must equal the version of this executable
//   package: my_package            free label, recorded in the logs
//   keys:
//     prepare: F1+F3               enters dance selection (SELECT_WAIT): nothing is loaded or armed; the next dance chord starts that dance
//   dances:                        the FIRST ENABLED entry is the default dance (pre-warmed standby runner first)
//     - name: shuo_ai_ni
//       trigger: L1+A              chord that STARTS this dance (only accepted after `prepare`): load + real-time admission + announcement + take-over
//       enabled: true              (default true) false = shipped but not usable: no trigger is active, not warmed, files not verified (enable by editing this line)
//       experimental: false        (default false) informational label shown in the chord table / logs
//       run_s: 7.1                 dance window in seconds (motion length rounded up to 0.1 s; <= runtime.max_run_s)
//       onnx: assets/shuo_ai_ni/policy.onnx
//       params: assets/shuo_ai_ni/policy_params.txt
//       motion: assets/shuo_ai_ni/motion.bin
//       (model hashes: assets/manifest.sha256, internal, verified at service start and at every load; `sha256: {onnx, params, motion}` is still accepted as an explicit override)
//       audio:                     (optional) per-dance music: music: true|false, pcm: <file in audio/>, offset_s: <sync offset>, volume: 0..100
//   audio:                         (optional, top level) light: true|false, idle_color: [R, G, B] (LED strip pink while dancing, idle colour afterwards)
//   modes: [...]                   test modes (check / hold / exit / clip2 / clip4 / dance); `run_s: dance` = the dance's own window
//   runtime: {...}                 the former config/site.conf keys (same names, same range checks)
//
// FIXED, not configurable (protections): START double-click = hand back to WalkRun, L2+B = emergency PASSIVE, the e-stop file, guard / guardian / stability exit.
// Strict: unknown top-level keys, unknown dance keys, a bad sha256, a missing / escaping path, an invalid or ambiguous key binding all make the whole file INVALID (err != "").
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "pm/util.hpp"

namespace pm {

struct ModeSpec {
  std::string name, ref_mode, desc;
  double run_s = 3.0;       // seconds; 0 = "the dance's own window" (config value `dance`)
  bool dance_window = false;
  bool validated = false;   // menu hint only: field evidence exists. It is never a start condition
  bool check_only = false;  // F1+F3 checks only, never armed
};

// V2.6.1 audio / light (config.yaml `audio:` block of a dance + the top-level `audio:` block). A malformed audio value is NEVER fatal: it is reported in Config::warnings and the dance runs without music.
struct DanceAudio {
  bool music = false;           // true = play audio/<pcm> from the dance start
  std::string pcm;              // file name inside audio/ (16 kHz mono signed 16-bit little-endian raw PCM; a .wav of that format is accepted too). Default <dance>.pcm
  double offset_s = 0.0;        // music start = dance start + offset_s  (> 0 later, < 0 earlier; early starts need runtime.lead_in_s >= |offset_s|)
  int volume = 60;              // 0..100 (default 60): software gain applied to the PCM samples (the device volume / the spoken phrases are never touched)
};
struct AudioGlobal {
  bool light = true;            // LED strip: pink RGB(255,105,180) while a dance runs, idle colour afterwards
  int idle_rgb[3] = {0, 0, 255};  // restored after the dance (normal end, operator exit, any abnormal end)
  double light_refresh_s = 1.0; // the dance colour is sent again this often for the whole dance (0.2 .. 10 s)
  double chunk_s = 0.5;         // PlayStream chunk length in seconds of audio
  double lead_s = 2.0;          // how far ahead of real time the PCM is pushed to the audio service (bounds what keeps playing if this process dies)
};
inline constexpr int DANCE_RGB[3] = {255, 105, 180};   // fixed: the strip colour while dancing

struct DanceCfg {
  std::string name, onnx, params, motion;        // paths relative to the package root (under assets/)
  std::string sha_onnx, sha_params, sha_motion;  // 64 hex
  std::string trigger_text;                      // "L1+A"
  uint16_t trigger_keys = 0;
  bool enabled = true, experimental = false;
  double run_s = 0;
  DanceAudio audio;                              // V2.6.1
};

struct Config {
  std::string path, file_sha256, framework, package;
  std::string prepare_text = "F1+F3";
  uint16_t prepare_keys = 0;
  std::vector<DanceCfg> dances;
  std::vector<ModeSpec> modes;
  AudioGlobal audio;                  // V2.6.1: top-level `audio:` block (light + streaming parameters)
  KV runtime;                         // former site.conf keys: "key v1 v2 ..."
  std::string err;                    // non-empty = INVALID (every consumer refuses)
  std::vector<std::string> warnings;

  bool ok() const { return err.empty(); }
  const DanceCfg* find(const std::string& name) const;
  const DanceCfg* first_enabled() const;
  int n_enabled() const;
  const ModeSpec* mode(const std::string& name) const;
  static Config load(const std::string& path, const std::string& root = "");   // fills the model hashes from assets/manifest.sha256 (internal list, completed automatically)
  static Config parse(const std::string& text, const std::string& path_label);   // tests
};

// "F1+F3" -> key bits (names as keys_text(): R1 L1 START SELECT R2 L2 F1 F3 A B X Y UP RIGHT DOWN LEFT). false + err on any unknown name / duplicate.
bool parse_chord(const std::string& text, uint16_t& bits, std::string& err);

}  // namespace pm

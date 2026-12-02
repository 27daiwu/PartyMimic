// Non-blocking voice announcements through the G1 audio service (same AudioClient / TtsMaker / SetVolume usage as wbc_nx/remote_start).
// Runs only in the service process. Speaking happens ONLY in the TTS worker thread: a control / DDS / guardian path never waits for it (say() = a mutex-protected push, microseconds).
//
// V2.5: exactly SIX phrases are ever spoken (whitelist). Everything else (results, failures, version / residue messages, recovery status ...) goes to the logs only, with the detailed reason.
//   1 程序启动成功               service started OK
//   2 检查中                     a load chord (any dance) started the real-time check
//   3 舞蹈准备就绪               the check passed: READY (held until the go chord)
//   4 开始舞蹈，请保持安全距离   the go chord was accepted; spoken BEFORE the take-over (the runner waits for the announcement + runtime.announce_wait_s)
//   5 急停                       START x2 detected (behaviour unchanged: hand back to WalkRun)
//   6 阻尼模式                   L2+B detected during control (behaviour unchanged: emergency PASSIVE / damping)
// Queue rules: bounded (<= 2 entries); a phrase identical to one queued or spoken within the last dedupe_s (3 s) is dropped; the two emergency phrases (5, 6) go to the FRONT and purge
// every queued normal phrase (an emergency never waits behind a normal one); newer normal phrases push out the oldest normal one (no pile-up).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace pm {

inline constexpr const char* PH_STARTED = "程序启动成功";
inline constexpr const char* PH_CHECKING = "检查中";
inline constexpr const char* PH_READY = "舞蹈准备就绪";
inline constexpr const char* PH_GO = "开始舞蹈，请保持安全距离";
inline constexpr const char* PH_START2 = "急停";
inline constexpr const char* PH_DAMP = "阻尼模式";

inline const std::vector<std::string>& tts_phrases() {
  static const std::vector<std::string> p = {PH_STARTED, PH_CHECKING, PH_READY, PH_GO, PH_START2, PH_DAMP};
  return p;
}
inline bool tts_known(const std::string& s) { for (auto& p : tts_phrases()) if (p == s) return true; return false; }
inline bool tts_emergency(const std::string& s) { return s == PH_START2 || s == PH_DAMP; }

// V1.6: what is known about one announcement. The G1 audio service has NO playback-finished callback (TtsMaker returns when the request is accepted; the SDK example sleeps 5 s afterwards):
//   finished = TtsMaker returned (rpc_done) + estimated speaking time. `est_done` is that conservative instant (mono()); the caller additionally applies its own hard upper bound (announce_max_s).
struct SayStatus {
  bool known = false;      // false: never queued (TTS not started / not a whitelisted phrase) -> nothing to wait for
  bool dropped = false;    // pushed out of the bounded queue by newer announcements / purged by an emergency phrase
  bool deduped = false;    // identical phrase queued or spoken within dedupe_s: not spoken again (the ticket is the earlier announcement's)
  bool rpc_done = false;   // the TtsMaker RPC returned (or was skipped: audio unavailable)
  bool audio = false;      // a real audio client handled it
  int rc = 0;              // TtsMaker return code (0 = accepted)
  double t_say = 0, t_rpc_start = 0, t_rpc_end = 0, est_play_s = 0, est_done = 0;
};
inline int tts_char_count(const std::string& s) { int n = 0; for (unsigned char c : s) n += (c & 0xC0) != 0x80; return n; }

class Tts {
 public:
  Tts();
  ~Tts();
  // Needs an initialised unitree ChannelFactory. enabled=false -> text is only logged.
  void start(bool enabled, int volume, double est_s_per_char = 0.30);
  // Test / selfcheck: the worker speaks through `speaker` (returns the rc) instead of the audio service; no DDS needed.
  void start_with(std::function<int(const std::string&)> speaker, double est_s_per_char = 0.30);
  void set_dedupe_s(double s);                 // default 3.0
  // returns immediately; the id feeds status() (0 = not queued: TTS not started or not a whitelisted phrase). force = skip the de-duplication window (the GO announcement: the take-over
  // waits for THIS announcement, so it must really be spoken even if the same phrase was spoken < 3 s ago)
  uint64_t say(const std::string& text, bool force = false);
  SayStatus status(uint64_t id) const;
  size_t queued_now() const;
  // V2.6.1 (dance music): called in the TTS worker thread right before an EMERGENCY phrase (急停 / 阻尼模式) is handed to the audio service - the music is stopped first (bounded wait in the hook).
  void set_pre_speak(std::function<void(const std::string&)> fn);
  // an announcement is queued, in its RPC, or estimated to be still speaking (used to LOG an overlap with the music start; never delays anything)
  bool busy() const;
  void stop(double drain_s = 4.0);    // waits (bounded) for pending announcements, then joins the worker
 struct Impl;  // (public only so the worker loop in tts.cpp can name it; the layout is private to tts.cpp)
 private:
  Impl* impl_;
};

}  // namespace pm

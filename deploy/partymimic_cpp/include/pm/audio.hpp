// Dance music + LED strip through the G1 audio service (Unitree SDK2 g1::AudioClient: PlayStream / PlayStop / LedControl - the same client family as the voice announcements in pm/tts.hpp).
// Runs ONLY in the service process (never in the runner / guardian): the control loop of the runner can neither wait for nor be disturbed by anything in this file.
//
//   threads : a STREAM worker (owns an AudioClient, sends PlayStream chunks) and a CONTROL worker (owns another AudioClient: PlayStop, LedControl, PCM cache reads, the run deadline). The public methods
//             only take a mutex, change a flag and notify (microseconds): they never wait for an RPC (the single exception is end_run(.., wait_music_s > 0), used by the voice worker only).
//             PlayStop / LedControl therefore never queue behind a PlayStream RPC.
//   music   : config.yaml dances[].audio {music, pcm, offset_s, volume}; the PCM file lives in audio/ of the package. Every enabled music file is read, validated, gain-scaled and CACHED in memory at
//             service start (re-checked when a dance chord is pressed), so nothing is read from disk at the dance start. Format: 16 kHz mono signed 16-bit little-endian.
//   sync    : the runner writes <run>/dance_t0.json once, right after the take-over and before its tick loop: {t_dance0_mono = predicted instant of dance frame 0 (after the lead-in)}. mono() is the
//             system-wide CLOCK_MONOTONIC, so the stream worker issues the FIRST PlayStream call at t_dance0 + offset_s (an offset < 0 starts earlier, bounded by what is left of the lead-in).
//   stream  : chunks of stream_chunk_s seconds, never more than stream_lead_s seconds ahead of real time: when this process dies at most stream_lead_s seconds keep playing; PlayStop ends it at once.
//   light   : pink RGB(255,105,180) from the take-over until the end of the run, RE-ASSERTED every light_refresh_s (default 1 s) so that nothing on the robot (voice service, LED state machine) can switch it off
//             in the middle of a dance; then the configured idle colour (a marker file lets the next service start restore it after a crash).
//   end     : normal end, operator exit (START x2), emergency (L2+B), runner crash, service stop and a hard deadline (runner fail-safe + 3 s) ALL end the run: PlayStop + idle colour.
//   faults  : a missing / invalid file, a failing RPC, an unreachable audio service are LOGGED (service.log + events) and never reach the dance.
//   repeats : one run (token = run directory) starts at most once; a begin for a token already seen is ignored; a begin while another run is still active ends that run first.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pm/config.hpp"

namespace pm {

inline constexpr const char* AUDIO_APP_NAME = "partymimic";
inline constexpr int PCM_RATE = 16000;
inline constexpr int PCM_BYTES_PER_S = PCM_RATE * 2;   // mono, 16-bit

// ---- PCM files ---------------------------------------------------------------------------------
// Loads a raw s16le 16 kHz mono PCM file (.pcm) or a .wav of exactly that format, applies the gain (volume 0..100 -> x volume/100). false + err on any problem (missing, empty, wrong format, too big).
bool load_pcm_file(const std::string& path, int volume, std::vector<uint8_t>& out, std::string& err);
// extracts the data chunk of a 16 kHz mono 16-bit PCM wav held in memory
bool wav_to_pcm(const std::vector<uint8_t>& wav, std::vector<uint8_t>& pcm, std::string& err);

// ---- backend (the real one wraps unitree::robot::g1::AudioClient; the tests inject a fake) -------------------------
class AudioBackend {
 public:
  virtual ~AudioBackend() {}
  virtual bool init(std::string& err) = 0;                                          // false = the audio service is unreachable (everything is then log-only)
  virtual int led(uint8_t r, uint8_t g, uint8_t b) = 0;                             // 0 = ok
  virtual int play(const std::string& app, const std::string& stream, const uint8_t* pcm, size_t n) = 0;
  virtual int stop(const std::string& app) = 0;
};
using BackendFactory = std::function<std::unique_ptr<AudioBackend>()>;               // called once by each worker thread
std::unique_ptr<AudioBackend> make_sdk_backend(double timeout_s = 3.0);              // needs an initialised unitree ChannelFactory

struct AudioOptions {
  bool enabled = false;                       // false: inert (no thread, no RPC)
  std::string audio_dir, logs_dir;            // <root>/audio, <root>/logs (marker file logs/audio_light.active)
  AudioGlobal g;
  std::vector<std::pair<std::string, DanceAudio>> dances;   // dances of config.yaml with their audio block (enabled ones)
  std::function<void(const std::string& kind, const std::string& json_fields)> event;   // structured event sink (service: service_events.jsonl + the run's events.jsonl)
  std::function<bool()> tts_busy;             // optional: an announcement is queued / being spoken (the overlap with the music start is only logged)
  double deadline_margin_s = 3.0;
};

struct RunSchedule {
  std::string token;      // run directory: identifies the run (duplicate suppression)
  std::string dance;
  double t_take = 0, t_dance0 = 0;   // mono(): take-over, predicted dance frame 0
  double failsafe_s = 0;  // the runner's own hard limit after t_take (0 = unknown: no deadline)
};

struct AudioStats {      // tests / logs
  int begins = 0, duplicates = 0, music_starts = 0, music_stops = 0, chunks_sent = 0, rpc_failures = 0, underruns = 0, led_calls = 0, led_failures = 0, tts_overlaps = 0, light_refreshes = 0;
  double target_mono = 0, first_call_mono = 0, first_done_mono = 0, sent_s = 0;
  bool backend_ready = false;
};

class Audio {
 public:
  Audio();
  ~Audio();
  // Inert when !o.enabled. factory == nullptr: the SDK backend (needs the unitree ChannelFactory), created inside each worker thread.
  void start(const AudioOptions& o, BackendFactory factory = nullptr);
  void prepare_all();                          // read + cache the PCM of every music dance (asynchronous)
  void prepare(const std::string& dance);      // re-check one dance: the file changed on disk -> reloaded (asynchronous)
  void recover_light();                        // marker of a previous crashed run -> idle colour (asynchronous)
  void begin_run(const RunSchedule& s);        // light on at once, music at t_dance0 + offset (asynchronous, never blocks)
  // Ends the run: PlayStop + idle colour (asynchronous, idempotent). wait_music_s > 0: the CALLER waits up to that long until the music is stopped (voice worker, before an emergency phrase).
  void end_run(const std::string& why, double wait_music_s = 0);
  bool run_active() const;
  bool music_active() const;
  void shutdown(double wait_s = 2.0);          // end the run, wait (bounded) for the RPCs, end the workers (detached when stuck in an RPC)
  AudioStats stats() const;
  struct Impl;
 private:
  Impl* impl_;
};

}  // namespace pm

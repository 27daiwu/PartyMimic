#include "pm/audio.hpp"

#include <unitree/robot/g1/audio/g1_audio_client.hpp>

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "pm/util.hpp"

namespace pm {

// ======================================================================================== PCM files
namespace {
constexpr size_t PCM_MAX_BYTES = 64u << 20;   // 64 MB = 33 min of 16 kHz mono 16-bit
constexpr size_t PCM_MIN_BYTES = PCM_BYTES_PER_S / 10;
uint32_t rd32(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
uint16_t rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
bool ends_with(const std::string& s, const char* e) { const size_t n = strlen(e); if (s.size() < n) return false; std::string t = s.substr(s.size() - n); for (auto& c : t) c = (char)tolower((unsigned char)c); return t == e; }
std::chrono::steady_clock::time_point tp(double t) { return std::chrono::steady_clock::time_point(std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(t))); }
}  // namespace

bool wav_to_pcm(const std::vector<uint8_t>& w, std::vector<uint8_t>& pcm, std::string& err) {
  if (w.size() < 44 || memcmp(w.data(), "RIFF", 4) != 0 || memcmp(w.data() + 8, "WAVE", 4) != 0) { err = "not a RIFF/WAVE file"; return false; }
  size_t p = 12;
  bool have_fmt = false;
  while (p + 8 <= w.size()) {
    const uint32_t sz = rd32(&w[p + 4]);
    if (memcmp(&w[p], "fmt ", 4) == 0 && p + 8 + 16 <= w.size()) {
      const uint16_t fmt = rd16(&w[p + 8]), ch = rd16(&w[p + 10]), bits = rd16(&w[p + 22]);
      const uint32_t rate = rd32(&w[p + 12]);
      if (fmt != 1 || ch != 1 || rate != (uint32_t)PCM_RATE || bits != 16) { err = "wav must be PCM 16 kHz mono 16-bit (this file: format " + std::to_string(fmt) + ", " + std::to_string(ch) + " ch, " + std::to_string(rate) + " Hz, " + std::to_string(bits) + " bit)"; return false; }
      have_fmt = true;
    } else if (memcmp(&w[p], "data", 4) == 0) {
      if (!have_fmt) { err = "wav: data chunk before fmt chunk"; return false; }
      size_t n = sz;
      if (n == 0 || n == 0xFFFFFFFFu || p + 8 + n > w.size()) n = w.size() - (p + 8);   // streamed / truncated header: take what is there
      pcm.assign(w.begin() + (long)(p + 8), w.begin() + (long)(p + 8 + n));
      return true;
    }
    p += 8 + (size_t)sz + (sz & 1);
  }
  err = "wav: no data chunk";
  return false;
}

bool load_pcm_file(const std::string& path, int volume, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  struct stat sb;
  if (::stat(path.c_str(), &sb) != 0) { err = "file not found: " + path; return false; }
  if (!S_ISREG(sb.st_mode)) { err = "not a regular file: " + path; return false; }
  if ((size_t)sb.st_size > PCM_MAX_BYTES + 4096) { err = "file too large (" + std::to_string((long long)sb.st_size) + " bytes, limit 64 MB)"; return false; }
  std::ifstream f(path, std::ios::binary);
  if (!f) { err = "cannot open " + path; return false; }
  std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (ends_with(path, ".wav")) { if (!wav_to_pcm(raw, out, err)) return false; }
  else if (ends_with(path, ".pcm")) out = std::move(raw);
  else { err = "unsupported extension (use .pcm or .wav)"; return false; }
  if (out.size() & 1) out.pop_back();
  if (out.size() < PCM_MIN_BYTES) { err = "audio shorter than 0.1 s"; return false; }
  if (out.size() > PCM_MAX_BYTES) { err = "audio longer than 33 min"; return false; }
  if (volume < 100) {   // software gain on the samples: the device volume (and with it every voice announcement) is never touched
    const int g = std::max(0, volume);
    for (size_t i = 0; i + 1 < out.size(); i += 2) {
      int16_t v = (int16_t)(out[i] | (out[i + 1] << 8));
      const int x = (int)((v * g + (v >= 0 ? 50 : -50)) / 100);
      out[i] = (uint8_t)(x & 0xFF); out[i + 1] = (uint8_t)((x >> 8) & 0xFF);
    }
  }
  return true;
}

// ======================================================================================== SDK backend
namespace {
class SdkBackend : public AudioBackend {
 public:
  explicit SdkBackend(double timeout_s) : timeout_(timeout_s) {}
  ~SdkBackend() override { (void)c_.release(); }   // DDS lifecycle rule (see pm/link.hpp, pm/tts.cpp): no DDS entity of this process is ever destroyed
  bool init(std::string& err) override {
    try {
      c_.reset(new unitree::robot::g1::AudioClient());
      c_->SetTimeout((float)timeout_);
      c_->Init();
      return true;
    } catch (const std::exception& e) { err = e.what(); (void)c_.release(); return false; }
  }
  int led(uint8_t r, uint8_t g, uint8_t b) override { return c_ ? c_->LedControl(r, g, b) : -1; }
  int play(const std::string& app, const std::string& stream, const uint8_t* pcm, size_t n) override {
    if (!c_) return -1;
    return c_->PlayStream(app, stream, std::vector<uint8_t>(pcm, pcm + n));
  }
  int stop(const std::string& app) override { return c_ ? c_->PlayStop(app) : -1; }
 private:
  std::unique_ptr<unitree::robot::g1::AudioClient> c_;
  double timeout_;
};
}  // namespace
std::unique_ptr<AudioBackend> make_sdk_backend(double timeout_s) { return std::unique_ptr<AudioBackend>(new SdkBackend(timeout_s)); }

// ======================================================================================== Audio
using PcmPtr = std::shared_ptr<const std::vector<uint8_t>>;

struct Audio::Impl {
  struct Entry { std::string path, sha, err; long long mtime_ns = 0, size = 0; int volume = -1; PcmPtr data; double seconds = 0, load_ms = 0; };
  struct Cmd { enum K { PREP_ALL, PREP, BEGIN, END, RECOVER, SHUTDOWN } k; std::string s; RunSchedule sch; double wait_stamp = 0; };
  struct Job { uint64_t gen = 0; PcmPtr data; double start_at = 0, target = 0; std::string dance, token, stream_id; };

  AudioOptions o;
  BackendFactory factory;
  std::mutex m;
  std::condition_variable cv_ctl, cv_str, cv_done;
  std::deque<Cmd> q;
  std::map<std::string, Entry> cache;
  std::map<std::string, DanceAudio> cfg;
  std::deque<std::string> seen;                    // recent run tokens (duplicate suppression)
  bool started = false, stopping = false;
  std::thread ctl, str;
  // run state (m)
  bool run_active = false, light_on = false;
  std::string token, dance;
  double deadline = 0;                              // mono(); 0 = none
  std::atomic<bool> music_flag{false};
  uint64_t gen = 0;                                 // incremented by every begin / end: a stream job of an older generation is cancelled
  bool has_job = false, cmd_inflight = false;
  double next_refresh = 0;                          // mono(): next re-assertion of the dance colour while the light is on (m)
  Job job;
  bool str_in_rpc = false, str_sent_any = false;    // stream worker state (m)
  uint64_t chunk_calls = 0;                         // total chunk RPCs completed (m): a chunk that lands after a stop makes the stop repeat
  AudioStats st;
  bool backend_ok_ctl = false, backend_ok_str = false;
  double last_init_ctl = -100, last_init_str = -100;
  std::mutex evm;

  // ---- logging
  void emit(const std::string& kind, const std::string& fields, const std::string& run_token) {
    char b[160];
    snprintf(b, sizeof b, "{\"t_mono\":%.6f,\"wall\":%.4f,\"kind\":\"%s\",\"src\":\"audio\"", mono(), wall(), kind.c_str());
    const std::string line = b + (fields.empty() ? std::string() : "," + fields) + "}\n";
    logf("[audio] %s %s", kind.c_str(), fields.c_str());
    std::lock_guard<std::mutex> lk(evm);
    std::vector<std::string> files;
    if (!o.logs_dir.empty()) files.push_back(o.logs_dir + "/audio_events.jsonl");
    if (!run_token.empty()) files.push_back(run_token + "/audio.jsonl");
    for (auto& f : files) { FILE* fp = fopen(f.c_str(), "a"); if (fp) { fputs(line.c_str(), fp); fclose(fp); } }
    if (o.event) o.event(kind, fields);
  }
  std::string marker() const { return o.logs_dir + "/audio_light.active"; }

  // ---- PCM cache: read / validate / scale ONCE (control worker); the stream worker only reads the shared pointer
  void prepare_one(const std::string& dance_name) {
    auto it = cfg.find(dance_name);
    if (it == cfg.end() || !it->second.music) return;
    const DanceAudio& a = it->second;
    const std::string path = o.audio_dir + "/" + a.pcm;
    struct stat sb;
    Entry e;
    e.path = path; e.volume = a.volume;
    if (::stat(path.c_str(), &sb) == 0) { e.mtime_ns = (long long)sb.st_mtim.tv_sec * 1000000000LL + sb.st_mtim.tv_nsec; e.size = (long long)sb.st_size; }
    {
      std::lock_guard<std::mutex> lk(m);
      auto c = cache.find(dance_name);
      if (c != cache.end() && c->second.path == path && c->second.volume == a.volume && c->second.mtime_ns == e.mtime_ns && c->second.size == e.size && e.size > 0 && c->second.data) return;   // unchanged: cached
    }
    const double t0 = mono();
    std::vector<uint8_t> pcm;
    if (!load_pcm_file(path, a.volume, pcm, e.err)) {
      e.load_ms = (mono() - t0) * 1e3;
      { std::lock_guard<std::mutex> lk(m); cache[dance_name] = e; }
      emit("audio_cache_error", jstr_("dance", dance_name) + "," + jstr_("file", a.pcm) + "," + jstr_("why", e.err), "");
      return;
    }
    e.load_ms = (mono() - t0) * 1e3;
    e.seconds = (double)pcm.size() / PCM_BYTES_PER_S;
    sha256_file(path, e.sha);
    e.data = std::make_shared<const std::vector<uint8_t>>(std::move(pcm));
    {
      std::lock_guard<std::mutex> lk(m);
      cache[dance_name] = e;
    }
    emit("audio_cache", jstr_("dance", dance_name) + "," + jstr_("file", a.pcm) + "," + jnum_("bytes", (double)e.data->size()) + "," + jnum_("seconds", e.seconds) + "," + jnum_("volume", a.volume) + "," + jnum_("offset_s", a.offset_s) + "," + jstr_("sha256", e.sha) + "," + jnum_("load_ms", e.load_ms), "");
  }
  static std::string jstr_(const std::string& k, const std::string& v) { return "\"" + k + "\":\"" + json_escape(v) + "\""; }
  static std::string jnum_(const std::string& k, double v) { char b[64]; snprintf(b, sizeof b, "%.9g", v); return "\"" + k + "\":" + b; }
  static std::string jmono_(const std::string& k, double v) { char b[64]; snprintf(b, sizeof b, "%.6f", v); return "\"" + k + "\":" + b; }   // monotonic seconds: %.9g would cut them to 10 ms
  static std::string jbool_(const std::string& k, bool v) { return "\"" + k + "\":" + (v ? "true" : "false"); }

  // ---- backends
  std::unique_ptr<AudioBackend> be_ctl, be_str;
  bool ensure(std::unique_ptr<AudioBackend>& be, bool& ok, double& last, const char* who) {
    if (ok) return true;
    const double now = mono();
    if (be && now - last < 5.0) return false;   // a failed init is retried at most every 5 s
    last = now;
    be = factory ? factory() : make_sdk_backend();
    std::string err;
    ok = be && be->init(err);
    if (ok) { std::lock_guard<std::mutex> lk(m); st.backend_ready = true; emit("audio_backend", jstr_("worker", who) + "," + jbool_("ready", true), ""); }
    else emit("audio_backend", jstr_("worker", who) + "," + jbool_("ready", false) + "," + jstr_("why", err.empty() ? "no backend" : err), "");
    return ok;
  }

  // quiet = periodic refresh of the dance colour: successes are counted only (no log line per second), a failure is logged once per run
  int led_call(int r, int g, int b, const char* why, bool quiet = false) {
    if (!o.g.light) return 0;
    if (!ensure(be_ctl, backend_ok_ctl, last_init_ctl, "control")) { if (!quiet || !refresh_err_logged) emit("audio_light_error", jstr_("why", "audio service not available") + "," + jstr_("for", why), ""); if (quiet) refresh_err_logged = true; return -1; }
    const double t0 = mono();
    int rc = -1;
    try { rc = be_ctl->led((uint8_t)r, (uint8_t)g, (uint8_t)b); } catch (const std::exception& e) { rc = -2; emit("audio_light_error", jstr_("why", e.what()), ""); }
    { std::lock_guard<std::mutex> lk(m); st.led_calls++; if (rc != 0) st.led_failures++; if (quiet) st.light_refreshes++; }
    if (quiet && (rc == 0 || refresh_err_logged)) return rc;
    if (quiet) refresh_err_logged = true;
    emit("audio_light", jnum_("r", r) + "," + jnum_("g", g) + "," + jnum_("b", b) + "," + jstr_("for", why) + "," + jnum_("rc", rc) + "," + jnum_("rpc_ms", (mono() - t0) * 1e3), token_snapshot());
    return rc;
  }
  bool refresh_err_logged = false;
  std::string token_snapshot() { std::lock_guard<std::mutex> lk(m); return token; }

  // ---- end of a run (control worker): cancel the stream, PlayStop (again if a chunk landed after it), idle colour, marker
  void do_end(const std::string& why) {
    bool was_run, was_music, sent_any;
    std::string tok, dn;
    uint64_t calls0;
    {
      std::lock_guard<std::mutex> lk(m);
      was_run = run_active; was_music = has_job || music_flag.load(); sent_any = str_sent_any;
      tok = token; dn = dance;
      if (!was_run && !was_music) { cv_done.notify_all(); return; }
      run_active = false; deadline = 0; ++gen; has_job = false;
      calls0 = chunk_calls;
    }
    cv_str.notify_all();
    int stop_rc = 0;
    int stops = 0;
    if (was_music && sent_any) {
      if (ensure(be_ctl, backend_ok_ctl, last_init_ctl, "control")) {
        for (int round = 0; round < 3; round++) {
          try { stop_rc = be_ctl->stop(AUDIO_APP_NAME); } catch (const std::exception& e) { stop_rc = -2; emit("audio_error", jstr_("what", "PlayStop") + "," + jstr_("why", e.what()), tok); }
          stops++;
          // the stream worker may have been inside a chunk RPC: wait for it, and stop again when that chunk landed after our PlayStop
          std::unique_lock<std::mutex> lk(m);
          cv_done.wait_for(lk, std::chrono::milliseconds(1000), [&] { return !str_in_rpc; });
          if (chunk_calls == calls0 || str_in_rpc) break;
          calls0 = chunk_calls;
        }
      } else emit("audio_error", jstr_("what", "PlayStop") + "," + jstr_("why", "audio service not available"), tok);
    }
    double played = 0;
    {
      std::lock_guard<std::mutex> lk(m);
      played = st.sent_s;
      if (was_music) st.music_stops++;
      music_flag.store(false);
      cv_done.notify_all();
    }
    if (was_music) emit("audio_stop", jstr_("why", why) + "," + jstr_("dance", dn) + "," + jnum_("rc", stop_rc) + "," + jnum_("stop_calls", stops) + "," + jbool_("chunks_sent", sent_any), tok);
    (void)played;
    if (was_run) {
      bool had_light;
      { std::lock_guard<std::mutex> lk(m); had_light = light_on; light_on = false; }
      if (had_light) {
        int rc = led_call(o.g.idle_rgb[0], o.g.idle_rgb[1], o.g.idle_rgb[2], "idle");
        if (rc != 0) { sleep_s(0.4); rc = led_call(o.g.idle_rgb[0], o.g.idle_rgb[1], o.g.idle_rgb[2], "idle (retry)"); }
        if (rc == 0) ::unlink(marker().c_str());   // a failed restore keeps the marker: the next service start tries again
      }
      emit("audio_run_end", jstr_("why", why) + "," + jstr_("dance", dn), tok);
    }
  }

  // ---- begin of a run (control worker)
  void do_begin(const RunSchedule& sc) {
    {
      std::lock_guard<std::mutex> lk(m);
      st.begins++;
      if (std::find(seen.begin(), seen.end(), sc.token) != seen.end()) {
        st.duplicates++;
        emit("audio_duplicate_begin", jstr_("token", sc.token) + "," + jstr_("note", "this run already started its audio: ignored"), "");
        return;
      }
      seen.push_back(sc.token);
      while (seen.size() > 16) seen.pop_front();
    }
    bool prev;
    { std::lock_guard<std::mutex> lk(m); prev = run_active || has_job || music_flag.load(); }
    if (prev) do_end("superseded by a new run");
    const double now = mono();
    PcmPtr data;
    DanceAudio da;
    bool have_cfg = false;
    std::string why_off;
    {
      std::lock_guard<std::mutex> lk(m);
      run_active = true; token = sc.token; dance = sc.dance; str_sent_any = false;
      deadline = sc.failsafe_s > 0 ? sc.t_take + sc.failsafe_s + o.deadline_margin_s : 0;
      auto c = cfg.find(sc.dance);
      if (c != cfg.end()) { da = c->second; have_cfg = true; }
    }
    emit("audio_run_begin", jstr_("dance", sc.dance) + "," + jmono_("t_take_mono", sc.t_take) + "," + jmono_("t_dance0_mono", sc.t_dance0) + "," + jnum_("until_dance0_s", sc.t_dance0 - now) + "," + jmono_("deadline_mono", deadline) + "," + jbool_("music_cfg", have_cfg && da.music) + "," + jbool_("light", o.g.light), sc.token);
    // light first (independent of the music)
    if (o.g.light) {
      { std::lock_guard<std::mutex> lk(m); light_on = true; next_refresh = mono() + o.g.light_refresh_s; refresh_err_logged = false; }
      { FILE* f = fopen(marker().c_str(), "w"); if (f) { fprintf(f, "pink since %.3f token %s\n", wall(), sc.token.c_str()); fclose(f); } }
      led_call(DANCE_RGB[0], DANCE_RGB[1], DANCE_RGB[2], "dance");
    }
    if (!have_cfg || !da.music) { why_off = !have_cfg ? "dance has no audio block (music off)" : "music: false for this dance"; emit("audio_music_off", jstr_("why", why_off), sc.token); return; }
    {
      // cache miss (file appeared after the service start, or the first load failed): one synchronous attempt now
      bool miss;
      { std::lock_guard<std::mutex> lk(m); auto c = cache.find(sc.dance); miss = c == cache.end() || !c->second.data; }
      if (miss) prepare_one(sc.dance);
      std::lock_guard<std::mutex> lk(m);
      auto c = cache.find(sc.dance);
      if (c == cache.end() || !c->second.data) { why_off = c == cache.end() ? "no cache entry" : c->second.err; }
      else data = c->second.data;
    }
    if (!data) { emit("audio_music_off", jstr_("why", "audio unavailable: " + why_off) + "," + jstr_("file", da.pcm), sc.token); return; }
    const double target = sc.t_dance0 + da.offset_s;
    const double now2 = mono();
    const double start_at = std::max(now2, target);
    {
      std::lock_guard<std::mutex> lk(m);
      job = Job();
      job.gen = ++gen; job.data = data; job.start_at = start_at; job.target = target; job.dance = sc.dance; job.token = sc.token;
      char sid[48]; snprintf(sid, sizeof sid, "pm%lld_%llu", (long long)(wall() * 1000), (unsigned long long)job.gen);
      job.stream_id = sid;
      has_job = true; music_flag.store(true);
      st.target_mono = target; st.first_call_mono = 0; st.first_done_mono = 0; st.sent_s = 0;
    }
    emit("audio_music_scheduled", jstr_("dance", sc.dance) + "," + jstr_("file", da.pcm) + "," + jnum_("seconds", (double)data->size() / PCM_BYTES_PER_S) + "," + jnum_("offset_s", da.offset_s) + "," + jmono_("target_mono", target) + "," + jnum_("start_in_s", start_at - now2) + "," + jnum_("late_s", std::max(0.0, now2 - target)) + "," + jbool_("clamped_to_now", target < now2), sc.token);
    cv_str.notify_all();
  }

  // ---- control worker
  void control_loop() {
    ensure(be_ctl, backend_ok_ctl, last_init_ctl, "control");   // the AudioClient (DDS entities) is created NOW, not at the first RPC: its creation costs ~100 ms
    for (;;) {
      Cmd c;
      bool expired = false, refresh = false;
      {
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
          if (!q.empty()) { c = q.front(); q.pop_front(); cmd_inflight = true; break; }
          if (stopping) return;
          const double now = mono();
          if (run_active && deadline > 0 && now >= deadline) { expired = true; cmd_inflight = true; break; }
          if (run_active && light_on && o.g.light && now >= next_refresh) { refresh = true; cmd_inflight = true; next_refresh = now + o.g.light_refresh_s; break; }
          double wake = 0;
          if (run_active && deadline > 0) wake = deadline;
          if (run_active && light_on && o.g.light) wake = wake > 0 ? std::min(wake, next_refresh) : next_refresh;
          if (wake > 0) cv_ctl.wait_until(lk, tp(wake)); else cv_ctl.wait(lk);
        }
      }
      try {
        if (refresh) { led_call(DANCE_RGB[0], DANCE_RGB[1], DANCE_RGB[2], "dance (refresh)", true); { std::lock_guard<std::mutex> lk(m); cmd_inflight = false; } cv_done.notify_all(); continue; }
        if (expired) { do_end("hard deadline (runner fail-safe + margin): no end event was received"); { std::lock_guard<std::mutex> lk(m); cmd_inflight = false; } cv_done.notify_all(); continue; }
        switch (c.k) {  // (cmd_inflight is cleared below, after the command ran)
          case Cmd::PREP_ALL: { std::vector<std::string> names; { std::lock_guard<std::mutex> lk(m); for (auto& kv : cfg) names.push_back(kv.first); } for (auto& n : names) prepare_one(n); break; }
          case Cmd::PREP: prepare_one(c.s); break;
          case Cmd::BEGIN: do_begin(c.sch); break;
          case Cmd::END: do_end(c.s); break;
          case Cmd::RECOVER: {
            struct stat sb;
            if (::stat(marker().c_str(), &sb) == 0) {
              emit("audio_light_recover", jstr_("note", "marker of a run that did not restore the LED strip (service crashed or was killed): idle colour restored"), "");
              led_call(o.g.idle_rgb[0], o.g.idle_rgb[1], o.g.idle_rgb[2], "recover");
              ::unlink(marker().c_str());
            }
            break;
          }
          case Cmd::SHUTDOWN: do_end("service stop"); { std::lock_guard<std::mutex> lk(m); cmd_inflight = false; } cv_done.notify_all(); return;
        }
      } catch (const std::exception& e) { emit("audio_error", jstr_("what", "control worker") + "," + jstr_("why", e.what()), ""); }
      catch (...) { emit("audio_error", jstr_("what", "control worker") + "," + jstr_("why", "unknown exception"), ""); }
      { std::lock_guard<std::mutex> lk(m); cmd_inflight = false; }
      cv_done.notify_all();
    }
  }

  // ---- stream worker: paced PlayStream chunks, at most lead_s ahead of real time
  void stream_loop() {
    ensure(be_str, backend_ok_str, last_init_str, "stream");
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> lk(m);
        cv_str.wait(lk, [&] { return stopping || (has_job && job.gen == gen); });
        if (stopping) return;
        j = job;
      }
      try { play_job(j); } catch (const std::exception& e) { emit("audio_error", jstr_("what", "stream worker") + "," + jstr_("why", e.what()), j.token); }
      catch (...) { emit("audio_error", jstr_("what", "stream worker") + "," + jstr_("why", "unknown exception"), j.token); }
      std::lock_guard<std::mutex> lk(m);
      str_in_rpc = false;
      if (has_job && job.gen == j.gen) has_job = false;   // the job ended by itself (natural end / failure)
      cv_done.notify_all();
    }
  }
  bool cancelled(uint64_t g) { std::lock_guard<std::mutex> lk(m); return stopping || gen != g; }
  void play_job(const Job& j) {
    // wait for the start instant (or cancellation)
    {
      std::unique_lock<std::mutex> lk(m);
      while (!stopping && gen == j.gen && mono() < j.start_at) cv_str.wait_until(lk, tp(j.start_at));
      if (stopping || gen != j.gen) return;
    }
    if (!ensure(be_str, backend_ok_str, last_init_str, "stream")) { emit("audio_music_error", jstr_("why", "audio service not available"), j.token); finish_job(j, "failed"); return; }
    const size_t total = j.data->size();
    const size_t chunk = std::max<size_t>(1600, (size_t)(o.g.chunk_s * PCM_BYTES_PER_S) & ~(size_t)1);
    size_t off = 0;
    int consecutive_fail = 0, chunks = 0, underruns = 0;
    bool started = false;
    double t_first = 0, first_rc_t = 0;
    while (off < total) {
      if (cancelled(j.gen)) return;
      const double now = mono();
      if (chunks > 0) {   // pacing: keep sent - played <= lead_s
        const double played_s = now - t_first, sent_s = (double)off / PCM_BYTES_PER_S;
        const double lead = sent_s - played_s;
        if (lead < -0.02) { underruns++; { std::lock_guard<std::mutex> lk(m); st.underruns++; } if (underruns == 1) emit("audio_underrun", jnum_("lead_s", lead) + "," + jnum_("sent_s", sent_s) + "," + jnum_("played_s", played_s), j.token); }
        if (lead > o.g.lead_s - o.g.chunk_s) {
          const double wake = now + std::min(0.05, lead - (o.g.lead_s - o.g.chunk_s));
          std::unique_lock<std::mutex> lk(m);
          if (!(stopping || gen != j.gen)) cv_str.wait_until(lk, tp(wake));
          continue;
        }
      }
      const size_t n = std::min(chunk, total - off);
      bool overlap = false;
      if (chunks == 0) {
        t_first = mono();
        overlap = o.tts_busy && o.tts_busy();
        std::lock_guard<std::mutex> lk(m);
        st.first_call_mono = t_first; if (!started) { st.music_starts++; if (overlap) st.tts_overlaps++; }
        str_sent_any = true;
      }
      { std::lock_guard<std::mutex> lk(m); str_in_rpc = true; }
      int rc = -1;
      const double tc0 = mono();
      try { rc = be_str->play(AUDIO_APP_NAME, j.stream_id, j.data->data() + off, n); } catch (const std::exception& e) { rc = -2; emit("audio_error", jstr_("what", "PlayStream") + "," + jstr_("why", e.what()), j.token); }
      const double tc1 = mono();
      {
        std::lock_guard<std::mutex> lk(m);
        str_in_rpc = false; chunk_calls++; cv_done.notify_all();
        if (rc == 0) { st.chunks_sent++; st.sent_s = (double)(off + n) / PCM_BYTES_PER_S; } else st.rpc_failures++;
        if (chunks == 0) st.first_done_mono = tc1;
      }
      if (chunks == 0 && !started) {
        started = true;
        first_rc_t = tc1;
        emit("audio_music_start", jstr_("dance", j.dance) + "," + jstr_("stream", j.stream_id) + "," + jmono_("target_mono", j.target) + "," + jmono_("first_call_mono", t_first) + "," + jnum_("lag_ms", (t_first - j.target) * 1e3) + "," + jnum_("rpc_ms", (tc1 - tc0) * 1e3) + "," + jnum_("rc", rc) + "," + jbool_("tts_overlap", overlap) + "," + jnum_("total_s", (double)total / PCM_BYTES_PER_S), j.token);
      }
      if (rc != 0) {
        if (++consecutive_fail >= 3) { emit("audio_music_error", jstr_("why", "PlayStream failed 3 times in a row (rc=" + std::to_string(rc) + "): music abandoned, the dance is not affected"), j.token); finish_job(j, "failed"); return; }
        if (chunks == 0) { t_first = 0; continue; }   // first chunk not accepted: retry it (the music clock restarts with the first accepted chunk)
        continue;
      }
      consecutive_fail = 0;
      off += n; chunks++;
    }
    // everything sent: wait for the end of the playback, then release the stream
    (void)first_rc_t;
    {
      std::unique_lock<std::mutex> lk(m);
      const double end_at = t_first + (double)total / PCM_BYTES_PER_S + 0.15;
      while (!stopping && gen == j.gen && mono() < end_at) cv_str.wait_until(lk, tp(end_at));
      if (stopping || gen != j.gen) return;
    }
    finish_job(j, "finished");
  }
  void finish_job(const Job& j, const char* how) {   // natural end / failure: release the stream (the run itself continues until its end event)
    int rc = 0;
    if (strcmp(how, "finished") == 0 && backend_ok_str) { try { rc = be_str->stop(AUDIO_APP_NAME); } catch (...) { rc = -2; } }
    std::lock_guard<std::mutex> lk(m);
    if (gen == j.gen) { music_flag.store(false); has_job = false; }
    st.music_stops += strcmp(how, "finished") == 0 ? 1 : 0;
    emit("audio_music_" + std::string(how), jstr_("dance", j.dance) + "," + jnum_("stop_rc", rc) + "," + jnum_("sent_s", st.sent_s) + "," + jnum_("underruns", st.underruns), j.token);
    cv_done.notify_all();
  }
};

Audio::Audio() : impl_(new Impl) {}
Audio::~Audio() { shutdown(0.5); }   // impl_ (clients, DDS entities) is intentionally leaked, like in Tts

void Audio::start(const AudioOptions& o, BackendFactory factory) {
  Impl& I = *impl_;
  if (I.started) return;
  I.o = o; I.factory = std::move(factory);
  for (auto& d : o.dances) I.cfg[d.first] = d.second;
  I.started = true;
  if (!o.enabled) return;
  I.ctl = std::thread([&I] { I.control_loop(); });
  I.str = std::thread([&I] { I.stream_loop(); });
}

namespace {
void push(Audio::Impl& I, Audio::Impl::Cmd c) {
  { std::lock_guard<std::mutex> lk(I.m); if (!I.started || !I.o.enabled || I.stopping) return; I.q.push_back(std::move(c)); }
  I.cv_ctl.notify_one();
}
}  // namespace

void Audio::prepare_all() { Impl::Cmd c; c.k = Impl::Cmd::PREP_ALL; push(*impl_, c); }
void Audio::prepare(const std::string& dance) { Impl::Cmd c; c.k = Impl::Cmd::PREP; c.s = dance; push(*impl_, c); }
void Audio::recover_light() { Impl::Cmd c; c.k = Impl::Cmd::RECOVER; push(*impl_, c); }
void Audio::begin_run(const RunSchedule& s) { Impl::Cmd c; c.k = Impl::Cmd::BEGIN; c.sch = s; push(*impl_, c); }
void Audio::end_run(const std::string& why, double wait_music_s) {
  Impl& I = *impl_;
  if (!I.started || !I.o.enabled) return;
  { std::lock_guard<std::mutex> lk(I.m); if (!I.run_active && !I.has_job && !I.music_flag.load() && I.q.empty()) return; }   // nothing to end
  Impl::Cmd c; c.k = Impl::Cmd::END; c.s = why; push(I, c);
  if (wait_music_s > 0) {
    std::unique_lock<std::mutex> lk(I.m);
    I.cv_done.wait_for(lk, std::chrono::duration<double>(wait_music_s), [&] { return !I.music_flag.load() && !I.has_job; });
  }
}
bool Audio::run_active() const { std::lock_guard<std::mutex> lk(impl_->m); return impl_->run_active; }
bool Audio::music_active() const { return impl_->music_flag.load(); }
AudioStats Audio::stats() const { std::lock_guard<std::mutex> lk(impl_->m); return impl_->st; }

void Audio::shutdown(double wait_s) {
  Impl& I = *impl_;
  if (!I.started || !I.o.enabled) return;
  { std::lock_guard<std::mutex> lk(I.m); if (I.stopping) return; }
  Impl::Cmd c; c.k = Impl::Cmd::SHUTDOWN; push(I, c);
  const double t_end = mono() + wait_s;
  {
    std::unique_lock<std::mutex> lk(I.m);
    // the SHUTDOWN command ends the run (PlayStop + idle colour) in the control worker; wait for that, bounded
    I.cv_done.wait_until(lk, tp(t_end), [&] { return !I.run_active && !I.music_flag.load() && I.q.empty() && !I.cmd_inflight; });
    I.stopping = true;
  }
  I.cv_ctl.notify_all(); I.cv_str.notify_all();
  // a worker may be inside a blocking RPC (<= the client timeout): never hang the exit path for it
  if (I.ctl.joinable()) I.ctl.detach();
  if (I.str.joinable()) I.str.detach();
}

}  // namespace pm

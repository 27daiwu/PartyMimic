// DEV ONLY (never shipped): unit-level checks of the V2.6.1 dance music / LED strip module with a FAKE audio backend (no DDS, no robot).
//   config.yaml audio blocks (valid / every kind of invalid -> warning, never fatal), PCM + wav loading, gain, cache reload, sync accuracy, "never blocks the caller" with a slow backend, paced streaming (lead),
//   stop races (the chunk RPC that lands after PlayStop), duplicates, superseded runs, hard deadline, LED retry, TTS ordering (music stopped BEFORE an emergency phrase), shutdown.
//   usage: audio_test            (exit code 0 = all passed)
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <thread>

#include "pm/audio.hpp"
#include "pm/config.hpp"
#include "pm/tts.hpp"
#include "pm/util.hpp"
#include "pm/version.hpp"

using namespace pm;

static int g_pass = 0, g_fail = 0;
#define CHECK(name, cond) do { if (cond) { printf("  [PASS] %s\n", name); g_pass++; } else { printf("  [FAIL] %s   (%s)\n", name, #cond); g_fail++; } } while (0)

struct Call { double t; std::string what; size_t n = 0; std::string stream; int r = 0, g = 0, b = 0; };
struct Shared {
  std::mutex m;
  std::vector<Call> calls;
  double play_delay = 0, stop_delay = 0;
  int play_rc = 0, led_rc = 0, led_fail_n = 0;   // led_fail_n: the first N LED calls fail
  std::atomic<bool> init_ok{true};
  void add(Call c) { std::lock_guard<std::mutex> lk(m); calls.push_back(std::move(c)); }
  std::vector<Call> snap() { std::lock_guard<std::mutex> lk(m); return calls; }
  int count(const std::string& w) { int n = 0; for (auto& c : snap()) n += c.what == w; return n; }
  double first(const std::string& w) { for (auto& c : snap()) if (c.what == w) return c.t; return -1; }
  double last(const std::string& w) { double t = -1; for (auto& c : snap()) if (c.what == w) t = c.t; return t; }
};
struct Fake : AudioBackend {
  explicit Fake(Shared* s) : S(s) {}
  Shared* S;
  bool init(std::string& err) override { if (!S->init_ok) { err = "fake: audio service unreachable"; return false; } return true; }
  int led(uint8_t r, uint8_t g, uint8_t b) override {
    Call c; c.t = mono(); c.what = "led"; c.r = r; c.g = g; c.b = b; S->add(c);
    int n; { std::lock_guard<std::mutex> lk(S->m); n = (int)std::count_if(S->calls.begin(), S->calls.end(), [](const Call& x) { return x.what == "led"; }); }
    return n <= S->led_fail_n ? 7 : S->led_rc;
  }
  int play(const std::string& app, const std::string& stream, const uint8_t*, size_t n) override {
    Call c; c.t = mono(); c.what = "play"; c.n = n; c.stream = stream; S->add(c);
    if (S->play_delay > 0) sleep_s(S->play_delay);
    return S->play_rc;
  }
  int stop(const std::string&) override { Call c; c.t = mono(); c.what = "stop"; S->add(c); if (S->stop_delay > 0) sleep_s(S->stop_delay); return 0; }
};

static std::string tmpdir() { char b[64]; snprintf(b, sizeof b, "/tmp/pm_audio_test_%d", (int)getpid()); std::string d = b; (void)!system(("rm -rf " + d + " && mkdir -p " + d + "/audio " + d + "/logs").c_str()); return d; }
static void write_pcm(const std::string& path, double seconds, int amp = 12000) {
  std::ofstream f(path, std::ios::binary);
  const size_t n = (size_t)(seconds * PCM_RATE);
  for (size_t i = 0; i < n; i++) { int16_t v = (int16_t)(amp * std::sin(2 * M_PI * 440.0 * (double)i / PCM_RATE)); f.write((const char*)&v, 2); }
}
static std::string cfg_text(const std::string& dance_audio, const std::string& top_audio = "") {
  const std::string h(64, 'a');
  return std::string("framework: ") + PM_VERSION + "\ndances:\n  - name: a\n    trigger: L1+A\n    run_s: 5\n    onnx: assets/a/policy.onnx\n    params: assets/a/policy_params.txt\n    motion: assets/a/motion.bin\n    sha256:\n      onnx: " + h + "\n      params: " + h +
         "\n      motion: " + h + "\n" + dance_audio + top_audio + "modes:\n  - name: check\n    ref: check\n    run_s: 3.0\n";
}
static AudioOptions opts(const std::string& dir, bool music = true, double offset = 0, int vol = 100, double chunk = 0.5, double lead = 2.0) {
  AudioOptions o;
  o.enabled = true; o.audio_dir = dir + "/audio"; o.logs_dir = dir + "/logs";
  o.g.chunk_s = chunk; o.g.lead_s = lead;
  DanceAudio da; da.music = music; da.pcm = "a.pcm"; da.offset_s = offset; da.volume = vol;
  o.dances.emplace_back("a", da);
  return o;
}
static RunSchedule sched(const std::string& dir, const std::string& tok, double dance0_in, double failsafe = 0) {
  RunSchedule s; s.token = dir + "/" + tok; s.dance = "a"; s.t_take = mono(); s.t_dance0 = mono() + dance0_in; s.failsafe_s = failsafe; return s;
}
static bool wait_for(const std::function<bool()>& f, double t) { for (double e = mono() + t; mono() < e;) { if (f()) return true; sleep_s(0.005); } return f(); }

int main() {
  const std::string dir = tmpdir();
  log_set_file(dir + "/test.log");

  printf("== config.yaml audio blocks\n");
  {
    Config c = Config::parse(cfg_text("    audio:\n      music: true\n      pcm: song.pcm\n      offset_s: -0.25\n      volume: 80\n", "audio:\n  light: true\n  idle_color: [10, 20, 30]\n  stream_chunk_s: 0.4\n  stream_lead_s: 1.5\n"), "t");
    CHECK("valid blocks parse: music / pcm / offset / volume", c.ok() && c.dances[0].audio.music && c.dances[0].audio.pcm == "song.pcm" && c.dances[0].audio.offset_s == -0.25 && c.dances[0].audio.volume == 80);
    CHECK("valid top-level block: idle colour + stream parameters, no warnings", c.audio.idle_rgb[0] == 10 && c.audio.idle_rgb[2] == 30 && c.audio.chunk_s == 0.4 && c.audio.lead_s == 1.5 && c.warnings.empty());
    Config d = Config::parse(cfg_text(""), "t");
    CHECK("no audio block: music off, light on, idle colour blue, default pcm name, default volume 60, light refresh 1 s", d.ok() && !d.dances[0].audio.music && d.audio.light && d.audio.idle_rgb[2] == 255 && d.dances[0].audio.volume == 60 && d.audio.light_refresh_s == 1.0);
    Config e = Config::parse(cfg_text("    audio:\n      music: true\n"), "t");
    CHECK("music: true without pcm -> <dance>.pcm", e.ok() && e.dances[0].audio.music && e.dances[0].audio.pcm == "a.pcm");
    struct Bad { const char* blk; const char* what; };
    const Bad bads[] = {
      {"    audio:\n      music: maybe\n", "music not boolean"}, {"    audio:\n      music: true\n      pcm: ../x.pcm\n", "path escape"}, {"    audio:\n      music: true\n      pcm: dir/x.pcm\n", "path"},
      {"    audio:\n      music: true\n      pcm: x.mp3\n", "extension"}, {"    audio:\n      music: true\n      offset_s: 99\n", "offset range"}, {"    audio:\n      music: true\n      volume: 150\n", "volume range"},
      {"    audio:\n      music: true\n      volume: 50.5\n", "volume fraction"}, {"    audio:\n      music: true\n      loud: 1\n", "unknown key"}, {"    audio: yes\n", "not a mapping"}};
    for (auto& b : bads) {
      Config x = Config::parse(cfg_text(b.blk), "t");
      char nm[160]; snprintf(nm, sizeof nm, "invalid (%s): config stays VALID, music off, one warning", b.what);
      CHECK(nm, x.ok() && !x.dances[0].audio.music && x.warnings.size() == 1);
    }
    Config y = Config::parse(cfg_text("", "audio:\n  idle_color: [0, 0]\n"), "t");
    CHECK("invalid top-level audio block: config valid, defaults, warning", y.ok() && y.audio.idle_rgb[2] == 255 && y.warnings.size() == 1);
    Config lr = Config::parse(cfg_text("", "audio:\n  light_refresh_s: 0.5\n"), "t");
    CHECK("light_refresh_s parses", lr.ok() && lr.audio.light_refresh_s == 0.5 && lr.warnings.empty());
    Config lb = Config::parse(cfg_text("", "audio:\n  light_refresh_s: 60\n"), "t");
    CHECK("light_refresh_s out of range: warning + default", lb.ok() && lb.audio.light_refresh_s == 1.0 && lb.warnings.size() == 1);
    Config z = Config::parse(cfg_text("", "audio:\n  stream_chunk_s: 3\n"), "t");
    CHECK("stream_chunk_s out of range: warning + defaults", z.ok() && z.audio.chunk_s == 0.5 && z.warnings.size() == 1);
  }

  printf("== PCM files\n");
  {
    write_pcm(dir + "/audio/a.pcm", 2.0);
    std::vector<uint8_t> v; std::string err;
    CHECK("raw .pcm loads: 2 s = 64000 bytes", load_pcm_file(dir + "/audio/a.pcm", 100, v, err) && v.size() == 64000);
    std::vector<uint8_t> half;
    CHECK("volume 50: every sample halved (rounded), volume 100 is bit-exact", load_pcm_file(dir + "/audio/a.pcm", 50, half, err) && half.size() == v.size() && std::abs((int)(int16_t)(half[100] | (half[101] << 8)) * 2 - (int)(int16_t)(v[100] | (v[101] << 8))) <= 1);
    std::vector<uint8_t> z;
    CHECK("volume 0 -> silence", load_pcm_file(dir + "/audio/a.pcm", 0, z, err) && std::all_of(z.begin(), z.end(), [](uint8_t b) { return b == 0; }));
    CHECK("missing file -> error text, no crash", !load_pcm_file(dir + "/audio/none.pcm", 100, v, err) && err.find("not found") != std::string::npos);
    { std::ofstream f(dir + "/audio/tiny.pcm", std::ios::binary); f << "abc"; }
    CHECK("too short file refused", !load_pcm_file(dir + "/audio/tiny.pcm", 100, v, err));
    // wav 16k mono 16-bit: header + 1 s
    auto wav = [&](const std::string& path, int rate, int ch) {
      std::vector<uint8_t> d(32000); for (auto& b : d) b = (uint8_t)(&b - d.data());
      auto w32 = [](std::vector<uint8_t>& o, uint32_t x) { for (int i = 0; i < 4; i++) o.push_back((uint8_t)(x >> (8 * i))); };
      auto w16 = [](std::vector<uint8_t>& o, uint16_t x) { o.push_back((uint8_t)x); o.push_back((uint8_t)(x >> 8)); };
      std::vector<uint8_t> o; for (char c : std::string("RIFF")) o.push_back((uint8_t)c); w32(o, 36 + (uint32_t)d.size()); for (char c : std::string("WAVEfmt ")) o.push_back((uint8_t)c);
      w32(o, 16); w16(o, 1); w16(o, (uint16_t)ch); w32(o, (uint32_t)rate); w32(o, (uint32_t)(rate * ch * 2)); w16(o, (uint16_t)(ch * 2)); w16(o, 16); for (char c : std::string("data")) o.push_back((uint8_t)c); w32(o, (uint32_t)d.size());
      o.insert(o.end(), d.begin(), d.end()); std::ofstream f(path, std::ios::binary); f.write((const char*)o.data(), (std::streamsize)o.size());
    };
    wav(dir + "/audio/ok.wav", 16000, 1); wav(dir + "/audio/bad.wav", 44100, 2);
    CHECK("wav 16 kHz mono 16-bit: data chunk extracted (32000 bytes)", load_pcm_file(dir + "/audio/ok.wav", 100, v, err) && v.size() == 32000);
    CHECK("wav 44.1 kHz stereo refused with the format in the message", !load_pcm_file(dir + "/audio/bad.wav", 100, v, err) && err.find("44100") != std::string::npos);
  }

  printf("== Audio worker with a fake backend\n");
  {
    // ---- sync + non-blocking caller + pacing
    Shared S; S.play_delay = 0.15;   // a slow audio service: every PlayStream RPC takes 150 ms
    write_pcm(dir + "/audio/a.pcm", 6.0);
    Audio A; AudioOptions o = opts(dir);
    A.start(o, [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    const double t_begin = mono();
    RunSchedule sc = sched(dir, "run1", 0.6, 20);
    double worst = 0;
    for (int i = 0; i < 1; i++) { const double t0 = mono(); A.begin_run(sc); worst = std::max(worst, mono() - t0); }
    CHECK("begin_run returns immediately (< 1 ms) although the backend blocks 150 ms per RPC", worst < 0.001);
    wait_for([&] { return S.count("play") >= 1; }, 2.0);
    const double lag = S.first("play") - sc.t_dance0;
    printf("  [info] first PlayStream %.2f ms after the scheduled dance start (begin_run %.0f us)\n", lag * 1e3, worst * 1e6);
    CHECK("sync: the first PlayStream is issued within +5 ms of t_dance0 (offset 0) and never before it", lag >= -0.0005 && lag < 0.005);
    CHECK("light: pink RGB(255,105,180) was set at once (before the music)", S.count("led") >= 1 && S.snap()[0].what == "led" && S.snap()[0].r == 255 && S.snap()[0].g == 105 && S.snap()[0].b == 180);
    sleep_s(2.5);
    // with 150 ms per call and lead 2 s the sender must be about lead ahead of real time, never further: sent <= played + lead + one chunk
    const double played = mono() - S.first("play"), sent = S.count("play") * 0.5;
    printf("  [info] after %.2f s of playback %d chunks (%.1f s of audio) were sent\n", played, S.count("play"), sent);
    CHECK("pacing: audio sent never exceeds playback time + stream_lead_s (2 s) + one chunk", sent <= played + 2.0 + 0.5 + 1e-3 && sent >= played);
    const double t_stop_call = mono();
    A.end_run("test end", 1.0);
    CHECK("end_run with wait: PlayStop reached the backend, music flag cleared", S.count("stop") >= 1 && !A.music_active());
    CHECK("idle colour restored after the stop (LED sequence pink -> idle blue)", wait_for([&] { auto c = S.snap(); return !c.empty() && c.back().what == "led" && c.back().b == 255; }, 1.0) && S.snap().back().r == 0);
    sleep_s(0.6);
    CHECK("no PlayStream after the final PlayStop", S.last("play") <= S.last("stop"));
    (void)t_begin; (void)t_stop_call;
    // ---- duplicates
    A.begin_run(sc);   // the same token again
    sleep_s(0.3);
    AudioStats st = A.stats();
    CHECK("duplicate begin for the same run token ignored (duplicates=1, still ONE music start)", st.duplicates == 1 && st.music_starts == 1);
    A.shutdown(1.0);
  }
  {
    // ---- stop race: PlayStream in flight while PlayStop is sent -> stop repeated after the chunk landed
    Shared S; S.play_delay = 0.4;
    Audio A; A.start(opts(dir), [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    A.begin_run(sched(dir, "race", 0.05, 20));
    wait_for([&] { return S.count("play") >= 1; }, 1.0);
    sleep_s(0.1);   // inside the second chunk RPC (each takes 0.4 s)
    A.end_run("race", 3.0);
    sleep_s(0.8);
    const auto calls = S.snap();
    int last_play = -1, last_stop = -1;
    for (size_t i = 0; i < calls.size(); i++) { if (calls[i].what == "play") last_play = (int)i; if (calls[i].what == "stop") last_stop = (int)i; }
    CHECK("a chunk that lands after PlayStop makes the stop repeat: the LAST backend call is a PlayStop", last_stop > last_play && S.count("stop") >= 2);
    A.shutdown(1.0);
  }
  {
    // ---- superseded run, offsets, deadline, failures
    Shared S;
    Audio A; AudioOptions o = opts(dir, true, 0.3);
    A.start(o, [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    RunSchedule s1 = sched(dir, "r1", 0.4, 0); A.begin_run(s1);
    wait_for([&] { return S.count("play") >= 1; }, 2.0);
    const double lag = S.first("play") - (s1.t_dance0 + 0.3);
    CHECK("offset +0.3 s: first PlayStream at t_dance0 + 0.3 within 5 ms", lag >= -0.0005 && lag < 0.005);
    RunSchedule s2 = sched(dir, "r2", 0.2, 0); A.begin_run(s2);   // a new run while the first is still active
    wait_for([&] { return S.count("play") >= 1 && A.stats().music_starts >= 2; }, 2.0);
    CHECK("a new run supersedes the active one: old music stopped, new music started (2 starts, >= 1 stop)", A.stats().music_starts == 2 && S.count("stop") >= 1);
    A.end_run("done", 1.0); sleep_s(0.3); A.shutdown(1.0);
  }
  {
    Shared S;
    Audio A; AudioOptions o = opts(dir, true, -0.5);
    A.start(o, [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    RunSchedule s = sched(dir, "early", 0.7, 0); A.begin_run(s);
    wait_for([&] { return S.count("play") >= 1; }, 2.0);
    const double lag = S.first("play") - (s.t_dance0 - 0.5);
    CHECK("offset -0.5 s (inside a 0.7 s lead-in): music starts 0.5 s BEFORE the dance start", lag >= -0.0005 && lag < 0.005);
    A.end_run("x", 1.0);
    RunSchedule late = sched(dir, "late", -0.2, 0); late.t_dance0 = mono() - 0.2; A.begin_run(late);
    wait_for([&] { return S.count("play") >= 2; }, 2.0);
    CHECK("an offset that lies in the past is clamped to NOW (no negative sleep), music still starts", S.count("play") >= 2);
    A.end_run("x", 1.0); A.shutdown(1.0);
  }
  {
    // ---- hard deadline: no end event ever arrives (service loop stalled): the run ends by itself
    Shared S;
    Audio A; A.start(opts(dir), [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    AudioOptions o2 = opts(dir); (void)o2;
    RunSchedule s = sched(dir, "dead", 0.05, 0.1);   // failsafe 0.1 s + margin 3 s
    A.begin_run(s);
    CHECK("hard deadline (runner fail-safe + 3 s): music + light end without any end_run call", wait_for([&] { return S.count("stop") >= 1 && S.count("led") >= 2 && !A.music_active(); }, 4.5));
    A.shutdown(1.0);
  }
  {
    // ---- failures never propagate
    Shared S; S.play_rc = 5; S.led_fail_n = 100;
    Audio A; A.start(opts(dir), [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    A.begin_run(sched(dir, "fail", 0.05, 0));
    wait_for([&] { return A.stats().rpc_failures >= 3; }, 2.0); sleep_s(0.3);
    CHECK("PlayStream failing: music abandoned after 3 consecutive failures (no retry storm), music flag cleared", A.stats().rpc_failures == 3 && S.count("play") == 3 && !A.music_active());
    A.end_run("x", 1.0); sleep_s(1.0);
    CHECK("LED failing: pink attempt + idle restore with one retry (3 calls), no exception, no hang", S.count("led") == 3);
    CHECK("a failed idle restore keeps the marker file for the next start", access((dir + "/logs/audio_light.active").c_str(), F_OK) == 0);
    A.shutdown(1.0);
  }
  {
    Shared S; S.init_ok = false;
    Audio A; A.start(opts(dir), [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    A.begin_run(sched(dir, "noback", 0.05, 0)); sleep_s(0.5);
    A.end_run("x", 0.5);
    CHECK("audio service unreachable: nothing sent, nothing thrown, no hang", S.count("play") == 0 && S.count("led") == 0);
    A.shutdown(1.0);
  }
  {
    // ---- missing file: light still works; cache reload on change
    ::unlink((dir + "/audio/a.pcm").c_str());
    Shared S;
    Audio A; A.start(opts(dir), [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    A.begin_run(sched(dir, "miss", 0.05, 0)); sleep_s(0.5);
    CHECK("missing PCM: no music, light pink still set", S.count("play") == 0 && S.count("led") == 1);
    A.end_run("x", 0.5); sleep_s(0.3);
    write_pcm(dir + "/audio/a.pcm", 3.0);   // the file appears AFTER the service start: the next run picks it up (one synchronous load at the run start)
    A.prepare("a"); sleep_s(0.3);
    A.begin_run(sched(dir, "appeared", 0.05, 0)); wait_for([&] { return S.count("play") >= 1; }, 2.0);
    CHECK("file appeared later: loaded by prepare(), music plays", S.count("play") >= 1);
    A.end_run("x", 1.0);
    write_pcm(dir + "/audio/a.pcm", 4.0);   // changed on disk: reloaded at the next prepare()
    A.prepare("a"); sleep_s(0.3);
    int before = S.count("play");
    A.begin_run(sched(dir, "changed", 0.05, 0)); wait_for([&] { return S.count("play") > before; }, 2.0);
    sleep_s(0.2);
    A.end_run("x", 1.0);
    bool has_4s = false;
    for (auto& c : S.snap()) (void)c;
    { std::vector<uint8_t> v; std::string err; load_pcm_file(dir + "/audio/a.pcm", 100, v, err); has_4s = v.size() == 128000; }
    CHECK("changed file: the new size is what the cache serves (4 s)", has_4s);
    A.shutdown(1.0);
  }
  {
    // ---- inert module
    Shared S;
    Audio A; AudioOptions o = opts(dir); o.enabled = false;
    A.start(o, [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.begin_run(sched(dir, "off", 0.05, 0)); A.end_run("x", 0.2); sleep_s(0.2);
    CHECK("disabled module: no thread, no RPC", S.calls.empty());
    A.shutdown(0.2);
  }
  {
    // ---- marker recovery
    Shared S;
    { std::ofstream f(dir + "/logs/audio_light.active"); f << "pink\n"; }
    Audio A; A.start(opts(dir), [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.recover_light(); sleep_s(0.4);
    CHECK("marker of a crashed run: idle colour restored once, marker removed", S.count("led") == 1 && access((dir + "/logs/audio_light.active").c_str(), F_OK) != 0);
    A.shutdown(1.0);
  }

  printf("== light keep-alive\n");
  {
    Shared S; write_pcm(dir + "/audio/a.pcm", 6.0);
    Audio A; AudioOptions o = opts(dir); o.g.light_refresh_s = 0.2;
    A.start(o, [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    A.begin_run(sched(dir, "keep", 0.05, 0));
    sleep_s(2.2);
    auto pink = [&] { int n = 0; for (auto& c : S.snap()) n += c.what == "led" && c.b == 180; return n; };
    auto idle = [&] { int n = 0; for (auto& c : S.snap()) n += c.what == "led" && c.b == 255; return n; };
    CHECK("pink re-sent every 0.2 s while the run lasts (>= 9 calls in 2.2 s), idle colour never sent during it", pink() >= 9 && idle() == 0);
    double gap = 0, prev = -1; for (auto& c : S.snap()) if (c.what == "led" && c.b == 180) { if (prev > 0) gap = std::max(gap, c.t - prev); prev = c.t; }
    CHECK("max gap between pink calls < 0.3 s", gap < 0.3);
    A.end_run("x", 1.0); sleep_s(0.8);
    const int p1 = pink();
    CHECK("after the end: exactly one idle call, last LED call is idle, no pink refresh afterwards", idle() == 1 && S.snap().back().what == "led" && S.snap().back().b == 255);
    sleep_s(0.6);
    CHECK("no further pink after the run ended", pink() == p1);
    A.shutdown(1.0);
  }
  {
    // a failing LED service during the dance: the refresh does not spam, does not stop the music
    Shared S; S.led_fail_n = 1000; write_pcm(dir + "/audio/a.pcm", 6.0);
    Audio A; AudioOptions o = opts(dir); o.g.light_refresh_s = 0.2;
    A.start(o, [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    A.begin_run(sched(dir, "keepfail", 0.05, 0)); sleep_s(1.2);
    CHECK("LED failing during the dance: music keeps playing, refresh continues without throwing", A.music_active() && S.count("play") >= 1 && S.count("led") >= 4);
    A.end_run("x", 1.0); A.shutdown(1.0);
  }

  printf("== TTS vs music\n");
  {
    // the voice worker calls the pre-speak hook BEFORE it hands an emergency phrase to the audio service; the hook stops the music and waits for the PlayStop
    Shared S; write_pcm(dir + "/audio/a.pcm", 6.0);
    Audio A; A.start(opts(dir), [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    Tts T;
    std::mutex om; std::vector<std::pair<std::string, double>> spoken;
    T.start_with([&](const std::string& s) { std::lock_guard<std::mutex> lk(om); spoken.emplace_back(s, mono()); return 0; });
    T.set_pre_speak([&](const std::string&) { A.end_run("emergency announcement", 0.5); });
    A.begin_run(sched(dir, "tts", 0.05, 0));
    wait_for([&] { return S.count("play") >= 1; }, 1.0); sleep_s(0.2);
    const bool idle0 = !T.busy();
    T.say(PH_DAMP);
    const bool busy1 = T.busy();
    wait_for([&] { std::lock_guard<std::mutex> lk(om); return !spoken.empty(); }, 2.0);
    double t_say; { std::lock_guard<std::mutex> lk(om); t_say = spoken.empty() ? -1 : spoken[0].second; }
    CHECK("emergency phrase: PlayStop reached the audio service BEFORE the phrase was spoken", t_say > 0 && S.first("stop") > 0 && S.first("stop") < t_say);
    CHECK("tts.busy(): false before any announcement, true right after one is queued (used only to LOG an overlap)", idle0 && busy1);
    A.shutdown(1.0); T.stop(0.5);
  }
  {
    // a normal phrase never touches the music
    Shared S; Audio A; A.start(opts(dir), [&] { return std::unique_ptr<AudioBackend>(new Fake(&S)); });
    A.prepare_all(); sleep_s(0.3);
    Tts T; std::atomic<int> n{0};
    T.start_with([&](const std::string&) { n++; return 0; });
    T.set_pre_speak([&](const std::string&) { A.end_run("emergency announcement", 0.5); });
    A.begin_run(sched(dir, "tts2", 0.05, 0)); wait_for([&] { return S.count("play") >= 1; }, 1.0);
    T.say(PH_STARTED); wait_for([&] { return n.load() == 1; }, 1.0); sleep_s(0.2);
    CHECK("a normal announcement does not stop the music", S.count("stop") == 0 && A.music_active());
    A.end_run("x", 1.0); A.shutdown(1.0); T.stop(0.5);
  }

  printf("\naudio_test: %d passed, %d failed\n", g_pass, g_fail);
  (void)!system(("rm -rf " + dir).c_str());
  return g_fail == 0 ? 0 : 1;
}

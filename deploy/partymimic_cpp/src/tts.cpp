#include "pm/tts.hpp"

#include <unitree/robot/g1/audio/g1_audio_client.hpp>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <deque>
#include <map>
#include <algorithm>
#include <mutex>
#include <thread>

#include "pm/util.hpp"

namespace pm {

struct Tts::Impl {
  std::unique_ptr<unitree::robot::g1::AudioClient> audio;
  std::function<int(const std::string&)> speaker;  // test hook (replaces the audio client)
  std::function<void(const std::string&)> pre_speak;  // V2.6.1: emergency phrases only (stop the dance music first)
  std::atomic<bool> in_rpc{false};
  struct Item { std::string text; uint64_t id; bool emergency; };
  std::deque<Item> q;
  std::map<uint64_t, SayStatus> recs;  // last 32 announcements
  std::map<std::string, std::pair<double, uint64_t>> last;  // phrase -> (mono() it was accepted, its id): the de-duplication window
  uint64_t next_id = 1;
  double busy_until = 0, est_s_per_char = 0.30, dedupe_s = 3.0;  // busy_until: estimated end of everything accepted so far (a new announcement is assumed to play after it)
  std::mutex mtx;
  std::condition_variable cv;
  std::thread worker;
  std::atomic<bool> running{false}, enabled{false};
  int volume = 100;
  size_t spoken = 0, queued = 0;
  static constexpr size_t QMAX = 2;
};

Tts::Tts() : impl_(new Impl) {}
Tts::~Tts() { stop(0.5); }  // impl_ (and with it the AudioClient and its DDS entities) is intentionally leaked: a detached worker may still be inside a blocking RPC; never destroyed (DDS lifecycle rule)

static void tts_worker_loop(Tts::Impl& I) {
  for (;;) {
    std::string msg;
    uint64_t id = 0;
    bool emerg = false;
    {
      std::unique_lock<std::mutex> lk(I.mtx);
      I.cv.wait(lk, [&] { return !I.q.empty() || !I.running; });
      if (I.q.empty()) return;  // not running and drained
      msg = I.q.front().text; id = I.q.front().id; emerg = I.q.front().emergency;
      I.q.pop_front();
      I.recs[id].t_rpc_start = mono();
    }
    int rc = 0;
    bool played = false;
    if (emerg && I.pre_speak) { try { I.pre_speak(msg); } catch (...) {} }
    I.in_rpc = true;
    if (I.speaker) {
      rc = I.speaker(msg);
      played = rc == 0;
    } else if (I.audio) {
      try {
        rc = I.audio->TtsMaker(msg.c_str(), 0);
        played = rc == 0;
        if (rc != 0) logf("[tts] TtsMaker rc=%d for \"%s\"", rc, msg.c_str());
      } catch (const std::exception& e) { rc = -1; logf("[tts] TtsMaker failed: %s", e.what()); }
    }
    I.in_rpc = false;
    std::lock_guard<std::mutex> lk(I.mtx);
    SayStatus& r = I.recs[id];
    r.t_rpc_end = mono(); r.rc = rc; r.audio = I.audio != nullptr || (bool)I.speaker; r.rpc_done = true;
    r.est_play_s = played ? tts_char_count(msg) * I.est_s_per_char + 0.3 : 0.0;
    r.est_done = played ? std::max(r.t_rpc_end, I.busy_until) + r.est_play_s : r.t_rpc_end;  // not played (no audio / rejected): nothing to wait for
    if (played) I.busy_until = r.est_done;
    I.spoken++;
  }
}

void Tts::start(bool enabled, int volume, double est_s_per_char) {
  Impl& I = *impl_;
  I.est_s_per_char = est_s_per_char;
  I.enabled = enabled;
  I.volume = volume;
  I.running = true;
  I.worker = std::thread([&I]() {
    if (I.enabled) {
      try {
        I.audio.reset(new unitree::robot::g1::AudioClient());
        I.audio->SetTimeout(5.0f);
        I.audio->Init();
        int rc = I.audio->SetVolume((uint8_t)I.volume);
        logf("[tts] audio service ready (SetVolume(%d) rc=%d)", I.volume, rc);
      } catch (const std::exception& e) {
        logf("[tts] audio client init failed: %s (announcements are logged only)", e.what());
        // V1.8 DDS lifecycle rule (see the DDS lifecycle rules at the top of link.hpp): NO DDS entity of this process is ever destroyed. The AudioClient owns an RPC reader (data_available listener) + writer:
        // it is parked (leaked on purpose, the process ends with _exit), not reset().
        (void)I.audio.release();
      }
    }
    tts_worker_loop(I);
  });
}

void Tts::start_with(std::function<int(const std::string&)> speaker, double est_s_per_char) {
  Impl& I = *impl_;
  I.est_s_per_char = est_s_per_char;
  I.speaker = std::move(speaker);
  I.running = true;
  I.worker = std::thread([&I]() { tts_worker_loop(I); });
}

void Tts::set_dedupe_s(double s) { std::lock_guard<std::mutex> lk(impl_->mtx); impl_->dedupe_s = s; }

void Tts::set_pre_speak(std::function<void(const std::string&)> fn) { std::lock_guard<std::mutex> lk(impl_->mtx); impl_->pre_speak = std::move(fn); }
bool Tts::busy() const { std::lock_guard<std::mutex> lk(impl_->mtx); return !impl_->q.empty() || impl_->in_rpc.load() || mono() < impl_->busy_until; }

size_t Tts::queued_now() const { std::lock_guard<std::mutex> lk(impl_->mtx); return impl_->q.size(); }

uint64_t Tts::say(const std::string& text, bool force) {
  Impl& I = *impl_;
  if (!tts_known(text)) {  // the whitelist is enforced HERE: nothing outside the six phrases is ever spoken (the caller's log line is the record)
    logf("[TTS] (not spoken: \"%s\" is not one of the six announcements)", text.c_str());
    return 0;
  }
  const bool emergency = tts_emergency(text);
  std::lock_guard<std::mutex> lk(I.mtx);
  const double now = mono();
  auto lt = I.last.find(text);
  if (!force && lt != I.last.end() && now - lt->second.first < I.dedupe_s) {  // identical phrase queued / spoken within the window: dropped (the earlier ticket stays valid for the caller)
    logf("[TTS] %s  (duplicate within %.1f s: not repeated)", text.c_str(), I.dedupe_s);
    auto r = I.recs.find(lt->second.second);
    if (r != I.recs.end()) r->second.deduped = true;
    return lt->second.second;
  }
  logf("[TTS] %s%s", text.c_str(), emergency ? "  (emergency: queued ahead, normal announcements purged)" : "");
  if (!I.running) return 0;
  if (force && !emergency) {  // V2.6: a forced phrase (the dance-start announcement) supersedes QUEUED stale normal phrases (检查中 / 舞蹈准备就绪 that were not spoken yet): the safety announcement must not wait behind them
    for (auto it = I.q.begin(); it != I.q.end();) {
      if (!it->emergency) { I.recs[it->id].dropped = true; it = I.q.erase(it); I.queued--; } else ++it;
    }
  }
  if (emergency) {  // an emergency phrase never waits behind a normal one: purge every queued normal phrase, then go first
    for (auto it = I.q.begin(); it != I.q.end();) {
      if (!it->emergency) { I.recs[it->id].dropped = true; it = I.q.erase(it); I.queued--; } else ++it;
    }
  }
  while (I.q.size() >= Impl::QMAX) {  // bounded: the oldest NORMAL entry goes first; only when the queue holds nothing but emergencies the oldest of those
    auto victim = std::find_if(I.q.begin(), I.q.end(), [](const Impl::Item& x) { return !x.emergency; });
    if (victim == I.q.end()) victim = I.q.begin();
    I.recs[victim->id].dropped = true; I.q.erase(victim); I.queued--;
  }
  const uint64_t id = I.next_id++;
  if (emergency) I.q.push_front({text, id, true}); else I.q.push_back({text, id, false});
  I.last[text] = {now, id};
  SayStatus& r = I.recs[id];
  r.known = true; r.t_say = now;
  while (I.recs.size() > 32) I.recs.erase(I.recs.begin());
  I.queued++;
  I.cv.notify_one();
  return id;
}

SayStatus Tts::status(uint64_t id) const {
  Impl& I = *impl_;
  std::lock_guard<std::mutex> lk(I.mtx);
  auto it = I.recs.find(id);
  return it == I.recs.end() ? SayStatus() : it->second;
}

void Tts::stop(double drain_s) {
  Impl& I = *impl_;
  if (!I.worker.joinable()) return;
  double t_end = mono() + drain_s;
  while (mono() < t_end) {
    {
      std::lock_guard<std::mutex> lk(I.mtx);
      if (I.spoken >= I.queued) break;
    }
    sleep_s(0.05);
  }
  {
    std::lock_guard<std::mutex> lk(I.mtx);
    I.running = false;
    I.cv.notify_all();
  }
  // the worker may be inside a blocking RPC (<= timeout): do not hang the exit path for it
  I.worker.detach();
}

}  // namespace pm

#include "pm/config.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <set>

#include "pm/remote.hpp"
#include "pm/version.hpp"
#include "pm/yamlmini.hpp"

namespace pm {
constexpr double CFG_ABS_MAX_RUN_S = 60.0;   // == ABS_MAX_RUN_S (app.hpp); duplicated here to keep this header-light, checked by Site::load as well

bool parse_chord(const std::string& text, uint16_t& bits, std::string& err) {
  static const char* n[16] = {"R1", "L1", "START", "SELECT", "R2", "L2", "F1", "F3", "A", "B", "X", "Y", "UP", "RIGHT", "DOWN", "LEFT"};
  bits = 0;
  size_t p = 0;
  while (p <= text.size()) {
    size_t e = text.find('+', p);
    std::string t = text.substr(p, e == std::string::npos ? std::string::npos : e - p);
    while (!t.empty() && t.front() == ' ') t.erase(t.begin());
    while (!t.empty() && t.back() == ' ') t.pop_back();
    for (auto& c : t) c = (char)toupper((unsigned char)c);
    int idx = -1;
    for (int i = 0; i < 16; i++) if (t == n[i]) idx = i;
    if (idx < 0) { err = "unknown key '" + t + "' in '" + text + "' (keys: R1 L1 START SELECT R2 L2 F1 F3 A B X Y UP RIGHT DOWN LEFT)"; return false; }
    if (bits & (1u << idx)) { err = "key " + t + " twice in '" + text + "'"; return false; }
    bits |= (uint16_t)(1u << idx);
    if (e == std::string::npos) break;
    p = e + 1;
  }
  if (bits == 0) { err = "empty key combination"; return false; }
  return true;
}

const DanceCfg* Config::find(const std::string& name) const { for (auto& d : dances) if (d.name == name) return &d; return nullptr; }
const DanceCfg* Config::first_enabled() const { for (auto& d : dances) if (d.enabled) return &d; return nullptr; }
int Config::n_enabled() const { int n = 0; for (auto& d : dances) n += d.enabled ? 1 : 0; return n; }
const ModeSpec* Config::mode(const std::string& name) const { for (auto& m : modes) if (m.name == name) return &m; return nullptr; }

namespace {
bool valid_name(const std::string& s) {
  if (s.empty() || s.size() > 41 || !isalnum((unsigned char)s[0])) return false;
  for (char c : s) if (!(isalnum((unsigned char)c) || c == '_' || c == '-')) return false;
  return true;
}
bool is_sha(const std::string& s) { if (s.size() != 64) return false; for (char c : s) if (!isxdigit((unsigned char)c) || isupper((unsigned char)c)) return false; return true; }
bool valid_asset_path(const std::string& p) {  // strictly inside assets/, relative, no '..', no absolute, no backslash
  if (p.rfind("assets/", 0) != 0 || p.size() <= 7 || p.find("..") != std::string::npos || p.find('\\') != std::string::npos || p.find("//") != std::string::npos) return false;
  return p.back() != '/';
}
std::string at(const Yaml& y) { return " (line " + std::to_string(y.line) + ")"; }
bool valid_pcm_name(const std::string& n) {  // a plain file name inside audio/: no path, no hidden file, .pcm or .wav
  if (n.empty() || n.size() > 64 || n[0] == '.') return false;
  for (char c : n) if (!(isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.')) return false;
  if (n.find("..") != std::string::npos) return false;
  auto ends = [&](const char* e) { const std::string x = e; return n.size() > x.size() && n.compare(n.size() - x.size(), x.size(), x) == 0; };
  return ends(".pcm") || ends(".wav");
}
// V2.6.1: audio configuration problems are warnings, never errors: the dance must stay usable (music off) whatever is written in the audio block.
void parse_dance_audio(const Yaml& a, const std::string& dance, DanceAudio& out, std::vector<std::string>& warns) {
  DanceAudio x;
  x.pcm = dance + ".pcm";
  auto warn = [&](const std::string& m) { warns.push_back("dance " + dance + ": audio block ignored (music off): " + m + at(a)); };
  if (a.type != Yaml::Map) { warn("`audio` must be a mapping (music, pcm, offset_s, volume)"); return; }
  for (auto& kv : a.map) if (kv.first != "music" && kv.first != "pcm" && kv.first != "offset_s" && kv.first != "volume") { warn("unknown key '" + kv.first + "' (music, pcm, offset_s, volume)"); return; }
  if (const Yaml* v = a.get("music")) { if (!v->as_bool(x.music)) { warn("music must be true|false"); return; } }
  if (const Yaml* v = a.get("pcm")) { std::string s; if (!v->as_str(s) || !valid_pcm_name(s)) { warn("pcm must be a plain file name ending in .pcm or .wav (stored in audio/, no path)"); return; } x.pcm = s; }
  if (!valid_pcm_name(x.pcm)) { warn("default pcm name '" + x.pcm + "' is not a valid file name: give `pcm:`"); return; }
  if (const Yaml* v = a.get("offset_s")) { double d; if (!v->as_num(d) || !(d >= -5.0 && d <= 30.0)) { warn("offset_s must be a number in [-5, 30] seconds"); return; } x.offset_s = d; }
  if (const Yaml* v = a.get("volume")) { double d; if (!v->as_num(d) || !(d >= 0 && d <= 100) || d != (int)d) { warn("volume must be an integer in [0, 100]"); return; } x.volume = (int)d; }
  out = x;
}
void parse_global_audio(const Yaml& a, AudioGlobal& out, std::vector<std::string>& warns) {
  AudioGlobal x;
  auto warn = [&](const std::string& m) { warns.push_back("audio: block ignored (defaults used): " + m + at(a)); };
  if (a.type == Yaml::Null) return;
  if (a.type != Yaml::Map) { warn("`audio` must be a mapping (light, idle_color)"); return; }
  for (auto& kv : a.map) if (kv.first != "light" && kv.first != "idle_color" && kv.first != "light_refresh_s" && kv.first != "stream_chunk_s" && kv.first != "stream_lead_s") { warn("unknown key '" + kv.first + "' (light, idle_color, light_refresh_s, stream_chunk_s, stream_lead_s)"); return; }
  if (const Yaml* v = a.get("light")) { if (!v->as_bool(x.light)) { warn("light must be true|false"); return; } }
  if (const Yaml* v = a.get("idle_color")) {
    if (v->type != Yaml::Seq || v->seq.size() != 3) { warn("idle_color must be [R, G, B]"); return; }
    for (int i = 0; i < 3; i++) { double d; if (!v->seq[(size_t)i].as_num(d) || !(d >= 0 && d <= 255) || d != (int)d) { warn("idle_color values must be integers in [0, 255]"); return; } x.idle_rgb[i] = (int)d; }
  }
  if (const Yaml* v = a.get("light_refresh_s")) { double d; if (!v->as_num(d) || !(d >= 0.2 && d <= 10.0)) { warn("light_refresh_s must be in [0.2, 10] s"); return; } x.light_refresh_s = d; }
  if (const Yaml* v = a.get("stream_chunk_s")) { double d; if (!v->as_num(d) || !(d >= 0.1 && d <= 2.0)) { warn("stream_chunk_s must be in [0.1, 2] s"); return; } x.chunk_s = d; }
  if (const Yaml* v = a.get("stream_lead_s")) { double d; if (!v->as_num(d) || !(d >= 0.5 && d <= 5.0)) { warn("stream_lead_s must be in [0.5, 5] s"); return; } x.lead_s = d; }
  if (x.lead_s < x.chunk_s) { warn("stream_lead_s must be >= stream_chunk_s"); return; }
  out = x;
}
}  // namespace

Config Config::parse(const std::string& text, const std::string& label) {
  Config c;
  c.path = label;
  c.file_sha256 = sha256_hex(text.data(), text.size());
  auto bad = [&](const std::string& m) { if (c.err.empty()) c.err = label + ": " + m; };
  Yaml y;
  std::string e;
  if (!Yaml::parse(text, y, e)) { bad("YAML error: " + e); return c; }
  if (y.type != Yaml::Map) { bad("the top level must be a mapping"); return c; }
  static const std::set<std::string> top = {"framework", "package", "keys", "dances", "modes", "runtime", "audio"};
  for (auto& kv : y.map) if (!top.count(kv.first)) bad("unknown top-level key '" + kv.first + "'" + at(kv.second));
  if (!c.err.empty()) return c;
  auto scalar = [&](const Yaml& m, const char* k, std::string& out, bool required) {
    const Yaml* v = m.get(k);
    if (!v || v->type == Yaml::Null) { if (required) bad(std::string("missing '") + k + "'" + at(m)); return false; }
    if (!v->as_str(out)) { bad(std::string("'") + k + "' must be a scalar" + at(*v)); return false; }
    return true;
  };
  scalar(y, "framework", c.framework, true);
  if (c.err.empty() && c.framework != PM_VERSION) bad("framework '" + c.framework + "' != this executable's " + PM_VERSION + " (config.yaml of another framework version: regenerate the package)");
  scalar(y, "package", c.package, false);
  // ---- keys
  c.prepare_keys = COMBO_PREPARE;
  if (const Yaml* k = y.get("keys")) {
    if (k->type != Yaml::Map) bad("'keys' must be a mapping" + at(*k));
    else for (auto& kv : k->map) if (kv.first != "prepare") bad("unknown key binding '" + kv.first + "' (only `prepare` is configurable" + (kv.first == "go" ? "; V2.6: there is no global execute key any more - every dance has its own `trigger` chord" : "") + "; START x2 and L2+B are fixed protections)" + at(kv.second));
    std::string g;
    if (c.err.empty() && k->get("prepare") && scalar(*k, "prepare", g, false)) { c.prepare_text = g; if (!parse_chord(g, c.prepare_keys, e)) bad("keys.prepare: " + e); }
  }
  // ---- runtime
  if (const Yaml* r = y.get("runtime")) {
    if (r->type != Yaml::Map && r->type != Yaml::Null) bad("'runtime' must be a mapping" + at(*r));
    else for (auto& kv : r->map) {
      std::vector<std::string> vals;
      if (kv.second.type == Yaml::Scalar) vals.push_back(kv.second.s);
      else if (kv.second.type == Yaml::Seq) { for (auto& el : kv.second.seq) { std::string s; if (!el.as_str(s)) bad("runtime." + kv.first + ": list elements must be scalars" + at(el)); vals.push_back(s); } }
      else { bad("runtime." + kv.first + ": needs a scalar or a list" + at(kv.second)); continue; }
      c.runtime.m[kv.first] = vals;
    }
  }
  // ---- modes
  const Yaml* ms = y.get("modes");
  if (!ms || ms->type != Yaml::Seq || ms->seq.empty()) bad("'modes' must be a non-empty list");
  else for (auto& m : ms->seq) {
    if (m.type != Yaml::Map) { bad("every mode must be a mapping" + at(m)); continue; }
    for (auto& kv : m.map) if (kv.first != "name" && kv.first != "ref" && kv.first != "run_s" && kv.first != "desc" && kv.first != "validated") bad("unknown mode key '" + kv.first + "'" + (kv.first == "voice" ? " (V2.5: only six fixed phrases are spoken; there is no `voice` key any more)" : "") + at(kv.second));
    ModeSpec s;
    std::string rs, ev;
    scalar(m, "name", s.name, true); scalar(m, "ref", s.ref_mode, true); scalar(m, "run_s", rs, true); scalar(m, "desc", s.desc, false);
    if (!c.err.empty()) continue;
    if (!valid_name(s.name)) bad("bad mode name '" + s.name + "'" + at(m));
    if (c.mode(s.name)) bad("duplicate mode '" + s.name + "'" + at(m));
    if (s.ref_mode != "paused" && s.ref_mode != "running" && s.ref_mode != "check") bad("mode " + s.name + ": ref must be paused|running|check" + at(m));
    s.check_only = s.ref_mode == "check";
    if (s.check_only) s.ref_mode = "paused";
    if (rs == "dance") s.dance_window = true;
    else { char* en = nullptr; s.run_s = strtod(rs.c_str(), &en); if (en == rs.c_str() || *en || !(s.run_s > 0 && s.run_s <= CFG_ABS_MAX_RUN_S)) bad("mode " + s.name + ": run_s must be `dance` or a number in (0, 60]" + at(m)); }
    if (const Yaml* v = m.get("validated")) { bool b = false; if (v->as_bool(b)) s.validated = b; else bad("mode " + s.name + ": validated must be true|false" + at(*v)); }
    if (c.err.empty()) c.modes.push_back(s);
  }
  // ---- dances
  const Yaml* ds = y.get("dances");
  if (!ds || ds->type != Yaml::Seq || ds->seq.empty()) bad("'dances' must be a non-empty list");
  else if (ds->seq.size() > 16) bad("at most 16 dances");
  else for (auto& d : ds->seq) {
    if (d.type != Yaml::Map) { bad("every dance must be a mapping" + at(d)); continue; }
    static const std::set<std::string> dk = {"name", "trigger", "enabled", "experimental", "run_s", "onnx", "params", "motion", "sha256", "audio"};
    for (auto& kv : d.map) if (!dk.count(kv.first)) bad("unknown dance key '" + kv.first + "'" + (kv.first == "load" ? " (V2.6: `load` was renamed `trigger`; F1+F3 is `keys.prepare`)" : "") + at(kv.second));
    DanceCfg x;
    std::string rs;
    scalar(d, "name", x.name, true); scalar(d, "run_s", rs, true);
    if (!c.err.empty()) continue;
    x.onnx = "assets/" + x.name + "/policy.onnx"; x.params = "assets/" + x.name + "/policy_params.txt"; x.motion = "assets/" + x.name + "/motion.bin";   // default model paths (V2.6-AV): override with onnx / params / motion
    scalar(d, "onnx", x.onnx, false); scalar(d, "params", x.params, false); scalar(d, "motion", x.motion, false);
    if (!c.err.empty()) continue;
    if (!valid_name(x.name)) { bad("bad dance name '" + x.name + "' (letters, digits, _ and -)" + at(d)); continue; }
    if (c.find(x.name)) { bad("duplicate dance '" + x.name + "'" + at(d)); continue; }
    for (const char* bk : {"enabled", "experimental"}) if (const Yaml* v = d.get(bk)) { bool b = false; if (!v->as_bool(b)) { bad("dance " + x.name + ": " + bk + " must be true|false" + at(*v)); break; } (std::string(bk) == "enabled" ? x.enabled : x.experimental) = b; }
    if (!c.err.empty()) continue;
    if (d.get("trigger")) { scalar(d, "trigger", x.trigger_text, true); if (!c.err.empty()) continue; if (!parse_chord(x.trigger_text, x.trigger_keys, e)) { bad("dance " + x.name + ": trigger: " + e + at(d)); continue; } }
    else if (x.enabled) { bad("dance " + x.name + ": an enabled dance needs a `trigger` chord (L1+A, L1+B, L1+X, L1+Y, R1+A, R1+B, R1+X or R1+Y)" + at(d)); continue; }
    { char* en = nullptr; x.run_s = strtod(rs.c_str(), &en); if (en == rs.c_str() || *en || !(x.run_s > 0 && x.run_s <= CFG_ABS_MAX_RUN_S)) { bad("dance " + x.name + ": run_s must be a number in (0, 60]" + at(d)); continue; } }
    for (const std::string* p : {&x.onnx, &x.params, &x.motion}) if (!valid_asset_path(*p)) { bad("dance " + x.name + ": path '" + *p + "' must be a relative path under assets/ (no '..')" + at(d)); break; }
    if (!c.err.empty()) continue;
    if (const Yaml* sh = d.get("sha256")) {   // optional explicit override; normally the hashes come from assets/manifest.sha256 (Config::load)
      if (sh->type != Yaml::Map) { bad("dance " + x.name + ": 'sha256' must be a mapping (onnx, params, motion)" + at(*sh)); continue; }
      for (auto& kv : sh->map) if (kv.first != "onnx" && kv.first != "params" && kv.first != "motion") bad("dance " + x.name + ": unknown sha256 key '" + kv.first + "'" + at(kv.second));
      scalar(*sh, "onnx", x.sha_onnx, true); scalar(*sh, "params", x.sha_params, true); scalar(*sh, "motion", x.sha_motion, true);
      if (!c.err.empty()) continue;
      for (const std::string* h : {&x.sha_onnx, &x.sha_params, &x.sha_motion}) if (!is_sha(*h)) { bad("dance " + x.name + ": sha256 must be 64 lowercase hex characters" + at(*sh)); break; }
    }
    if (const Yaml* au = d.get("audio")) parse_dance_audio(*au, x.name, x.audio, c.warnings);
    if (c.err.empty()) c.dances.push_back(x);
  }
  if (!c.err.empty()) return c;
  if (const Yaml* au = y.get("audio")) parse_global_audio(*au, c.audio, c.warnings);
  // ---- key bindings: protections stay reachable and unambiguous. ALL configured chords are checked (also of disabled dances: enabling one later must never create a conflict).
  const uint16_t DAMP = COMBO_DAMP;
  if (c.n_enabled() == 0) bad("no dance is enabled (every dance has `enabled: false`)");
  std::vector<std::pair<std::string, uint16_t>> all = {{"keys.prepare", c.prepare_keys}};
  for (auto& d : c.dances) if (d.trigger_keys) all.push_back({"dance " + d.name + " trigger", d.trigger_keys});
  for (auto& a : all) {
    if (a.second & K_START) bad(a.first + ": START is reserved for the double-click hand-back (protection)");
    if ((a.second & DAMP) == DAMP) bad(a.first + ": must not contain L2+B (emergency PASSIVE chord)");
    if (__builtin_popcount(a.second) < 2) bad(a.first + ": a chord needs at least two keys (a single key is pressed by accident)");
  }
  for (size_t i = 0; i < all.size(); i++) for (size_t j = i + 1; j < all.size(); j++) {
    const uint16_t a = all[i].second, b = all[j].second;
    if ((a & b) == a || (a & b) == b) bad(all[i].first + " and " + all[j].first + " are the same or one is contained in the other (ambiguous chords)");
  }
  // ---- cross-field checks that need the runtime section
  double max_run = 12.0;
  if (c.runtime.has("max_run_s")) max_run = c.runtime.num("max_run_s", 12.0);
  for (auto& d : c.dances) if (d.run_s > max_run + 1e-9) bad("dance " + d.name + ": run_s " + std::to_string(d.run_s) + " > runtime.max_run_s " + std::to_string(max_run) + " (raise runtime.max_run_s, ceiling 60)");
  return c;
}

// assets/manifest.sha256 (sha256sum format, "<hash>  <path relative to the package root>"): the INTERNAL model-integrity list. The package ships it filled; the user never edits it.
// A dance whose files are not listed yet (a dance copied in later) is appended automatically the first time the package starts with it (trust on first use); a listed file whose hash changed is refused.
Config Config::load(const std::string& path, const std::string& root_in) {
  std::string text;
  if (!read_file(path, text)) { Config c; c.path = path; c.err = "cannot read " + path; return c; }
  Config c = parse(text, path);
  if (!c.ok()) return c;
  std::string root = root_in;
  if (root.empty()) { const size_t k = path.find_last_of('/'); root = k == std::string::npos ? "." : path.substr(0, k); }
  const std::string mpath = root + "/assets/manifest.sha256";
  std::map<std::string, std::string> man;
  std::string mt;
  if (read_file(mpath, mt)) {
    size_t p = 0;
    while (p < mt.size()) {
      size_t e = mt.find('\n', p); if (e == std::string::npos) e = mt.size();
      const std::string ln = mt.substr(p, e - p); p = e + 1;
      if (ln.size() > 66 && is_sha(ln.substr(0, 64))) { size_t q = 64; while (q < ln.size() && (ln[q] == ' ' || ln[q] == '*')) q++; man[ln.substr(q)] = ln.substr(0, 64); }
    }
  }
  bool added = false;
  for (auto& d : c.dances) {
    if (!d.enabled) continue;
    struct { const std::string* rel; std::string* sha; } fs[] = {{&d.onnx, &d.sha_onnx}, {&d.params, &d.sha_params}, {&d.motion, &d.sha_motion}};
    for (auto& f : fs) {
      if (!f.sha->empty()) continue;
      auto it = man.find(*f.rel);
      if (it != man.end()) { *f.sha = it->second; continue; }
      std::string h;
      if (!sha256_file(root + "/" + *f.rel, h)) continue;   // missing file: the integrity check reports it
      *f.sha = h; man[*f.rel] = h; added = true;
      c.warnings.push_back("assets/manifest.sha256: " + *f.rel + " was not listed: added automatically");
    }
  }
  if (added) {
    std::string out;
    for (auto& kv : man) out += kv.second + "  " + kv.first + "\n";
    write_atomic(mpath, out);   // best effort (a read-only installation simply keeps the in-memory values)
  }
  return c;
}

}  // namespace pm

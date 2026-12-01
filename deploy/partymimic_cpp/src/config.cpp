#include "pm/config.hpp"

#include <algorithm>
#include <cctype>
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
  static const std::set<std::string> top = {"framework", "package", "keys", "dances", "modes", "runtime"};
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
    static const std::set<std::string> dk = {"name", "trigger", "enabled", "experimental", "run_s", "onnx", "params", "motion", "sha256"};
    for (auto& kv : d.map) if (!dk.count(kv.first)) bad("unknown dance key '" + kv.first + "'" + (kv.first == "load" ? " (V2.6: `load` was renamed `trigger`; F1+F3 is `keys.prepare`)" : "") + at(kv.second));
    DanceCfg x;
    std::string rs;
    scalar(d, "name", x.name, true); scalar(d, "run_s", rs, true); scalar(d, "onnx", x.onnx, true); scalar(d, "params", x.params, true); scalar(d, "motion", x.motion, true);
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
    const Yaml* sh = d.get("sha256");
    if (!sh || sh->type != Yaml::Map) { bad("dance " + x.name + ": 'sha256' mapping (onnx, params, motion) is required" + at(d)); continue; }
    for (auto& kv : sh->map) if (kv.first != "onnx" && kv.first != "params" && kv.first != "motion") bad("dance " + x.name + ": unknown sha256 key '" + kv.first + "'" + at(kv.second));
    scalar(*sh, "onnx", x.sha_onnx, true); scalar(*sh, "params", x.sha_params, true); scalar(*sh, "motion", x.sha_motion, true);
    if (!c.err.empty()) continue;
    for (const std::string* h : {&x.sha_onnx, &x.sha_params, &x.sha_motion}) if (!is_sha(*h)) { bad("dance " + x.name + ": sha256 must be 64 lowercase hex characters" + at(*sh)); break; }
    if (c.err.empty()) c.dances.push_back(x);
  }
  if (!c.err.empty()) return c;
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

Config Config::load(const std::string& path) {
  std::string text;
  if (!read_file(path, text)) { Config c; c.path = path; c.err = "cannot read " + path; return c; }
  return parse(text, path);
}

}  // namespace pm

#include "pm/yamlmini.hpp"

#include <cctype>
#include <cstdlib>
#include <set>

namespace pm {
namespace {
struct Ln { int indent; std::string text; int no; };

bool fail(std::string& err, int no, const std::string& m) { err = "line " + std::to_string(no) + ": " + m; return false; }

// strip a trailing comment (a '#' at the start or preceded by whitespace, outside quotes) and trailing spaces
std::string strip_comment(const std::string& s) {
  char q = 0;
  for (size_t i = 0; i < s.size(); i++) {
    char c = s[i];
    if (q) { if (c == '\\' && q == '"' && i + 1 < s.size()) i++; else if (c == q) q = 0; continue; }
    if (c == '"' || c == '\'') { if (i == 0 || s[i - 1] == ' ' || s[i - 1] == ':' || s[i - 1] == '[' || s[i - 1] == ',' || s[i - 1] == '-') q = c; continue; }
    if (c == '#' && (i == 0 || s[i - 1] == ' ')) { std::string r = s.substr(0, i); while (!r.empty() && r.back() == ' ') r.pop_back(); return r; }
  }
  std::string r = s;
  while (!r.empty() && (r.back() == ' ' || r.back() == '\r')) r.pop_back();
  return r;
}

bool scalar_of(const std::string& raw, int no, Yaml& y, std::string& err) {
  std::string t = raw;
  y.type = Yaml::Scalar; y.line = no;
  if (t.empty()) { y.type = Yaml::Null; return true; }
  if (t[0] == '"' || t[0] == '\'') {
    const char q = t[0];
    std::string out;
    size_t i = 1;
    for (; i < t.size(); i++) {
      if (t[i] == '\\' && q == '"' && i + 1 < t.size()) { char n = t[++i]; out += n == 'n' ? '\n' : n == 't' ? '\t' : n; continue; }
      if (t[i] == q) { if (q == '\'' && i + 1 < t.size() && t[i + 1] == '\'') { out += '\''; i++; continue; } break; }
      out += t[i];
    }
    if (i >= t.size()) return fail(err, no, "unterminated quoted string");
    if (i + 1 != t.size()) return fail(err, no, "unexpected text after the closing quote");
    y.s = out; y.quoted = true;
    return true;
  }
  if (t[0] == '&' || t[0] == '*' || t[0] == '!' || t[0] == '|' || t[0] == '>' || t[0] == '{' || t[0] == '%' || t[0] == '@' || t[0] == '`')
    return fail(err, no, std::string("unsupported YAML construct '") + t[0] + "' (anchors, tags, block scalars and flow maps are not supported)");
  if (t == "~" || t == "null") { y.type = Yaml::Null; return true; }
  y.s = t;
  return true;
}

bool flow_seq(const std::string& t, int no, Yaml& y, std::string& err) {
  if (t.back() != ']') return fail(err, no, "flow sequence must end with ']' on the same line");
  y.type = Yaml::Seq; y.line = no;
  std::string body = t.substr(1, t.size() - 2), cur;
  std::vector<std::string> parts;
  char q = 0;
  for (char c : body) {
    if (q) { cur += c; if (c == q) q = 0; continue; }
    if (c == '"' || c == '\'') { q = c; cur += c; continue; }
    if (c == '[' || c == '{') return fail(err, no, "nested flow collections are not supported");
    if (c == ',') { parts.push_back(cur); cur.clear(); continue; }
    cur += c;
  }
  parts.push_back(cur);
  for (auto& p : parts) {
    size_t b = p.find_first_not_of(' '), e = p.find_last_not_of(' ');
    std::string x = b == std::string::npos ? "" : p.substr(b, e - b + 1);
    if (x.empty()) { if (parts.size() == 1) break; return fail(err, no, "empty element in flow sequence"); }
    Yaml el;
    if (!scalar_of(x, no, el, err)) return false;
    y.seq.push_back(el);
  }
  return true;
}

bool value_of(const std::string& t, int no, Yaml& y, std::string& err) {
  if (!t.empty() && t[0] == '[') return flow_seq(t, no, y, err);
  return scalar_of(t, no, y, err);
}

// split "key: rest" (the ':' must be followed by space or end); returns false when the line is not a mapping entry
bool split_key(const std::string& s, std::string& key, std::string& rest) {
  char q = 0;
  for (size_t i = 0; i < s.size(); i++) {
    char c = s[i];
    if (q) { if (c == q) q = 0; continue; }
    if (c == '"' || c == '\'') { if (i == 0) q = c; continue; }
    if (c == ':' && (i + 1 == s.size() || s[i + 1] == ' ')) {
      key = s.substr(0, i);
      while (!key.empty() && key.back() == ' ') key.pop_back();
      if (key.size() >= 2 && (key[0] == '"' || key[0] == '\'') && key.back() == key[0]) key = key.substr(1, key.size() - 2);
      size_t b = s.find_first_not_of(' ', i + 1);
      rest = b == std::string::npos ? "" : s.substr(b);
      return !key.empty();
    }
  }
  return false;
}

struct P {
  std::vector<Ln> L;
  size_t i = 0;
  std::string err;

  bool block(int indent, Yaml& out);
  bool map_entries(int indent, Yaml& out, const std::string* first_key, const std::string* first_rest, int first_no);
  bool seq_items(int indent, Yaml& out);
};

bool P::map_entries(int indent, Yaml& out, const std::string* first_key, const std::string* first_rest, int first_no) {
  out.type = Yaml::Map; out.line = first_no ? first_no : L[i].no;
  std::set<std::string> seen;
  bool use_first = first_key != nullptr;
  while (use_first || (i < L.size() && L[i].indent == indent)) {
    std::string key, rest; int no;
    if (use_first) { key = *first_key; rest = *first_rest; no = first_no; use_first = false; }
    else {
      no = L[i].no;
      if (L[i].text.rfind("- ", 0) == 0 || L[i].text == "-") return fail(err, no, "a sequence item where a 'key: value' entry was expected (mixed list / mapping at one level)");
      if (!split_key(L[i].text, key, rest)) return fail(err, no, "expected 'key: value'");
      i++;
    }
    if (!seen.insert(key).second) return fail(err, no, "duplicate key '" + key + "'");
    Yaml v;
    if (!rest.empty()) {
      if (!value_of(rest, no, v, err)) return false;
      if (i < L.size() && L[i].indent > indent) return fail(err, L[i].no, "unexpected indented content after a scalar value");
    } else if (i < L.size() && L[i].indent > indent) {
      if (!block(L[i].indent, v)) return false;
    } else if (i < L.size() && L[i].indent == indent && (L[i].text.rfind("- ", 0) == 0 || L[i].text == "-")) {  // "key:" followed by a sequence at the SAME indent (common YAML style)
      if (!seq_items(indent, v)) return false;
    } else { v.type = Yaml::Null; v.line = no; }
    out.map.emplace_back(key, v);
  }
  if (i < L.size() && L[i].indent > indent) return fail(err, L[i].no, "bad indentation");
  return true;
}

bool P::seq_items(int indent, Yaml& out) {
  out.type = Yaml::Seq; out.line = L[i].no;
  while (i < L.size() && L[i].indent == indent && (L[i].text.rfind("- ", 0) == 0 || L[i].text == "-")) {
    const int no = L[i].no;
    std::string rest = L[i].text == "-" ? "" : L[i].text.substr(2);
    size_t b = rest.find_first_not_of(' ');
    rest = b == std::string::npos ? "" : rest.substr(b);
    const int inner = indent + 2 + (int)(L[i].text.size() > 2 ? (L[i].text.find_first_not_of(' ', 1) - 2) : 0);  // column of the item content
    i++;
    Yaml el;
    std::string key, krest;
    if (rest.empty()) {
      if (i < L.size() && L[i].indent > indent) { if (!block(L[i].indent, el)) return false; }
      else { el.type = Yaml::Null; el.line = no; }
    } else if (rest[0] != '[' && rest[0] != '"' && rest[0] != '\'' && split_key(rest, key, krest)) {  // "- key: value" starts a mapping whose further keys sit at column `inner`
      if (i < L.size() && L[i].indent > indent && L[i].indent != inner) return fail(err, L[i].no, "list-item mapping keys must line up with the first key");
      if (!map_entries(inner, el, &key, &krest, no)) return false;
    } else {
      if (!value_of(rest, no, el, err)) return false;
    }
    out.seq.push_back(el);
  }
  if (i < L.size() && L[i].indent > indent) return fail(err, L[i].no, "bad indentation");
  return true;
}

bool P::block(int indent, Yaml& out) {
  if (i >= L.size()) { out.type = Yaml::Null; return true; }
  if (L[i].text.rfind("- ", 0) == 0 || L[i].text == "-") return seq_items(indent, out);
  return map_entries(indent, out, nullptr, nullptr, 0);
}
}  // namespace

const Yaml* Yaml::get(const std::string& key) const {
  if (type != Map) return nullptr;
  for (auto& kv : map) if (kv.first == key) return &kv.second;
  return nullptr;
}
bool Yaml::as_str(std::string& out) const { if (type != Scalar) return false; out = s; return true; }
bool Yaml::as_num(double& out) const {
  if (type != Scalar || quoted || s.empty()) return false;
  char* e = nullptr;
  double v = strtod(s.c_str(), &e);
  if (e == s.c_str() || *e != '\0') return false;
  out = v;
  return true;
}
bool Yaml::as_bool(bool& out) const {
  if (type != Scalar || quoted) return false;
  std::string t;
  for (char c : s) t += (char)tolower((unsigned char)c);
  if (t == "true" || t == "yes" || t == "on" || t == "1") { out = true; return true; }
  if (t == "false" || t == "no" || t == "off" || t == "0") { out = false; return true; }
  return false;
}

bool Yaml::parse(const std::string& text, Yaml& root, std::string& err) {
  P p;
  int no = 0;
  size_t pos = 0;
  while (pos <= text.size()) {
    size_t e = text.find('\n', pos);
    std::string raw = text.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
    pos = e == std::string::npos ? text.size() + 1 : e + 1;
    no++;
    if (raw.find('\t') != std::string::npos) { size_t t = raw.find('\t'); if (raw.find_first_not_of(" \t") == t || raw.substr(0, t).find_first_not_of(' ') == std::string::npos) return fail(err, no, "tab indentation is not allowed (use spaces)"); }
    if (no == 1 && raw.rfind("\xEF\xBB\xBF", 0) == 0) raw = raw.substr(3);
    std::string t = strip_comment(raw);
    size_t b = t.find_first_not_of(' ');
    if (b == std::string::npos) continue;
    if (t.substr(b) == "---" || t.substr(b) == "...") { if (!p.L.empty() || t.substr(b) == "...") return fail(err, no, "multiple documents / document markers are not supported"); continue; }
    p.L.push_back({(int)b, t.substr(b), no});
  }
  if (p.L.empty()) { root.type = Yaml::Null; return true; }
  if (p.L[0].indent != 0) return fail(err, p.L[0].no, "the document must start at column 0");
  if (!p.block(0, root)) { err = p.err; return false; }
  if (p.i < p.L.size()) return fail(err, p.L[p.i].no, "unexpected content (bad indentation?)");
  return true;
}

}  // namespace pm

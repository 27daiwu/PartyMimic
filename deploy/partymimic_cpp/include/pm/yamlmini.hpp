// Strict minimal YAML-subset parser (no yaml-cpp on the robot). Supported: block mappings, block sequences (of scalars or of mappings), one-line flow sequences of scalars
// `[a, b]`, comments, quoted / unquoted scalars. Everything else (tabs, anchors, tags, block scalars | >, flow maps, multi-document, duplicate keys, bad indentation) is a
// parse error with the line number: a config file is never half-understood.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace pm {

struct Yaml {
  enum Type { Null, Scalar, Map, Seq } type = Null;
  std::string s;                                   // Scalar
  bool quoted = false;                             // Scalar was quoted (always a string)
  std::vector<std::pair<std::string, Yaml>> map;   // Map (file order)
  std::vector<Yaml> seq;                           // Seq
  int line = 0;

  const Yaml* get(const std::string& key) const;   // Map member or nullptr
  bool is_scalar() const { return type == Scalar; }
  // scalar accessors: return false (and leave out untouched) when this is not a scalar / not a number
  bool as_str(std::string& out) const;
  bool as_num(double& out) const;
  bool as_bool(bool& out) const;                   // true|false|yes|no|on|off|1|0
  // parse `text` (a whole file). On failure returns false and sets err ("line N: ...").
  static bool parse(const std::string& text, Yaml& root, std::string& err);
};

}  // namespace pm

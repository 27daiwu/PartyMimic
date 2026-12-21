// DEV PC ONLY: actions of the C++ policy stack on 3 deterministic synthetic robot states (for the packager's C++ <-> Python-replica parity check).
// usage: golden_actions <policy_params.txt> <motion.bin> <policy.onnx>   -> one JSON line {"states": [...], "actions": [[29 floats] x 3]}
#include <cmath>
#include <cstdio>
#include "pm/policy.hpp"
using namespace pm;
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: golden_actions params.txt motion.bin policy.onnx\n"); return 2; }
  Params p; Motion m; std::string err;
  if (!Params::load(argv[1], p, err) || !Motion::load(argv[2], m, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
  PolicyStack ps(p, m, argv[3], 2);
  auto gs = [&](int k) {
    RobotSample s;
    for (int i = 0; i < N; i++) { s.q[i] = (float)(p.default_pos[i] + 0.05 * std::sin(0.7 * i + 1.3 * k)); s.dq[i] = (float)(0.5 * std::cos(0.37 * i + k)); }
    double w = 1.0, x = 0.02 * (k + 1), y = -0.03, z = 0.01 * k, n = std::sqrt(w * w + x * x + y * y + z * z);
    s.quat = {(float)(w / n), (float)(x / n), (float)(y / n), (float)(z / n)};
    s.gyro = {(float)(0.1 * std::sin((double)k)), (float)(0.2 * std::cos((double)k)), (float)(-0.05 * k)};
    return s;
  };
  ps.reset(gs(0), false);
  printf("{\"actions\":[");
  for (int k = 0; k < 3; k++) { PolicyOut o = ps.tick(gs(k)); printf("%s[", k ? "," : ""); for (int i = 0; i < N; i++) printf("%s%.9g", i ? "," : "", (double)o.action[i]); printf("]"); }
  printf("]}\n");
}

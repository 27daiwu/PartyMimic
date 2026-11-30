#!/usr/bin/env python3
"""DEV ONLY (never shipped): a SEALED copy of the framework tree (package id compiled in, PACKAGE_ID.json, PACKAGE.SHA256, site.conf package_id) so dev/exit_paths.sh can test the
version-consistency / admission / residue behaviour of a real package on the loopback robot, without training or packaging a dance.
usage: dev/make_sealed.py <dst>        prints the package id.  The copy uses the framework's own assets (their hashes are the frozen ones of this tree)."""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
from pmpipe import core, package, seal as S  # noqa: E402

dst = Path(sys.argv[1])
shutil.rmtree(dst, ignore_errors=True)
dst.mkdir(parents=True)
wl, _ = package.parse_make_zip()
for f in wl:
    if f.startswith("third_party/"):
        continue
    (dst / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / f, dst / f)
shutil.copytree(HERE / "dev", dst / "dev")  # simulator + stress tools (not part of the manifest)
assets = {n: core.sha256(dst / "assets" / n) for n in ("policy.onnx", "policy_params.txt", "motion.bin", "fk_chain.txt")}
dcfg = core.load_cfg("deploy", "cpp_g1_v3_2")
fw = S.framework_hash(HERE)
import re
policy = re.search(r'PM_POLICY_NAME = "([^"]+)"', (dst / "include/pm/version.hpp").read_text()).group(1)
pid = S.package_id(fw, assets, dcfg["name"], dcfg["_sha256"], (dst / "config/site.conf").read_text(), (dst / "config/modes.conf").read_text(), policy)
S.embed(dst, pid, fw, dcfg["name"])
S.write_manifest(dst, pid, fw, dcfg["name"], dcfg["_sha256"], policy, assets)
print(pid)

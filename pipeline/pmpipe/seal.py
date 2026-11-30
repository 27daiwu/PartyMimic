"""seal: the V1.8 package identity (B line, deployment fix).

ONE id is derived from everything that makes a package what it is and is written into
  * include/pm/version.hpp   (PM_PACKAGE_ID / PM_FRAMEWORK_HASH / PM_DEPLOY_CFG: compiled into service, runner, guardian, release)
  * config/site.conf         (`package_id <id>`)
  * PACKAGE_ID.json          (identity + site.conf content hash)
  * PACKAGE.SHA256           (sha256sum format: EVERY shipped file except config/site.conf (tunable on site) and itself)
The C++ side (src/identity.cpp) cross-checks all of them at every start of service / runner / guardian / release and at every F1+F3; build.sh checks PACKAGE.SHA256 before compiling.

  framework_hash = sha256 over the framework files of deploy/partymimic_cpp (sources, headers, scripts, CMake, docs; NOT the per-package generated files nor assets / configs / third_party) + PM_VERSION
  package_id     = sha256(framework_hash, the four asset hashes, deploy config name + sha256, packaged site.conf (without its package_id line), modes.conf, policy name)[:16]
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .core import CPP

# rewritten / created for every package by design: they do not take part in the framework hash (their inputs do)
GENERATED = {"ADMISSION.json", "PACKAGE_INFO.md", "PACKAGE_ID.json", "PACKAGE.SHA256", "UNADMITTED_DO_NOT_DEPLOY.txt", "include/pm/frozen.hpp", "include/pm/version.hpp",
             "include/pm/selfcheck_golden.hpp", "src/selfcheck.cpp", "config/site.conf", "config/modes.conf"}
UNSEALED = "dev-unsealed"


def _h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def framework_version(cpp: Path = CPP) -> str:
    return re.search(r'PM_VERSION = "([^"]+)"', (cpp / "include/pm/version.hpp").read_text()).group(1)


def framework_files(cpp: Path = CPP) -> list[str]:
    """Framework files = the make_zip.sh whitelist minus assets / third_party / generated files (the single list the packager ships)."""
    from .package import parse_make_zip
    wl, _ = parse_make_zip()
    return sorted(f for f in wl if f not in GENERATED and not f.startswith(("assets/", "third_party/")) and (cpp / f).is_file())


def framework_hash(cpp: Path = CPP) -> str:
    """Hash of the framework as it is in `cpp` (default: the repository's deploy/partymimic_cpp). Deterministic; selfcheck.cpp (patched per package) is hashed from the ORIGINAL tree."""
    parts = [f"version {framework_version(cpp)}"]
    for f in framework_files(cpp):
        parts.append(f"{f} {_h((cpp / f).read_bytes())}")
    sel = cpp / "src/selfcheck.cpp"
    if sel.exists():
        parts.append(f"src/selfcheck.cpp {_h(sel.read_bytes())}")
    return _h("\n".join(parts).encode())


def site_without_id(text: str) -> str:
    return "".join(l + "\n" for l in text.splitlines() if not l.startswith("package_id"))


def package_id(fw_hash: str, assets: dict, deploy_cfg: str, deploy_cfg_sha: str, site_text: str, modes_text: str, policy_name: str) -> str:
    key = "|".join(["pmpkg1", fw_hash, *(f"{k}={assets[k]}" for k in sorted(assets)), f"cfg={deploy_cfg}:{deploy_cfg_sha}", "site=" + _h(site_without_id(site_text).encode()), "modes=" + _h(modes_text.encode()), "policy=" + policy_name])
    return _h(key.encode())[:16]


def embed(stage: Path, pid: str, fw_hash: str, deploy_cfg: str) -> None:
    """Write the id into the staged version.hpp and site.conf (before the dev build: the binary carries the id)."""
    v = stage / "include/pm/version.hpp"
    t = v.read_text()
    for name, val in (("PM_PACKAGE_ID", pid), ("PM_FRAMEWORK_HASH", fw_hash), ("PM_DEPLOY_CFG", deploy_cfg)):
        t2 = re.sub(rf'(constexpr const char\* {name} = ")[^"]*(";)', lambda m: f"{m.group(1)}{val}{m.group(2)}", t)
        assert t2 != t or val in t, f"{name} not found in version.hpp"
        t = t2
    v.write_text(t)
    s = stage / "config/site.conf"
    st = site_without_id(s.read_text())
    s.write_text(st.rstrip("\n") + f"\n\n# V1.8: the package this configuration belongs to (service / runner / guardian refuse a mismatch with the executable). Do not edit.\npackage_id {pid}\n")


def write_manifest(stage: Path, pid: str, fw_hash: str, deploy_cfg: str, deploy_cfg_sha: str, policy_name: str, assets: dict, extra: dict | None = None) -> dict:
    """PACKAGE_ID.json + PACKAGE.SHA256 (call LAST: after every other file of the package exists)."""
    site = (stage / "config/site.conf").read_text()
    ident = dict(package_id=pid, framework_version=framework_version(stage if (stage / "include/pm/version.hpp").exists() else CPP), framework_hash=fw_hash,
                 deploy_cfg=dict(name=deploy_cfg, sha256=deploy_cfg_sha), policy_name=policy_name, assets=assets, site_conf_sha256=_h(site_without_id(site).encode()), **(extra or {}))
    # PACKAGE_ID.json keeps package_id FIRST (the C++ reader takes the first "package_id")
    (stage / "PACKAGE_ID.json").write_text(json.dumps(ident, indent=1, ensure_ascii=False) + "\n")
    lines = []
    for p in sorted(stage.rglob("*")):
        rel = str(p.relative_to(stage))
        if p.is_file() and rel not in ("PACKAGE.SHA256", "config/site.conf"):
            lines.append(f"{_h(p.read_bytes())}  {rel}")
    (stage / "PACKAGE.SHA256").write_text("\n".join(lines) + "\n")
    return ident


def verify_tree(root: Path, expect_id: str | None = None) -> list[str]:
    """Python twin of the C++ check for the files of a package directory: PACKAGE.SHA256 (every listed file), PACKAGE_ID.json, site.conf id. Returns the problems."""
    bad = []
    try:
        ident = json.loads((root / "PACKAGE_ID.json").read_text())
    except Exception as e:
        return [f"PACKAGE_ID.json unreadable: {e}"]
    if expect_id and ident.get("package_id") != expect_id:
        bad.append(f"PACKAGE_ID.json package_id {ident.get('package_id')} != {expect_id}")
    m = re.search(r"^package_id\s+(\S+)", (root / "config/site.conf").read_text(), re.M)
    if not m or m.group(1) != ident.get("package_id"):
        bad.append(f"config/site.conf package_id {m.group(1) if m else None} != {ident.get('package_id')}")
    vh = (root / "include/pm/version.hpp").read_text()
    if f'PM_PACKAGE_ID = "{ident.get("package_id")}"' not in vh:
        bad.append("include/pm/version.hpp PM_PACKAGE_ID != PACKAGE_ID.json")
    for l in (root / "PACKAGE.SHA256").read_text().splitlines():
        h, _, rel = l.partition("  ")
        f = root / rel
        if not f.is_file():
            bad.append(f"{rel}: missing")
        elif _h(f.read_bytes()) != h:
            bad.append(f"{rel}: sha256 differs from PACKAGE.SHA256")
    return bad


if __name__ == "__main__":  # python -m pmpipe.seal [framework-hash|version]
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "framework-hash"
    print(framework_hash() if cmd == "framework-hash" else framework_version())

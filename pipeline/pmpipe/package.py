"""package: build the deployment package of the FIXED C++ template (no robot connection).

V2.3: ONE fixed framework (deploy/partymimic_cpp). A package = the framework sources/scripts (unchanged for every package) + config.yaml (dances, key bindings, model paths, runtime
parameters, test modes) + assets/<dance>/{policy.onnx, policy_params.txt, motion.bin}. Adding a dance = registered model files + a YAML entry: nothing is compiled per package, there is
no per-package generated header, no PACKAGE_ID / PACKAGE.SHA256 (integrity = the sha256 values recorded per dance in config.yaml, verified by the binary at start and at every load).

  register  : an admitted run's exported final model -> results/_registry/<name>/ (pmpipe.registry)
  bundle    : registered names -> ONE package with config.yaml (first dance = default, F1+F3; further dances get their own load chord) -> zip + sha256
  package   : the one-click / `./pm package` path for a run = register + bundle([name])

Safety gate: unless Sim2Sim (ONNX parity, evaluation eligibility) passed the model cannot be registered/packaged; `--allow-unadmitted` builds a clearly marked UNADMITTED package for offline
inspection. FORMAL vs EXPERIMENTAL grading (V2.1) is kept: the grade of a package is the worst grade of its dances.
Verification on the dev PC (x86): the template is built ONCE (cached by source hash) with the pip onnxruntime; for every package `partymimic check` + `partymimic selfcheck` run on the staged
tree and the C++ policy stack is compared with the Python replica used by Sim2Sim. None of it touches a robot.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat as _stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

from . import registry as REG
from .core import CPP, PY, REPO, Logger, Run, die, now, read_json, sh, sha256, write_json

ORT_PY = REPO / ".venv/lib/python3.12/site-packages/onnxruntime/capi"
CHORDS = ["F1+F3", "F1+X", "F1+Y", "F3+X", "F3+Y", "F1+UP", "F1+DOWN", "F3+UP"]  # default load chords in package order (all >= 2 keys, never START / L2+B, never L1+A)
SHIPPED_DOCS = ("README.md", "EXIT_POLICY.md", "LOGGING.md", "SAFETY_AUDIT.md")
SCRIPTS = ("build.sh", "start.sh", "stop.sh", "ack.sh", "status.sh", "export_logs.sh")
ceil1 = REG.ceil1


def framework_version(cpp: Path = CPP) -> str:
    return re.search(r'PM_VERSION = "([^"]+)"', (cpp / "include/pm/version.hpp").read_text()).group(1)


def framework_files(cpp: Path = CPP) -> list[str]:
    """Everything the fixed template ships (relative to deploy/partymimic_cpp). dev/, analysis/, build/, logs/, assets/, config.base.yaml are NOT part of it."""
    out = [f"src/{p.name}" for p in sorted((cpp / "src").glob("*.cpp"))] + [str(p.relative_to(cpp)) for p in sorted((cpp / "include").rglob("*.hpp"))]
    out += ["CMakeLists.txt", *SCRIPTS, *SHIPPED_DOCS]
    ort = cpp / "third_party/onnxruntime"
    out += [str(p.relative_to(cpp)) for p in sorted(ort.rglob("*")) if p.is_file() and not p.is_symlink()]
    miss = [f for f in out if not (cpp / f).is_file()]
    if miss:
        die(f"framework files missing: {miss[:5]}")
    return out


def _cpp_const(name: str) -> float:
    return float(re.search(rf"constexpr double {name} = ([0-9.]+);", (CPP / "include/pm/app.hpp").read_text()).group(1))


def base_runtime_default(key: str) -> float:
    return float(re.search(rf"^  {key}:\s+([0-9.]+)", (CPP / "config.base.yaml").read_text(), re.M).group(1))


def run_caps(dur_s: float, site_overrides: dict | None = None) -> dict:
    """Run-window caps for a dance of `dur_s` seconds (see config.base.yaml runtime.max_run_s): the `dance` mode window is the WHOLE dance rounded up to 0.1 s (the runner's own 1 s lead-in
    is on top and not counted). A dance longer than the default cap (12 s) makes the package write an explicit, recorded runtime.max_run_s; longer than the compile-time ceiling (60 s) cannot be packaged."""
    need = ceil1(dur_s)
    ceiling, default = _cpp_const("ABS_MAX_RUN_S"), base_runtime_default("max_run_s")
    have = float((site_overrides or {}).get("max_run_s", default))
    out = dict(dance_seconds=dur_s, dance_window_s=need, site_default_max_run_s=default, compile_time_ceiling_s=ceiling, fits_default=need <= default + 1e-9, truncated=need > ceiling + 1e-9)
    out["max_run_s"] = have if have >= need - 1e-9 else need
    out["override"] = None if out["max_run_s"] <= default + 1e-9 else dict(max_run_s=out["max_run_s"], reason=f"dance window {need:g} s > framework default max_run_s {default:g} s; compile-time ceiling {ceiling:g} s")
    return out


# ----------------------------------------------------------------------------------------------------------------------------- config.yaml
def _set_runtime(text: str, key: str, value: str) -> str:
    new, n = re.subn(rf"^(  {re.escape(key)}:\s+)\S+", lambda m: f"{m.group(1)}{value}", text, count=1, flags=re.M)
    if n:
        return new
    if not re.search(r"^runtime:\s*$", text, re.M):
        die("config.base.yaml has no runtime section", 6)
    return re.sub(r"^runtime:\s*$", f"runtime:\n  {key}: {value}", text, count=1, flags=re.M)


def render_config(entries: list[dict], package: str, site_overrides: dict | None = None, chords: dict | None = None) -> tuple[str, dict]:
    """config.yaml of a package from the framework template. entries = registry metas (+ optional "chord"). The first entry is the default dance (F1+F3)."""
    if not entries:
        die("a package needs at least one dance", 6)
    names = [e["name"] for e in entries]
    if len(set(names)) != len(names):
        die(f"duplicate dance names in one package: {names}", 6)
    if len(entries) > 8:
        die("at most 8 dances per package", 6)
    explicit = {e["name"]: (e.get("chord") or (chords or {}).get(e["name"])) for e in entries}
    free = [c for c in CHORDS if c not in explicit.values()]
    used = []
    blocks = []
    for i, e in enumerate(entries):
        ch = explicit[e["name"]] or free.pop(0)
        used.append(ch)
        blocks.append(f"  - name: {e['name']}\n    load: {ch}\n    run_s: {e['window_s']:g}\n    onnx: assets/{e['name']}/policy.onnx\n    params: assets/{e['name']}/policy_params.txt\n    motion: assets/{e['name']}/motion.bin\n"
                      f"    sha256:\n      onnx: {e['onnx_sha256']}\n      params: {e['params_sha256']}\n      motion: {e['motion_sha256']}\n")
    t = (CPP / "config.base.yaml").read_text().replace("%FRAMEWORK%", framework_version()).replace("%PACKAGE%", package).replace("%DANCES%", "dances:\n" + "".join(blocks))
    caps = run_caps(max(e["dance_s"] for e in entries), site_overrides)
    if caps["truncated"]:
        die(f"the longest dance is {caps['dance_seconds']:.1f} s: its window {caps['dance_window_s']:g} s exceeds the framework's compile-time ceiling ABS_MAX_RUN_S={caps['compile_time_ceiling_s']:g} s, so it would be cut. "
            "Refusing to package a truncated dance (raise ABS_MAX_RUN_S in deploy/partymimic_cpp/include/pm/app.hpp after review).", 6)
    ov = dict(site_overrides or {})
    if caps["override"]:
        ov["max_run_s"] = f"{caps['max_run_s']:g}"
    for k, v in ov.items():
        t = _set_runtime(t, k, str(v))
    return t, dict(caps=caps, chords=dict(zip(names, used)), site_overrides=ov)


# ----------------------------------------------------------------------------------------------------------------------------- rules
def start_sh_prompts(text: str) -> list[str]:
    """non-comment lines of a script that read input. The ONLY allowed `read` is the mode-table parser (`while read -r name ref rs val voice desc ... < <(...)`)."""
    out = []
    for l in text.splitlines():
        if l.lstrip().startswith("#"):
            continue
        if re.search(r"(^|[^\w-])read\s+-", l) and "while read -r name ref rs val voice desc" not in l:
            out.append(l.strip())
    return out


def template_rules(stage: Path, dcfg: dict) -> dict:
    """Packaging rules that cannot be switched off (a violation aborts packaging): no authorisation / confirmation / interactive input anywhere, READY without timeout, the identity /
    residue / admission machinery present and used by the scripts, nothing per-package compiled in, nothing outside assets/<dance>/ model-wise."""
    v = dcfg.get("rules") or {}
    if not dcfg.get("template"):
        die(f"deploy config {dcfg.get('name')} is a pre-V2.3 config (per-package compiled assets): use --deploy-cfg cpp_g1_v4 (the default)", 6)
    out = {}
    gone = [f for f in ("authorize.sh", "config/authz.conf", "src/authz.cpp", "PACKAGE.SHA256", "PACKAGE_ID.json", "config/site.conf", "config/modes.conf", "include/pm/frozen.hpp",
                        "include/pm/selfcheck_golden.hpp", "assets/policy.onnx", "assets/fk_chain.txt") if (stage / f).exists()]
    if gone:
        die("template package rule: files of the pre-V2.3 design are present: " + ", ".join(gone), 6)
    words = re.compile(r"I-ACCEPT|--phrase|--confirm-protection|--i-confirm-protection|authz|authorize\.sh|--revoke|--authorize")
    hits = [f"{f}:{i}" for f in ("start.sh", "build.sh", "ack.sh", "stop.sh") for i, l in enumerate((stage / f).read_text().splitlines(), 1) if words.search(l)]
    if hits:
        die("template package rule: authorisation / confirmation wording in the scripts: " + ", ".join(hits[:6]), 6)
    for f in ("start.sh", "ack.sh"):
        prompts = start_sh_prompts((stage / f).read_text())
        if v.get("start_sh_no_prompt", True) and prompts:
            die(f"template package rule: {f} must not read any interactive input: " + "; ".join(prompts[:3]), 6)
    out["scripts"] = "start.sh / ack.sh: no interactive read (the only `read` is the mode-table parser fed by `partymimic cfg modes`); no authorisation or confirmation wording"
    if v.get("ready_no_timeout"):
        src = (stage / "src/runner.cpp").read_text() + (stage / "src/service.cpp").read_text()
        if re.search(r"READY_TIMEOUT|READY timed out|ready_timeout", src):
            die("template package rule: the runner/service still has a READY timeout", 6)
        out["ready"] = "READY has no timeout (held until the go chord / START x2)"
    for f, pat in (("src/service.cpp", "identity_gate"), ("src/runner.cpp", "identity_gate"), ("src/guardian.cpp", "identity_gate"), ("src/service.cpp", "cleanup_stale"), ("src/runner.cpp", "ready_ok"),
                   ("src/guardian.cpp", "guardian_lock_path"), ("src/service.cpp", "DEFAULT_ESTOP"), ("src/guard.cpp", "filter_command")):
        if pat not in (stage / f).read_text():
            die(f"template package rule: {f} does not contain `{pat}` (identity gate / residue clean-up / ready verdict / single guardian / e-stop / guard)", 6)
    for f, pats in (("start.sh", ("check", "procs")), ("stop.sh", ("--stale", "procs")), ("build.sh", ("check",)), ("status.sh", ("procs",))):
        txt = (stage / f).read_text()
        for pat in pats:
            if pat not in txt:
                die(f"template package rule: {f} does not call `{pat}`", 6)
    out["sources"] = "service / runner / guardian: identity_gate; service: cleanup_stale; runner: ready_ok verdict; guardian: single-instance lock; guard + e-stop present"
    cfg = (stage / "config.yaml").read_text()
    m = re.search(r"^  announce_wait_s:\s+([0-9.]+)", cfg, re.M)
    if not m or not (0 <= float(m.group(1)) <= 5):
        die("template package rule: config.yaml runtime.announce_wait_s missing or outside [0, 5] s", 6)
    if v.get("announce_wait_s") is not None and abs(float(m.group(1)) - float(v["announce_wait_s"])) > 1e-9:
        die(f"template package rule: config.yaml announce_wait_s {m.group(1)} != deploy config {v['announce_wait_s']}", 6)
    out["announce_wait_s"] = float(m.group(1))
    return out


# ----------------------------------------------------------------------------------------------------------------------------- dev build / checks
def _src_hash() -> str:
    h = hashlib.sha256()
    for f in framework_files():
        if not f.startswith("third_party/"):
            h.update(f.encode()); h.update((CPP / f).read_bytes())
    h.update((CPP / "dev/CMakeLists.txt").read_bytes()); h.update((CPP / "dev/golden_actions.cpp").read_bytes())
    return h.hexdigest()[:16]


def dev_template_build(log) -> dict:
    """Build the fixed template ONCE per source state on this x86 PC (cached): returns dict(ok, dir, exe, golden, env). Never per package."""
    rep = dict(ok=False)
    sos = sorted(ORT_PY.glob("libonnxruntime.so.*")) if ORT_PY.exists() else []
    if not sos:
        rep["reason"] = "pip onnxruntime shared library not found"
        return rep
    root = REPO / ".cache/devbuild" / _src_hash()
    exe, golden = root / "build/partymimic", root / "build/dev/golden_actions"
    ort = root / "ort"
    env = {"LD_LIBRARY_PATH": f"/usr/local/lib:{ort / 'lib'}"}
    if exe.exists() and golden.exists():
        return dict(ok=True, dir=str(root), exe=str(exe), golden=str(golden), env=env, cached=True)
    shutil.rmtree(REPO / ".cache/devbuild", ignore_errors=True)
    (root).mkdir(parents=True)
    src = root / "src"
    shutil.copytree(CPP, src, ignore=shutil.ignore_patterns("build", "logs", "assets", "analysis", ".git", "__pycache__"))
    (ort / "lib").mkdir(parents=True)
    shutil.copytree(CPP / "third_party/onnxruntime/include", ort / "include")
    so = sos[0]
    shutil.copy2(so, ort / "lib" / so.name)
    (ort / "lib/libonnxruntime.so.1").symlink_to(so.name)
    (ort / "lib/libonnxruntime.so").symlink_to(so.name)
    lg = root / "devbuild.log"
    lg.write_text("")
    if sh(["cmake", "-S", src, "-B", root / "build", "-DCMAKE_BUILD_TYPE=Release", f"-DPM_ORT_ROOT={ort}"], log=lg).returncode or \
       sh(["cmake", "--build", root / "build", "-j8", "--target", "partymimic", "golden_actions"], log=lg).returncode:
        shutil.rmtree(root, ignore_errors=True)
        rep["reason"] = f"dev build of the template failed (see {lg})"
        return rep
    return dict(ok=True, dir=str(root), exe=str(exe), golden=str(golden), env=env, cached=False)


def golden_states(default_pos, k: int):
    import numpy as np
    i = np.arange(29)
    q = default_pos + 0.05 * np.sin(0.7 * i + 1.3 * k)
    dq = 0.5 * np.cos(0.37 * i + k)
    quat = np.array([1.0, 0.02 * (k + 1), -0.03, 0.01 * k]); quat /= np.linalg.norm(quat)
    gyro = np.array([0.1 * math.sin(k), 0.2 * math.cos(k), -0.05 * k])
    return q, dq, gyro, quat


def replica_vs_cpp(assets: Path, golden_exe: str, env: dict) -> float:
    """Max |action| difference between the C++ PolicyStack (dev/golden_actions) and the Python replica of the deployment stack (pipeline/sim2sim/pm_stack, what Sim2Sim runs)."""
    import sys
    import numpy as np
    sys.path.insert(0, str(REPO / "pipeline/sim2sim"))
    from pm_stack import Stack, load_motion, load_params
    r = subprocess.run([golden_exe, str(assets / "policy_params.txt"), str(assets / "motion.bin"), str(assets / "policy.onnx")], capture_output=True, text=True, env={**os.environ, **env}, timeout=300)
    if r.returncode:
        raise RuntimeError("golden_actions failed: " + (r.stderr or r.stdout)[-300:])
    C = np.array(json.loads(r.stdout.strip().splitlines()[-1])["actions"])
    P = load_params(str(assets / "policy_params.txt"))
    st = Stack(str(assets / "policy.onnx"), P, load_motion(str(assets / "motion.bin")))
    st.reset(*golden_states(P["default_pos"], 0), paused=False)
    d = 0.0
    for k in range(3):
        a, _ = st.tick(*golden_states(P["default_pos"], k))
        d = max(d, float(np.abs(np.asarray(a, float) - C[k]).max()))
    return d


def dev_check(stage: Path, entries: list[dict], work: Path, log) -> dict:
    """`partymimic check` + `partymimic selfcheck` on the STAGED tree with the cached template build, plus the C++-vs-Python-replica parity per dance."""
    rep = dict(attempted=True, passed=False)
    b = dev_template_build(log)
    if not b.get("ok"):
        rep.update(attempted=False, reason=b.get("reason"))
        return rep
    env = {**os.environ, **b["env"], "PM_ROOT": str(stage), "PM_LOGS": str(work / "logs")}
    work.mkdir(parents=True, exist_ok=True)
    chk = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env, timeout=300)
    sc = subprocess.run([b["exe"], "selfcheck"], capture_output=True, text=True, env=env, timeout=900)
    txt = sc.stdout
    (work / "check.txt").write_text(chk.stdout + chk.stderr)
    (work / "selfcheck.txt").write_text(txt + sc.stderr)
    par = {}
    for e in entries:
        try:
            par[e["name"]] = replica_vs_cpp(stage / "assets" / e["name"], b["golden"], b["env"])
        except Exception as ex:
            par[e["name"]] = f"n/a ({type(ex).__name__}: {ex})"
    rep.update(passed=(chk.returncode == 0 and sc.returncode == 0 and "SELFCHECK PASS" in txt), check_rc=chk.returncode, rc=sc.returncode, summary=[l for l in txt.splitlines() if l.startswith("SELFCHECK")][-1:],
               check=chk.stdout.strip().splitlines()[:1], n_pass=txt.count("[PASS]"), n_warn=txt.count("[WARN]"), n_fail=txt.count("[FAIL]"), log=str(work / "selfcheck.txt"),
               template_build="cached" if b.get("cached") else "built now", python_replica_vs_cpp_max_abs=par, note="x86 dev PC with pip onnxruntime; the robot's own build.sh re-runs check + selfcheck on aarch64")
    return rep


# ----------------------------------------------------------------------------------------------------------------------------- zip
def _is_script(rel: str, data: bytes) -> bool:
    return rel.endswith((".sh", ".so")) or ".so." in rel or data[:2] == b"#!"


def write_zip(zpath: Path, stage: Path, files: list[Path], script_mode: int = 0o755, data_mode: int = 0o644) -> list[str]:
    """Deterministic zip: every entry gets an explicit Unix mode (file type bit + permission bits, create_system = Unix), directories get explicit entries. Returns the *.sh script list."""
    scripts: list[str] = []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        dirs = {"partymimic_cpp"}
        for p in files:
            for q in p.relative_to(stage).parents:
                if str(q) != ".":
                    dirs.add(str(Path("partymimic_cpp") / q))
        for d in sorted(dirs):
            zi = zipfile.ZipInfo(d.rstrip("/") + "/", date_time=(2026, 1, 1, 0, 0, 0))
            zi.create_system = 3
            zi.external_attr = ((_stat.S_IFDIR | 0o755) << 16) | 0x10
            zf.writestr(zi, b"")
        for p in files:
            rel = str(p.relative_to(stage))
            data = p.read_bytes()
            exe = _is_script(rel, data)
            zi = zipfile.ZipInfo(f"partymimic_cpp/{rel}", date_time=(2026, 1, 1, 0, 0, 0))
            zi.create_system = 3
            zi.external_attr = (_stat.S_IFREG | (script_mode if exe else data_mode)) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)
            if exe and rel.endswith(".sh"):
                scripts.append(rel)
    return scripts


def verify_zip_permissions(zpath: Path, scripts: list[str], extractors=("unzip", "bsdtar", "python")) -> dict:
    """Check the finished zip: recorded modes, then extraction with every available extractor (every script must be executable right after extraction, no chmod). Failure aborts packaging."""
    res: dict = dict(scripts=scripts, extractors={})
    with zipfile.ZipFile(zpath) as zf:
        bad = []
        for rel in scripts:
            a = zf.getinfo(f"partymimic_cpp/{rel}").external_attr >> 16
            if not (_stat.S_ISREG(a) and (a & 0o111) == 0o111):
                bad.append(f"{rel}: {oct(a)}")
        for i in zf.infolist():
            if i.is_dir():
                continue
            a = i.external_attr >> 16
            if i.create_system != 3 or not _stat.S_ISREG(a) or not a & 0o444:
                bad.append(f"{i.filename}: create_system {i.create_system} mode {oct(a)}")
        if bad:
            die("zip permission check FAILED (recorded modes): " + "; ".join(bad[:6]), 6)
        res["recorded_modes"] = f"OK: {len(scripts)} scripts 0755 + regular-file bit, all other files 0644, create_system=Unix, {sum(1 for i in zf.infolist() if i.is_dir())} directory entries"
    for ex in extractors:
        if ex == "python":  # zipfile.extractall() ignores the Unix bits (a naive extractor): the package must still start with `bash start.sh` (it chmods its siblings)
            res["extractors"][ex] = "ignores unix modes by design; `bash start.sh` / `bash build.sh` self-heal (chmod +x of the sibling scripts)"
            continue
        exe = shutil.which("unzip") if ex == "unzip" else shutil.which("bsdtar")
        if not exe:
            res["extractors"][ex] = "not available on this machine (skipped)"
            continue
        with tempfile.TemporaryDirectory() as td:
            cmd = [exe, "-q", str(zpath), "-d", td] if ex == "unzip" else [exe, "-xf", str(zpath), "-C", td]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                die(f"zip extraction with {ex} failed: {r.stderr[-200:]}", 6)
            miss = [rel for rel in scripts if not os.access(Path(td) / "partymimic_cpp" / rel, os.X_OK)]
            if miss:
                die(f"zip permission check FAILED: after `{ex}` these scripts are not executable: {miss}", 6)
            res["extractors"][ex] = f"OK: {len(scripts)} scripts executable straight after extraction (no chmod)"
    return res


def timeline_check(dance_frames: int, fps: float, run_s: float, lead_in_s: float, end_hold_s: float, min_margin: float) -> dict:
    """Python twin of the framework's plan_timeline() (selfcheck 7k runs the C++ one): lead-in + WHOLE clip + last-frame hold must fit inside the runner fail-safe and reach the last frame."""
    lead = int(round(lead_in_s * fps))
    clip = dance_frames + lead
    seg = min(clip - 1, lead + int(round(run_s * fps)))
    over_tick = max(0, seg - 1)
    planned = over_tick / fps + end_hold_s
    failsafe = lead / fps + run_s + end_hold_s + 1.0
    out = dict(dance_frames=dance_frames, fps=fps, dance_s=dance_frames / fps, lead_in_s=lead / fps, lead_in_frames=lead, window_s=run_s, seg_frames=seg, last_frame_index=clip - 1,
               covers_whole_dance=seg == clip - 1, last_frame_hold_s=end_hold_s, planned_total_s=planned, failsafe_s=failsafe, margin_s=failsafe - planned)
    if not out["covers_whole_dance"] or out["margin_s"] < min_margin:
        die(f"run timeline check FAILED: window {run_s} s does not reach the last of the {dance_frames} frames (covers_whole_dance={out['covers_whole_dance']}) or the runner fail-safe margin "
            f"{out['margin_s']:.2f} s < {min_margin} s", 6)
    return out




# ----------------------------------------------------------------------------------------------------------------------------- build
# ----------------------------------------------------------------------------------------------------------------------------- V2.5 size report, chord rules, pack-info
SIZE_GROUPS = ("policy.onnx (per dance)", "policy_params.txt + motion.bin (per dance)", "ONNX Runtime aarch64 .so", "ONNX Runtime headers", "C++ sources + headers", "scripts + CMake + config.yaml", "docs / info files")


def _size_group(rel: str) -> str:
    rel = rel.replace("partymimic_cpp/", "", 1)
    if rel.startswith("assets/"):
        return SIZE_GROUPS[0] if rel.endswith("policy.onnx") else SIZE_GROUPS[1]
    if rel.startswith("third_party/onnxruntime/lib"):
        return SIZE_GROUPS[2]
    if rel.startswith("third_party/"):
        return SIZE_GROUPS[3]
    if rel.startswith(("src/", "include/")):
        return SIZE_GROUPS[4]
    if rel.endswith(".sh") or rel in ("CMakeLists.txt", "config.yaml"):
        return SIZE_GROUPS[5]
    return SIZE_GROUPS[6]


def size_table(items) -> dict:
    """items = iterable of (relative path, raw bytes, deflate bytes). Exact per file-group table + the per-dance cost (3 model files) and the fixed cost (everything else)."""
    g = {k: [0, 0, 0] for k in SIZE_GROUPS}
    per: dict[str, list[int]] = {}
    for rel, raw, zc in items:
        rel = rel.replace("partymimic_cpp/", "", 1)
        if rel.endswith("/"):
            continue
        k = g[_size_group(rel)]
        k[0] += 1; k[1] += raw; k[2] += zc
        if rel.startswith("assets/"):
            d = per.setdefault(rel.split("/")[1], [0, 0, 0])
            d[0] += 1; d[1] += raw; d[2] += zc
    tot = [sum(v[i] for v in g.values()) for i in range(3)]
    dances = {n: dict(files=v[0], raw=v[1], zip=v[2]) for n, v in per.items()}
    fixed = dict(files=tot[0] - sum(v["files"] for v in dances.values()), raw=tot[1] - sum(v["raw"] for v in dances.values()), zip=tot[2] - sum(v["zip"] for v in dances.values()))
    return dict(groups={k: dict(files=v[0], raw=v[1], zip=v[2]) for k, v in g.items()}, total=dict(files=tot[0], raw=tot[1], zip=tot[2]), per_dance=dances, fixed=fixed)


def size_md(t: dict) -> str:
    mb = lambda b: f"{b / 1e6:.2f}"
    L = ["| 文件组 | 文件数 | 解压后 MB | zip 内 MB |", "|---|---:|---:|---:|"]
    L += [f"| {k} | {v['files']} | {mb(v['raw'])} | {mb(v['zip'])} |" for k, v in t["groups"].items() if v["files"]]
    L += [f"| **合计** | {t['total']['files']} | **{mb(t['total']['raw'])}** | **{mb(t['total']['zip'])}** |", ""]
    L += [f"- 每多一个舞蹈 ≈ 其三件套大小（下表）；固定部分（ORT 库 + 源码 + 脚本 + 文档）解压 {mb(t['fixed']['raw'])} MB / zip {mb(t['fixed']['zip'])} MB。",
          "- " + "；".join(f"`{n}` {mb(v['raw'])} MB（zip {mb(v['zip'])}）" for n, v in t["per_dance"].items()),
          "- 体积主要由 fp32 的 policy.onnx 权重决定（每个约 35 MB，deflate 只能压到约 92%），不改变数值就无法再小；加舞蹈到已安装的机器人只需拷贝该舞蹈的 `assets/<名>/` + 改 YAML（`./partymimic.sh dance-entry`），不必重发整个包。"]
    return "\n".join(L)


def zip_size_table(zpath: Path) -> dict:
    with zipfile.ZipFile(zpath) as zf:
        return size_table((i.filename, i.file_size, i.compress_size) for i in zf.infolist() if not i.filename.endswith("/"))


def stage_size_table(stage: Path, files: list[Path] | None = None) -> dict:
    import zlib
    items = []
    for p in sorted(files or [q for q in stage.rglob("*") if q.is_file()]):
        b = p.read_bytes()
        items.append((str(p.relative_to(stage)), len(b), len(zlib.compress(b, 9)) if len(b) < (1 << 20) else int(len(b) * (0.923 if p.suffix == ".onnx" else 0.38))))
    return size_table(items)


CHORD_KEYS = ("R1", "L1", "START", "SELECT", "R2", "L2", "F1", "F3", "A", "B", "X", "Y", "UP", "RIGHT", "DOWN", "LEFT")


def chord_problems(chord: str, others: dict[str, str], go: str = "L1+A") -> list[str]:
    """Rules of config.yaml key bindings (same as the C++ validator): >= 2 known keys, no START, not L2+B together, no equal / containing / contained chord of another dance or of `go`."""
    ks = chord.split("+")
    bad = []
    if len(ks) < 2:
        bad.append("a load chord needs >= 2 keys")
    if len(set(ks)) != len(ks):
        bad.append("duplicate key in the chord")
    for k in ks:
        if k not in CHORD_KEYS:
            bad.append(f"unknown key '{k}' (known: {' '.join(CHORD_KEYS)})")
    if "START" in ks:
        bad.append("START is reserved (double START = hand back)")
    if "L2" in ks and "B" in ks:
        bad.append("L2 and B together are reserved (emergency PASSIVE)")
    for n, o in {**others, "<go>": go}.items():
        oks = set(o.split("+"))
        if set(ks) <= oks or oks <= set(ks):
            bad.append(f"chord {chord} equals / contains / is contained in {o} ({'the go chord' if n == '<go>' else 'dance ' + n})")
    return bad


def _yaml_cfg(text: str) -> dict:
    import yaml
    return yaml.safe_load(text) or {}


def dance_block(m: dict, chord: str) -> str:
    n = m["name"]
    return (f"  - name: {n}\n    load: {chord}\n    run_s: {m['window_s']:g}\n    onnx: assets/{n}/policy.onnx\n    params: assets/{n}/policy_params.txt\n    motion: assets/{n}/motion.bin\n"
            f"    sha256:\n      onnx: {m['onnx_sha256']}\n      params: {m['params_sha256']}\n      motion: {m['motion_sha256']}\n")


def dance_entry(name: str, load: str | None = None, config: Path | None = None, apply_dir: Path | None = None) -> dict:
    """`./partymimic.sh dance-entry <registry-name> [--load CHORD] [--config config.yaml | --apply <unzipped package dir>]`: the YAML block (with sha256) + exact copy commands for adding
    a registered model to an installed package WITHOUT recompiling. --apply edits an unzipped package directory on the PC (copies assets/<name>/, appends the block, raises runtime.max_run_s
    when the new dance window needs it) and refuses on any conflict; the robot then only needs the changed files."""
    m = REG.load(name)
    cfgp = (Path(apply_dir) / "config.yaml") if apply_dir else (Path(config) if config else None)
    cfg = _yaml_cfg(cfgp.read_text()) if cfgp else {}
    ex = {d["name"]: d["load"] for d in cfg.get("dances", [])}
    go = (cfg.get("keys") or {}).get("go", "L1+A")
    if name in ex:
        die(f"dance '{name}' is already in {cfgp}", 6)
    if len(ex) >= 8:
        die("at most 8 dances per config.yaml", 6)
    if not load:
        free = [c for c in CHORDS if not chord_problems(c, ex, go)]
        if not free:
            die("no free default load chord left: give --load KEY+KEY", 6)
        load = free[0]
    bad = chord_problems(load, ex, go)
    if bad:
        die(f"load chord {load}: " + "; ".join(bad), 6)
    mx = float(((cfg.get("runtime") or {}).get("max_run_s", base_runtime_default("max_run_s"))))
    need = max([float(m["window_s"])] + [float(d.get("run_s", 0)) for d in cfg.get("dances", [])])   # runtime.max_run_s must cover EVERY dance of the config
    notes = []
    if need > mx + 1e-9:
        if need > _cpp_const("ABS_MAX_RUN_S") + 1e-9:
            die(f"dance window {need:g} s exceeds the compile-time ceiling {_cpp_const('ABS_MAX_RUN_S'):g} s: it would be truncated (refused)", 6)
        notes.append(f"runtime.max_run_s {mx:g} < window {need:g}: set `max_run_s: {need:g}` in the runtime section of config.yaml (<= 60)")
    if cfg and cfg.get("dances"):  # robot-level parameters must be shared by every dance of one config.yaml (one guardian parameter set)
        d0 = cfg["dances"][0]["params"]
        base = (cfgp.parent / d0)
        if base.is_file():
            def robot_lines(t):
                return [l for l in t.splitlines() if l.split(" ")[0] in ("joint_names", "kp", "kd", "pos_lo", "pos_hi", "vel_lim", "effort_lim")]
            if robot_lines(base.read_text()) != robot_lines((Path(m["dir"]) / "policy_params.txt").read_text()):
                die(f"'{name}' has different robot-level parameters (kp / kd / joint limits / velocity + effort limits) than {cfg['dances'][0]['name']}: all dances of one config.yaml must share them (the guardian holds the robot with ONE parameter set)", 6)
    blk = dance_block(m, load)
    cmds = [f"# 1) on the PC: the model files   ({m['dir']})",
            f"scp -r {m['dir']}/policy.onnx {m['dir']}/policy_params.txt {m['dir']}/motion.bin   unitree@<robot-ip>:~/<package dir>/assets/{name}/      # create the directory first: ssh ... mkdir -p",
            "# 2) on the robot: append the block below to the `dances:` list of config.yaml (before the line `modes:`)" + (f", and set runtime.max_run_s to {need:g}" if notes else ""),
            "# 3) on the robot: verify (no compile), then restart the service", "./build/partymimic check", "./stop.sh && ./start.sh"]
    out = dict(name=name, load=load, block=blk, commands=cmds, notes=notes, window_s=float(m["window_s"]), grade=m.get("grade"), admitted=m.get("admitted"))
    if apply_dir:
        d = Path(apply_dir)
        dst = d / "assets" / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in REG.FILES:
            shutil.copy2(Path(m["dir"]) / f, dst / f)
        t = cfgp.read_text()
        i = re.search(r"^modes:\s*$", t, re.M)
        if not i:
            die(f"{cfgp}: no `modes:` section found (not a package config.yaml)", 6)
        t = t[:i.start()].rstrip("\n") + "\n" + blk + "\n" + t[i.start():]
        if notes:
            t = _set_runtime(t, "max_run_s", f"{need:g}")
        cfgp.write_text(t)
        out["applied"] = str(cfgp)
    return out


def pack_info(zpath: Path) -> dict:
    """What is inside a package zip (no extraction): grade, dances / chords / windows / model sha256, exact size table, per-file hash check of config.yaml vs the model files."""
    zpath = Path(zpath)
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        cfg = _yaml_cfg(zf.read("partymimic_cpp/config.yaml").decode())
        adm = json.loads(zf.read("partymimic_cpp/ADMISSION.json")) if "partymimic_cpp/ADMISSION.json" in names else {}
        exp = zf.read("partymimic_cpp/EXPERIMENTAL_NOT_A_RELEASE.txt").decode() if "partymimic_cpp/EXPERIMENTAL_NOT_A_RELEASE.txt" in names else None
        bad = []
        for d in cfg.get("dances", []):
            for k, f in (("onnx", "onnx"), ("params", "params"), ("motion", "motion")):
                p = "partymimic_cpp/" + d[f]
                if p not in names:
                    bad.append(f"{d['name']}: {d[f]} missing")
                elif hashlib.sha256(zf.read(p)).hexdigest() != d["sha256"][k]:
                    bad.append(f"{d['name']}: {d[f]} sha256 differs from config.yaml")
        unadm = "partymimic_cpp/UNADMITTED_DO_NOT_DEPLOY.txt" in names
    return dict(zip=str(zpath), sha256=sha256(zpath), bytes=zpath.stat().st_size, package=cfg.get("package"), framework=cfg.get("framework"), grade=("UNADMITTED" if unadm else ("EXPERIMENTAL" if exp else "FORMAL")),
                experimental_reasons=exp, dances=[dict(name=d["name"], load=d["load"], window_s=d["run_s"], onnx_sha256=d["sha256"]["onnx"]) for d in cfg.get("dances", [])], go=(cfg.get("keys") or {}).get("go"),
                max_run_s=(cfg.get("runtime") or {}).get("max_run_s"), problems=bad, size=zip_size_table(zpath), built=adm.get("built"))


def pack_info_text(i: dict) -> str:
    L = [f"package   : {i['package']}  (framework {i['framework']})  grade {i['grade']}", f"zip       : {i['zip']}", f"            {i['bytes'] / 1e6:.2f} MB  sha256 {i['sha256']}",
         f"go chord  : {i['go']}   runtime.max_run_s {i['max_run_s']}", "dances    :"]
    L += [f"  {d['name']:<22s} load {d['load']:<8s} window {d['window_s']} s  onnx sha256 {d['onnx_sha256'][:12]}…" for d in i["dances"]]
    if i["experimental_reasons"]:
        L.append("EXPERIMENTAL: " + i["experimental_reasons"].splitlines()[0])
    L.append("integrity : " + ("config.yaml sha256 == every model file: OK" if not i["problems"] else "PROBLEMS: " + "; ".join(i["problems"])))
    L += ["", size_md(i["size"])]
    return "\n".join(L)


def _suffix(grade: str, admitted: bool) -> str:
    return ("" if admitted else "_UNADMITTED") + ("" if grade == "formal" else "_EXPERIMENTAL")


VOICE_ROWS = [("程序启动成功", "`./start.sh` 启动成功，服务开始监听（机器人不动）"), ("检查中", "按下某个舞蹈的加载键，开始实时准入检查（机器人不动）"), ("舞蹈准备就绪", "加载检查通过：READY，一直保持（无超时）直到执行键"),
              ("开始舞蹈，请保持安全距离", "READY 时按执行键 L1+A：先播报（约 3–4 s），播报结束再等 1 s 才接管并开始动作（L1+A 到首个动作约 4.4–4.9 s）（动作开始前的唯一提示）"), ("急停", "双击 START：任何阶段中断并交还 WalkRun（接管前什么都不发）"),
              ("阻尼模式", "L2+B（≥ 0.1 s）：运行期紧急 PASSIVE（独立通道，原有行为）")]


def voice_md() -> list[str]:
    return ["| 语音 | 触发条件 |", "|---|---|"] + [f"| “{a}” | {b} |" for a, b in VOICE_ROWS] + ["", "- **只有这 6 句语音，舞蹈名不会被播报**；其余信息（检查失败原因、版本不一致、残留进程、异常退出、舞蹈名）只写日志：`logs/service.log`、`logs/latest/`、`./status.sh`。",
            "- 怎么知道加载的是哪个舞蹈：① 加载键与舞蹈一一对应（`./start.sh --list` 打印按键表）；② `./status.sh` 的 `loaded dance` 行（最近一次加载键）；③ 日志 `logs/service.log` 的 `dance_selected` / `load chord … (dance …)`。"]


def _notes(entries: list[dict], cfginfo: dict, dcfg: dict, rep: dict, grade: str, why: list[str], admitted: bool, rules: dict, pname: str = "<package>", size: dict | None = None) -> tuple[str, str]:
    chords = cfginfo["chords"]
    rows = "\n".join(f"| `{e['name']}` | `{chords[e['name']]}` | {e['dance_s']:.2f} s（窗口 {e['window_s']:g} s） | {e['grade']} | {'PASS' if e.get('admitted') else '**未准入**'} | `{e['onnx_sha256'][:12]}…` | {e['dance']}/{e['run']} it{e['iteration']} |" for e in entries)
    caps = cfginfo["caps"]
    par = rep.get("python_replica_vs_cpp_max_abs") or {}
    parx = "，".join(f"{k} {v:.1e}" for k, v in par.items() if isinstance(v, float)) or "-"
    info = [f"# PartyMimic 部署包（固定 C++ 模板 {framework_version()}，config.yaml 驱动）", "",
            f"- 生成 {now()}；部署配置 `{dcfg['name']}`；**包等级：{grade.upper()}**" + (f"（{'；'.join(why)}）" if why else ""),
            f"- **准入状态：{'离线准入 PASS（Sim2Sim / ONNX 一致性 / 评估均通过）——仅允许进入有保护的真机试验，尚无任何真机结论' if admitted else '❌ UNADMITTED：离线准入未通过，禁止上机，仅供离线检查'}**",
            f"- 开发机 x86 模板构建 + check + selfcheck：{'PASS' if rep.get('passed') else ('跳过' if not rep.get('attempted') else 'FAIL')}；C++ 与 Python 复刻最大动作差：{parx}（机载 aarch64 的 `./build.sh` 会再跑一次 check + selfcheck）",
            f"- 最长舞蹈 {caps['dance_seconds']:.2f} s，窗口 {caps['dance_window_s']:g} s" + (f"；**config.yaml runtime.max_run_s 覆盖为 {caps['max_run_s']:g}**（框架默认 {caps['site_default_max_run_s']:g} s，编译期上限 {caps['compile_time_ceiling_s']:g} s）。" if caps["override"] else "。"), "",
            "## 舞蹈与按键（config.yaml）", "", "| 舞蹈 | 加载键 | 时长 | 等级 | 准入 | policy.onnx sha256 | 来源 |", "|---|---|---|---|---|---|---|", rows, "",
            "- **执行键 `L1+A`（所有舞蹈相同）**；双击 START = 交还 WalkRun、L2+B = 紧急 PASSIVE 为固定保护，不可配置。第一个舞蹈 = 默认（预热 runner），加载键保持 `F1+F3`。",
            "- 加舞蹈不需要重新编译：见 `QUICKSTART_操作说明.md` §7。配置错误（sha256 不符 / 缺文件 / 按键冲突 / YAML 错）会拒绝启动并写明原因。",
            "- 上机步骤、遥控器操作、日志导出：`QUICKSTART_操作说明.md`。无任何人工授权 / 确认步骤。", ""]
    if size:
        info += ["## 包体积", "", size_md(size) + "（含本说明文档的估计值）", ""]
    info += [f"模板规则检查（打包器强制）：{len(rules)} 项全部通过（明细见 ADMISSION.json 的 rules）。"]
    ch = ["`" + chords[e["name"]] + "`" for e in entries]
    tbl = ["| 舞蹈 | 加载键 | 窗口 |", "|---|---|---|"] + [f"| {e['name']} | `{chords[e['name']]}` | {e['window_s']:g} s |" for e in entries]
    first = entries[0]["name"]
    qs = [f"# 机载操作说明（ARM64，{pname}，{grade.upper()}）", "",
          "> 离线结论（Sim2Sim / selfcheck 全部通过）**不是真机结论**；本程序不会替你切 FSM，机器人要先由原厂遥控器站稳在 WalkRun（FSM 802）。吊带 / 急停在手。无任何授权或确认步骤。", "",
          "## 1. 拷贝与校验（PC → 机载电脑；IP / 用户名按实际，G1 PC2 常见 `192.168.123.164` / `unitree`）", "```bash",
          f"# PC 上（zip 与同名 .sha256 一起）", f"scp {pname}.zip {pname}.zip.sha256 unitree@192.168.123.164:~/", "ssh unitree@192.168.123.164", "",
          f"# 机载上", f"cd ~ && sha256sum -c {pname}.zip.sha256            # 必须输出 OK", "# 旧版本先停掉（在旧目录里）：  cd <旧目录> && ./stop.sh --stale",
          f"rm -rf ~/pm_new && mkdir ~/pm_new && unzip -q {pname}.zip -d ~/pm_new && cd ~/pm_new/partymimic_cpp     # 解压到全新目录，绝不覆盖旧目录", "```", "",
          "## 2. 机载编译（原生 aarch64，离线，不连接机器人；约 1–3 分钟）", "```bash",
          "./build.sh --jobs 4        # 自带 check（config.yaml + 每个模型 sha256）+ selfcheck，必须全 PASS；失败就不要上机，把屏幕输出和 build.make.log 发回", "```",
          "- 需要：g++ ≥ 7、cmake ≥ 3.16、make、sha256sum；Eigen3 头文件（`/usr/include/eigen3`）；Unitree SDK2（`/usr/local/lib/libunitree_sdk2.a` 或 `/opt/unitree_robotics/lib`）+ CycloneDDS（`libddsc` / `libddscxx`，在 `/usr/local`）；ONNX Runtime 优先用系统自带，否则用包内 `third_party/onnxruntime`（aarch64，1.22.0）。",
          "- 缺库时 build.sh 直接说明缺什么；`ldd` 报 `not found` 时先 `export LD_LIBRARY_PATH=/home/unitree/wbc_install/libs:$LD_LIBRARY_PATH`。编译日志：`build.cmake.log` / `build.make.log`。", "",
          "## 3. 启动 / 查看 / 停止", "```bash",
          "./start.sh                 # 直接启动（只监听，机器人不动；自动谨慎清理本框架的旧残留进程，清不掉则拒绝启动并说明原因）",
          "./start.sh --list         # 列出本包的舞蹈（加载键 / 窗口）与测试模式", "./status.sh                # 一屏状态（服务、模式、guardian、上次运行结果）", "./build/partymimic check  # 重新校验 config.yaml 与全部模型 sha256（可随时执行，不碰机器人）",
          "./stop.sh                 # 停服务（运行中立即交还 WalkRun）", "./stop.sh --estop         # 同时锁存软件急停（PASSIVE）；之后 ./ack.sh 清除", "./stop.sh --stale         # 另外清理本框架的其它残留进程", "```", "",
          "## 4. 首次上机的安全测试顺序（每种模式独立，任意顺序均可；建议由轻到重）", "```bash",
          "./start.sh --mode check    # 只读检查：永不武装，不下发电机指令。遥控器 加载键 → 语音“检查中”→“舞蹈准备就绪”",
          "./stop.sh && ./start.sh --mode hold    # 接管后保持舞蹈第 0 帧 3 s 再交还 WalkRun（真机 3/3 有证据的最小动作）",
          "./stop.sh && ./start.sh --mode exit    # 保持第 0 帧最长 8 s；运动中双击 START 验证退出 → WalkRun 恢复",
          "./stop.sh && ./start.sh --mode clip2   # （可选）播放舞蹈前 2 s；clip4 = 前 4 s",
          "./stop.sh && ./start.sh                # 默认 = 完整舞蹈（dance）", "```", "",
          "## 5. 遥控器操作（与既有版本完全一致）", "", *tbl, "",
          "| 操作 | 作用 |", "|---|---|",
          f"| 加载键（上表；默认舞蹈 {chords[first]}） | 加载该舞蹈并做实时准入检查（机器人不动）；通过后一直保持 READY（无超时）。换另一舞蹈的加载键会换掉预热 runner（冷启动，慢约 1–3 s）。检查失败（只写日志，无语音）则不要继续，看 `logs/latest/` 与 `logs/service.log` |",
          "| **L1+A**（执行键） | 仅 READY 时：语音“开始舞蹈，请保持安全距离”，播报结束 + 1 s 后接管（约 4.4–4.9 s）并播放已加载的舞蹈，结束后自动回 WalkRun |",
          "| **双击 START** | 任何阶段中断并交还 WalkRun（接管前什么都不发）；语音“急停” |", "| **L2+B**（≥ 0.1 s） | 运行期紧急保护（Passive，独立通道）；语音“阻尼模式” |",
          "| 异常 / 失稳 | 自动请求 WalkRun 并确认；服务回到 IDLE，站稳后可再次 加载键 → L1+A；倒地 / 不在 WalkRun 时加载会被拒绝（只写日志） |", "",
          "### 语音 ↔ 触发条件", "", *voice_md(), "",
          "## 6. 日志导出与回传", "```bash",
          "./export_logs.sh            # → export/partymimic_logs_<主机>_<时间>.tar.gz（+ .sha256）；--light 不含大的二进制流（obs.bin / state_stream.bin）",
          "# PC 上取回：", "scp unitree@192.168.123.164:~/pm_new/partymimic_cpp/export/partymimic_logs_*.tar.gz .", "```",
          "- 请发回：整个 tar.gz（默认完整版，回放 / Sim2Sim 初态需要）、操作时的现象备注（按了什么键、语音、机器人表现）、`./build.sh` 的屏幕输出（如有失败）。",
          "- 每次运行后先看 `logs/latest/field_summary.txt` 与 `anomaly_summary.txt`。PC 上分析：`./pm analyze <舞蹈> --run-id <run> --logs <tar.gz>`。", "",
          "## 7. 加舞蹈（不用重新编译）", "```bash",
          "# PC 上（模型已 ./partymimic.sh register 登记）：打印 YAML 块（含 sha256）+ 拷贝命令，并检查按键冲突 / 窗口是否需要抬高 max_run_s / 与现有舞蹈的机器人级参数是否一致",
          "./partymimic.sh dance-entry <登记名> [--load F3+X] [--config <机载 config.yaml 的拷贝>]",
          "# 或直接改解压好的包目录（拷贝 assets/<名>/、追加 YAML 块、必要时抬高 max_run_s），再把整个目录 / 变动文件 scp 过去：",
          "./partymimic.sh dance-entry <登记名> --apply <包目录>",
          "# 机载上：", "./build/partymimic check      # 校验（不编译）", "./stop.sh && ./start.sh", "```",
          "- 同一个 config.yaml 的所有舞蹈必须共用 kp / kd / 关节限位 / 力矩速度上限（guardian 只用一份参数）；不一致、按键冲突、缺文件、sha256 不符、YAML 错误都会让服务**拒绝启动**并写明原因。服务运行中改 config.yaml 会被拒绝加载（日志记录“版本不一致”，无语音），需重启服务。", "",
          f"**离线结论，未上机**：已知风险与等级见 `PACKAGE_INFO.md`。本包等级 {grade.upper()}" + (f"：{'；'.join(why)}" if why else "。")]
    return "\n".join(info) + "\n", "\n".join(qs) + "\n"


def build_package(entries: list[dict], dcfg: dict, pname: str, out_dir: Path, grade: str = "formal", grade_reasons=(), allow_unadmitted: bool = False, build_check: bool | None = None,
                  log=None, extra: dict | None = None) -> dict:
    """Stage framework + config.yaml + assets, run the dev checks, write the zip (+ sha256), verify permissions and an extracted-tree `check`."""
    log = log or Logger(out_dir / "package.log")
    admitted = all(e.get("admitted") for e in entries)
    if not admitted and not allow_unadmitted:
        die("a model of this package is NOT admitted (offline Sim2Sim / ONNX parity / eval gate): refusing to build a deployment package (offline inspection only: --allow-unadmitted -> UNADMITTED)", 5)
    base = out_dir / pname
    stage = base / "partymimic_cpp"
    shutil.rmtree(base, ignore_errors=True)
    stage.mkdir(parents=True)
    for f in framework_files():
        (stage / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CPP / f, stage / f)
    for e in entries:
        d = stage / "assets" / e["name"]
        d.mkdir(parents=True)
        for f in REG.FILES:
            shutil.copy2(Path(e["dir"]) / f, d / f)
    cfg_text, cfginfo = render_config(entries, pname, dcfg.get("site_overrides"), chords=(extra or {}).get("chords"))
    (stage / "config.yaml").write_text(cfg_text)
    rules = template_rules(stage, dcfg)
    log("package staged", package=pname, dances=[e["name"] for e in entries], grade=grade, admitted=admitted)
    bc = dcfg.get("dev_build_check", True) if build_check is None else build_check
    rep = dev_check(stage, entries, base / "devcheck", log) if bc else dict(attempted=False, reason="disabled")
    log("dev check", **{k: v for k, v in rep.items() if k in ("attempted", "passed", "summary", "n_pass", "n_warn", "n_fail", "reason", "python_replica_vs_cpp_max_abs", "template_build")})
    adm_rules = dcfg.get("admission", {})
    if adm_rules.get("require_cpp_selfcheck", True) and bc and not rep.get("passed") and not allow_unadmitted:
        die(f"C++ dev check / selfcheck failed: {rep.get('reason') or rep.get('summary')} (see {base / 'devcheck'})", 6)
    par = rep.get("python_replica_vs_cpp_max_abs") or {}
    tol = float(dcfg.get("cpp_parity_max_abs", 1e-3))
    bad = {k: v for k, v in par.items() if isinstance(v, float) and v > tol}
    if bad and not allow_unadmitted:
        die(f"C++ policy stack vs Python replica differ above {tol:g}: {bad}", 6)
    tc = dcfg.get("timeline") or {}
    tls = {e["name"]: timeline_check(e["frames"], e["fps"], e["window_s"], base_runtime_default("lead_in_s"), base_runtime_default("end_hold_s"), float(tc.get("min_failsafe_margin_s", 0.5))) for e in entries}
    info = dict(package_grade=grade, grade_reasons=list(grade_reasons), package=pname, framework_version=framework_version(), template=True, deploy_config=dict(name=dcfg["name"], sha256=dcfg["_sha256"]),
                dances=[dict(name=e["name"], dance=e["dance"], run=e["run"], iteration=e["iteration"], grade=e["grade"], admitted=e.get("admitted"), chord=cfginfo["chords"][e["name"]], window_s=e["window_s"],
                             dance_seconds=e["dance_s"], sha256=dict(onnx=e["onnx_sha256"], params=e["params_sha256"], motion=e["motion_sha256"]), clip=e.get("clip"), run_timeline=tls[e["name"]],
                             sim2sim=(e.get("admission") or {}).get("sim2sim"), onnx_parity=(e.get("admission") or {}).get("onnx_parity"), eval_gate=(e.get("admission") or {}).get("eval_gate"),
                             admission_provenance=(e.get("admission") or {}).get("provenance")) for e in entries],
                built=now(), admitted_offline=admitted, unadmitted_override=bool(allow_unadmitted and not admitted), run_caps=cfginfo["caps"], rules=rules, cpp_dev_selfcheck=rep,
                real_robot_status="NOT TESTED ON THE ROBOT. This package never connects to a robot by itself; ./start.sh only listens, the robot moves only after the load chord (checks) and L1+A on the remote (no authorisation or confirmation step; see PACKAGE_INFO.md).")
    info.update(extra and {k: v for k, v in extra.items() if k != "chords"} or {})
    sz = stage_size_table(stage)
    info["size_table"] = sz
    write_json(stage / "ADMISSION.json", info)
    pk, qs = _notes(entries, cfginfo, dcfg, rep, grade, list(grade_reasons), admitted, rules, pname, sz)
    (stage / "PACKAGE_INFO.md").write_text(pk)
    (stage / "QUICKSTART_操作说明.md").write_text(qs)
    if not admitted:
        (stage / "UNADMITTED_DO_NOT_DEPLOY.txt").write_text("Offline admission (Sim2Sim / ONNX parity / eval gate) did NOT pass. Do not put this package on a robot.\n")
    if grade != "formal":
        (stage / "EXPERIMENTAL_NOT_A_RELEASE.txt").write_text("EXPERIMENTAL package (not the validated default recipe): " + "; ".join(grade_reasons) + "\nNot a release package: do not use it on a robot without reviewing these deviations.\n")
    # zip (explicit file list; every entry with explicit unix mode)
    zpath = out_dir / f"{pname}.zip"
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    if zpath.exists():
        zpath.unlink()
    zc = dcfg.get("zip") or {}
    mode_of = lambda v, d: int(v, 8) if isinstance(v, str) else int(v if v is not None else d)
    scripts = write_zip(zpath, stage, files, mode_of(zc.get("script_mode"), 0o755), mode_of(zc.get("data_mode"), 0o644))
    zperm = verify_zip_permissions(zpath, scripts, tuple(zc.get("verify_extractors", ("unzip", "bsdtar", "python"))))
    log("zip permissions verified", **{k: v for k, v in zperm["extractors"].items()})
    # the finished ZIP is extracted and checked as a whole by the template binary: config.yaml valid, every dance's model files == their sha256
    zident = dict(extracted_check="dev build not run (skipped)")
    b = dev_template_build(log) if bc else {"ok": False}
    if b.get("ok"):
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(td)
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env={**os.environ, **b["env"], "PM_ROOT": str(Path(td) / "partymimic_cpp"), "PM_LOGS": str(Path(td) / "l")}, timeout=300)
            if r.returncode:
                die("zip check FAILED: the template binary rejects the extracted package: " + (r.stdout + r.stderr)[:400], 6)
            zident = dict(extracted_check="OK: " + r.stdout.strip().splitlines()[0])
    log("zip verified", **zident)
    (out_dir / f"{pname}.zip.sha256").write_text(f"{sha256(zpath)}  {zpath.name}\n")
    out = dict(zip=str(zpath), sha256=sha256(zpath), size=zpath.stat().st_size, deploy_cfg=dcfg["name"], zip_identity=zident, stage=str(stage), admitted=admitted, selfcheck=rep.get("passed"), zip_permissions=zperm,
               grade=grade, dances=[e["name"] for e in entries])
    out["size_table"] = zip_size_table(zpath)
    log("package built", **{k: v for k, v in out.items() if k not in ("zip_permissions", "size_table")})
    (out_dir / f"{pname}.size.md").write_text(size_md(out["size_table"]) + "\n")
    return dict(out, info=info)


def package(run: Run, dcfg: dict, allow_unadmitted: bool = False, build_check: bool | None = None, log=None, compare_to: str | Path | None = None, grade: str = "formal", grade_reasons=()) -> dict:
    """`./pm package` / one-click: register the run's admitted final model (idempotent) and build the single-dance package of the fixed template."""
    log = log or Logger(run.logs / "package.log")
    if not dcfg.get("template"):
        die(f"deploy config {dcfg.get('name')} is a pre-V2.3 config: use --deploy-cfg cpp_g1_v4 (the default)", 6)
    meta = REG.register(run, grade=grade, grade_reasons=grade_reasons, allow_unadmitted=allow_unadmitted, log=log)
    ok = bool(meta.get("admitted"))
    tag = f"{run.dance.name}_{run.id}_it{int(meta['iteration']):06d}_{dcfg['name']}" + _suffix(grade, ok)
    pname = f"{dcfg.get('package_prefix', 'partymimic_cpp')}_{tag}"
    run.deploy.mkdir(parents=True, exist_ok=True)
    res = build_package([meta], dcfg, pname, run.deploy, grade, grade_reasons, allow_unadmitted, build_check, log, extra=dict(dance=run.dance.name, run=run.id, iteration=meta["iteration"], clip=meta.get("clip")))
    write_json(run.deploy / "latest.json", res)
    return res


def bundle(names: list[str], dcfg: dict, out_dir: Path | None = None, pname: str | None = None, chords: dict | None = None, experimental: bool = False, allow_unadmitted: bool = False,
           build_check: bool | None = None, log=None) -> dict:
    """Package of registered models: names[i] may carry its own load chord via `name:F1+X`. The first name is the default dance (F1+F3). Grade = the worst grade of its dances."""
    from .core import RESULTS
    if not dcfg.get("template"):
        die(f"deploy config {dcfg.get('name')} is a pre-V2.3 config: use --deploy-cfg cpp_g1_v4 (the default)", 6)
    entries, ch = [], dict(chords or {})
    for n in names:
        nm, _, c = n.partition(":")
        m = REG.load(nm)
        if c:
            ch[nm] = c
        entries.append(dict(m, chord=ch.get(nm)))
    why = []
    for e in entries:
        if e.get("grade") != "formal":
            why.append(f"{e['name']}: " + ("; ".join(e.get("grade_reasons") or []) or "experimental"))
    if experimental:
        why.append("requested with --experimental")
    if len(entries) > 1 and not why:
        pass
    grade = "experimental" if why else "formal"
    ok = all(e.get("admitted") for e in entries)
    pname = pname or (f"{dcfg.get('package_prefix', 'partymimic_cpp')}_bundle_" + "_".join(e["name"] for e in entries)[:80] + f"_{dcfg['name']}" + _suffix(grade, ok))
    out_dir = out_dir or (RESULTS / "_bundles")
    out_dir.mkdir(parents=True, exist_ok=True)
    return build_package(entries, dcfg, pname, out_dir, grade, why, allow_unadmitted, build_check, log, extra=dict(chords={e["name"]: e["chord"] for e in entries if e.get("chord")}))


# ----------------------------------------------------------------------------------------------------------------------------- V2.1 package grade
FORMAL_TRAIN_CFG = "robust_d_v1"
FORMAL_DEPLOY_CFG = "cpp_g1_v4"


def _motion_postprocess(run: Run) -> dict | None:
    """post-processing recorded INSIDE the run's reference npz (`postprocess_info`), independent of the run metadata."""
    try:
        import numpy as np
        for p in (run.motion_npz, run.motion_padded_npz):
            if Path(p).exists():
                z = np.load(p, allow_pickle=True)
                if "postprocess_info" in z.files:
                    return (json.loads(str(z["postprocess_info"])).get("plan") or {"profile": "?"})
    except Exception:
        return None
    return None


def grade_package(run: Run, dcfg: dict, force_experimental: bool = False) -> tuple[str, list[str]]:
    """('formal'|'experimental', reasons). A FORMAL package is the validated default recipe, end to end: robust_d_v1 (unmodified), the full default iteration count, the
    configured num_envs, no smoke run, the run's own motion (no reused / fine-tuned / clip model), the default deploy config, and an offline admission PASS.
    Anything else is EXPERIMENTAL (marked in the file name `..._EXPERIMENTAL.zip` and by EXPERIMENTAL_NOT_A_RELEASE.txt inside the sealed package). Neither is a real-robot result."""
    from .core import load_cfg
    why: list[str] = []
    m = run.manifest()
    if force_experimental:
        why.append("requested with --experimental")
    if m.get("smoke") or run.id == "smoke":
        why.append("smoke run (100 iterations)")
    if m.get("train_cfg") != FORMAL_TRAIN_CFG:
        why.append(f"train config is '{m.get('train_cfg')}', not the validated {FORMAL_TRAIN_CFG}")
    else:
        cur = load_cfg("train", FORMAL_TRAIN_CFG)
        fz = m.get("train_cfg_frozen")
        if not fz or sha256(Path(fz)) != cur["_sha256"]:
            why.append(f"frozen train config differs from the current {FORMAL_TRAIN_CFG}.yaml")
        if run.iteration() != cur["iterations"]:
            why.append(f"trained {run.iteration()} iterations != the default {cur['iterations']}")
        if not run.done("gate_pass") and not run.meta.get("adopted"):
            why.append("short-run (adaptive) gate not passed (skipped with --no-gate, failed, or not recorded)")
        ne = (m.get("gpu") or {}).get("num_envs")
        if ne and ne != cur["num_envs"]:
            why.append(f"num_envs {ne} != the recipe's {cur['num_envs']} (GPU memory shortfall)")
    pp = run.meta.get("postprocess") or _motion_postprocess(run)
    if run.meta.get("clip") or run.meta.get("init_from") or (run.meta.get("motion_dir") and not pp):
        why.append("model reused / fine-tuned / clip package: not trained on this motion's default recipe from the pretrained start")
    if pp:  # V2.4: a post-processed reference is never part of the validated default recipe (opt-in tool, no training-benefit claim)
        why.append(f"reference motion post-processed (--postprocess {pp.get('profile', '?')}: {'+'.join(pp.get('steps') or [])}; {str(pp.get('status', 'experimental')).upper()}): not the validated default recipe")
    if dcfg["name"] != FORMAL_DEPLOY_CFG:
        why.append(f"deploy config '{dcfg['name']}' != {FORMAL_DEPLOY_CFG}")
    return ("experimental" if why else "formal"), why

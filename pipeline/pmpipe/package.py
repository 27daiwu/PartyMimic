"""package: build the deployment package of the FIXED C++ template (no robot connection).

ONE fixed framework (deploy/partymimic_cpp). A package = the framework sources/scripts (unchanged for every package) + config.yaml (dances, key bindings, model paths, runtime
parameters, test modes) + assets/<dance>/{policy.onnx, policy_params.txt, motion.bin}. Adding a dance = registered model files + a YAML entry: nothing is compiled per package, there is
no per-package generated header, no PACKAGE_ID / PACKAGE.SHA256 (integrity = the sha256 values recorded per dance in config.yaml, verified by the binary at start and at every load).

  register  : an admitted run's exported final model -> results/_registry/<name>/ (pmpipe.registry)
  bundle    : registered names -> ONE package with config.yaml (first dance = default, F1+F3; further dances get their own load chord) -> zip + sha256
  package   : the one-click / `./pm package` path for a run = register + bundle([name])

Safety gate: unless Sim2Sim (ONNX parity, evaluation eligibility) passed the model cannot be registered/packaged; `--allow-unadmitted` builds a clearly marked UNADMITTED package for offline
inspection. FORMAL vs EXPERIMENTAL grading is kept: the grade of a package is the worst grade of its dances.
Verification on the dev PC (x86): the template is built ONCE (cached by source hash + ONNX Runtime state) with the pip onnxruntime; for every package `partymimic check` + `partymimic selfcheck` run on the staged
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
import sys
import tempfile
import zipfile
from pathlib import Path

from . import ortlib
from . import registry as REG
from .audio import audio_timing, playback
from .core import CPP, PY, REPO, Logger, Run, die, now, read_json, sh, sha256, write_json

PREPARE_CHORD = "F1+F3"
# Default dance trigger chords, in assignment order (user vocabulary R1/R2/L1/L2 + A/B/X/Y/UP/DOWN/LEFT/RIGHT). L2+B is the emergency chord and is NEVER assigned; every chord is >= 2 keys, has no START, is pairwise
# exclusive with all others and with the prepare chord (validated by chord_problems before use). The assignments are written into config.yaml: nothing in the C++ binary maps a dance to a key.
CHORD_ORDER = ["L1+A", "L1+B", "L1+X", "L1+Y", "R1+A", "R1+B", "R1+X", "R1+Y", "L2+A", "L2+X", "L2+Y", "R2+A", "R2+B", "R2+X", "R2+Y",
               "L1+UP", "L1+DOWN", "L1+LEFT", "L1+RIGHT", "R1+UP", "R1+DOWN", "R1+LEFT", "R1+RIGHT", "L2+UP", "L2+DOWN", "L2+LEFT", "L2+RIGHT", "R2+UP", "R2+DOWN", "R2+LEFT", "R2+RIGHT"]
MAX_DANCES = 16
SHIPPED_DOCS = ()   # no tutorial documents in the package; operator documentation lives in the root README.md
SCRIPTS = ("build.sh", "start.sh")   # ONE operations entry (start.sh: --status --stop --restart --estop --clear-estop --export-logs) + the build script
DEFAULT_ROOT = "partymimic_cpp"      # default top-level directory inside a package zip; `pm pack --root-name NAME` overrides it
ceil1 = REG.ceil1


def framework_version(cpp: Path = CPP) -> str:
    return re.search(r'PM_VERSION = "([^"]+)"', (cpp / "include/pm/version.hpp").read_text()).group(1)


def framework_files(cpp: Path = CPP) -> list[str]:
    """Everything the fixed template ships (relative to deploy/partymimic_cpp). dev/, analysis/, build/, logs/, assets/ and audio/ are NOT part of it (config.yaml is generated from deploy/partymimic_cpp/config.yaml: ONE config file, no separate template)."""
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
    return float(re.search(rf"^  {key}:\s+([0-9.]+)", (CPP / "config.yaml").read_text(), re.M).group(1))


def run_caps(dur_s: float, site_overrides: dict | None = None) -> dict:
    """ duration-derived timeout: the configured window covers the whole clip.

    There is no fixed 60 s ceiling.  runtime.max_run_s is the longest configured
    dance window; the C++ runner additionally validates finite/int-safe timeline
    arithmetic against the actual motion fps before taking control.
    """
    if not (math.isfinite(dur_s) and dur_s > 0):
        die(f"dance duration must be finite and > 0 (got {dur_s})", 6)
    need = ceil1(dur_s)
    default = base_runtime_default("max_run_s")
    have = float((site_overrides or {}).get("max_run_s", default))
    if not (math.isfinite(need) and need > 0 and math.isfinite(have) and have > 0):
        die(f"dance duration/runtime.max_run_s must be finite and > 0 (got duration={dur_s}, max_run_s={have})", 6)
    out = dict(dance_seconds=dur_s, dance_window_s=need, site_default_max_run_s=default,
               compile_time_ceiling_s=None, duration_based=True, fits_default=need <= default + 1e-9, truncated=False)
    out["max_run_s"] = have if have >= need - 1e-9 else need
    out["override"] = None if out["max_run_s"] <= default + 1e-9 else dict(max_run_s=out["max_run_s"], reason=f"duration-derived window {need:g} s > framework default max_run_s {default:g} s")
    return out


# ----------------------------------------------------------------------------------------------------------------------------- config.yaml
def _set_runtime(text: str, key: str, value: str) -> str:
    new, n = re.subn(rf"^(  {re.escape(key)}:\s+)\S+", lambda m: f"{m.group(1)}{value}", text, count=1, flags=re.M)
    if n:
        return new
    if not re.search(r"^runtime:\s*$", text, re.M):
        die("config.yaml has no runtime section", 6)
    return re.sub(r"^runtime:\s*$", f"runtime:\n  {key}: {value}", text, count=1, flags=re.M)


CHORD_KEYS = ("R1", "L1", "START", "SELECT", "R2", "L2", "F1", "F3", "A", "B", "X", "Y", "UP", "RIGHT", "DOWN", "LEFT")


def chord_problems(chord: str, others: dict[str, str] | None = None, prepare: str = PREPARE_CHORD) -> list[str]:
    """Rules of config.yaml key bindings (same as the C++ validator): >= 2 known keys, no START, never L2+B, no equal / containing / contained chord of another dance or of the prepare chord."""
    ks = chord.split("+")
    bad = []
    if len(ks) < 2:
        bad.append("a chord needs >= 2 keys")
    if len(set(ks)) != len(ks):
        bad.append("duplicate key in the chord")
    for k in ks:
        if k not in CHORD_KEYS:
            bad.append(f"unknown key '{k}' (known: {' '.join(CHORD_KEYS)})")
    if "START" in ks:
        bad.append("START is reserved (double START = hand back)")
    if "L2" in ks and "B" in ks:
        bad.append("L2 and B together are reserved (emergency PASSIVE)")
    for n, o in {**(others or {}), "<prepare>": prepare}.items():
        oks = set(o.split("+"))
        if set(ks) <= oks or oks <= set(ks):
            bad.append(f"chord {chord} equals / contains / is contained in {o} ({'the prepare chord' if n == '<prepare>' else 'dance ' + n})")
    return bad


def assign_chords(names: list[str], explicit: dict[str, str] | None = None, prepare: str = PREPARE_CHORD) -> dict[str, str]:
    """name -> trigger chord. `explicit` wins (validated: a conflict is a clear error); the others take the first free chord of CHORD_ORDER, in the order of `names`."""
    if len(names) > MAX_DANCES:
        die(f"at most {MAX_DANCES} dances per package (config.yaml supports {MAX_DANCES} trigger chords)", 6)
    explicit = {k: v for k, v in (explicit or {}).items() if v and k in names}
    out: dict[str, str] = {}
    for n, c in explicit.items():
        bad = chord_problems(c, out, prepare)
        if bad:
            die(f"chord {c} for dance '{n}': " + "; ".join(bad), 6)
        out[n] = c
    for n in names:
        if n in out:
            continue
        free = next((c for c in CHORD_ORDER if not chord_problems(c, out, prepare)), None)
        if not free:
            die("no free trigger chord left", 6)
        out[n] = free
    return {n: out[n] for n in names}


def render_config(entries: list[dict], package: str, site_overrides: dict | None = None, chords: dict | None = None) -> tuple[str, dict]:
    """config.yaml of a package from the framework template. entries = library metas (+ optional "chord" / "enabled"). The first ENABLED entry is the default dance."""
    if not entries:
        die("a package needs at least one dance", 6)
    names = [e["name"] for e in entries]
    if len(set(names)) != len(names):
        die(f"duplicate dance names in one package: {names}", 6)
    if len(entries) > MAX_DANCES:
        die(f"at most {MAX_DANCES} dances per package", 6)
    if not any(e.get("enabled", True) for e in entries):
        die("a package needs at least one enabled dance", 6)
    explicit = {e["name"]: (e.get("chord") or (chords or {}).get(e["name"])) for e in entries}
    used = assign_chords(names, explicit)
    blocks = []
    for e in entries:
        blocks.append(dance_block(e, used[e["name"]], bool(e.get("enabled", True))))
    t = (CPP / "config.yaml").read_text()   # THE single config of the framework: the dev example doubles as the template; only framework / package / the dances list are replaced
    t, n1 = re.subn(r"(?m)^framework:.*$", f"framework: {framework_version()}", t, count=1)
    t, n2 = re.subn(r"(?m)^package:.*$", f"package: {package}", t, count=1)
    t, n3 = re.subn(r"(?ms)^dances:\n.*?(?=^# 测试模式|^modes:)", lambda m: "dances:\n" + "".join(blocks) + "\n", t, count=1)
    if not (n1 and n2 and n3):
        die("deploy/partymimic_cpp/config.yaml: cannot find the `framework:` / `package:` lines or the `dances:` block followed by `# 测试模式` / `modes:` (the packager replaces exactly these)", 6)
    caps = run_caps(max(e["dance_s"] for e in entries), site_overrides)
    # duration-derived cap; C++ checks motion/fps arithmetic before control.
    ov = dict(site_overrides or {})
    if caps["override"]:
        ov["max_run_s"] = f"{caps['max_run_s']:g}"
    for k, v in ov.items():
        t = _set_runtime(t, k, str(v))
    return t, dict(caps=caps, chords=used, site_overrides=ov)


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
        die(f"deploy config {dcfg.get('name')} is a legacy per-package compiled-assets config: use --deploy-cfg cpp_g1_v4 (the default)", 6)
    out = {}
    gone = [f for f in ("ack.sh", "stop.sh", "status.sh", "export_logs.sh", "ADMISSION.json", "PACKAGE_INFO.md", "authorize.sh", "config/authz.conf", "src/authz.cpp", "PACKAGE.SHA256", "PACKAGE_ID.json", "config/site.conf", "config/modes.conf", "include/pm/frozen.hpp",
                        "include/pm/selfcheck_golden.hpp", "assets/policy.onnx", "assets/fk_chain.txt") if (stage / f).exists()]
    if gone:
        die("template package rule: files of an older package design are present: " + ", ".join(gone), 6)
    words = re.compile(r"I-ACCEPT|--phrase|--confirm-protection|--i-confirm-protection|authz|authorize\.sh|--revoke|--authorize")
    hits = [f"{f}:{i}" for f in ("start.sh", "build.sh") for i, l in enumerate((stage / f).read_text().splitlines(), 1) if words.search(l)]
    if hits:
        die("template package rule: authorisation / confirmation wording in the scripts: " + ", ".join(hits[:6]), 6)
    for f in ("start.sh",):
        prompts = start_sh_prompts((stage / f).read_text())
        if v.get("start_sh_no_prompt", True) and prompts:
            die(f"template package rule: {f} must not read any interactive input: " + "; ".join(prompts[:3]), 6)
    out["scripts"] = "start.sh: no interactive read (stdin is never read); no authorisation or confirmation wording; the only other script is build.sh"
    if v.get("ready_no_timeout"):
        src = (stage / "src/runner.cpp").read_text() + (stage / "src/service.cpp").read_text()
        if re.search(r"READY_TIMEOUT|READY timed out|ready_timeout", src):
            die("template package rule: the runner/service still has a READY timeout", 6)
        out["ready"] = "no READY hold and no selection timeout (the dance chord starts the sequence; START x2 / L2+B cancel)"
    for f, pat in (("src/service.cpp", "identity_gate"), ("src/runner.cpp", "identity_gate"), ("src/guardian.cpp", "identity_gate"), ("src/service.cpp", "cleanup_stale"), ("src/runner.cpp", "ready_ok"),
                   ("src/guardian.cpp", "guardian_lock_path"), ("src/service.cpp", "DEFAULT_ESTOP"), ("src/guard.cpp", "filter_command")):
        if pat not in (stage / f).read_text():
            die(f"template package rule: {f} does not contain `{pat}` (identity gate / residue clean-up / ready verdict / single guardian / e-stop / guard)", 6)
    for f, pats in (("start.sh", ("cleanup-stale", "start_", "--cleanup", "--clear-estop", "--export-logs")), ("build.sh", ("check",))):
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
def _src_hash(ort_version: str = "", ort_library_sha256: str = "") -> str:
    """Cache key of the C++ development build.

    The template sources, the bundled ONNX Runtime headers and the pip runtime selected
    for this build are all inputs.  Without the runtime hash a venv upgrade (for example
    onnxruntime 1.23.2 -> 1.32.0) would silently reuse a binary linked against the old ABI.
    """
    h = hashlib.sha256()
    for f in framework_files():
        if not f.startswith("third_party/"):
            h.update(f.encode()); h.update((CPP / f).read_bytes())
    for p in sorted((CPP / "third_party/onnxruntime/include").rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(CPP)).encode()); h.update(p.read_bytes())
    h.update((CPP / "dev/CMakeLists.txt").read_bytes()); h.update((CPP / "dev/golden_actions.cpp").read_bytes())
    h.update(f"onnxruntime:{ort_version}:{ort_library_sha256}".encode())
    return h.hexdigest()[:16]


def _devbuild_env(ort_lib: Path) -> dict:
    """Environment for the dev binary: its copied ORT first, then the caller's library path."""
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    return {"LD_LIBRARY_PATH": f"{ort_lib}:{cur}" if cur else str(ort_lib)}


def _stage_ort_library(ort_root: Path, library: Path) -> Path:
    """Copy the real pip library (not a user-made symlink) and create the two link names CMake/ld.so use."""
    lib = ort_root / "lib"
    lib.mkdir(parents=True, exist_ok=True)
    dst = lib / library.name
    shutil.copy2(library, dst)
    for name in ("libonnxruntime.so.1", "libonnxruntime.so"):
        link = lib / name
        if link.name == dst.name:
            continue
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(dst.name)
    return dst


def _linked_ort(exe: Path, env: dict) -> tuple[Path | None, str]:
    """Resolve the ONNX Runtime ldd reports for the dev binary (used to reject a wrong/system copy)."""
    ldd = shutil.which("ldd")
    if not ldd:
        return None, "ldd unavailable"
    r = subprocess.run([ldd, str(exe)], capture_output=True, text=True, env={**os.environ, **env})
    if r.returncode:
        return None, f"ldd rc={r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}"
    for line in r.stdout.splitlines():
        if "libonnxruntime.so" in line and "=>" in line:
            target = line.split("=>", 1)[1].strip().split(" (")[0].strip()
            if not target or target == "not found":
                return None, line.strip()
            return Path(target).resolve(), line.strip()
    return None, "no libonnxruntime.so entry in ldd output"


def dev_template_build(log) -> dict:
    """Build the fixed template ONCE per source + ONNX Runtime state on this x86 PC (cached): dict(ok, dir, exe, golden, env)."""
    rep = dict(ok=False)
    ort_info = ortlib.probe(sys.executable, ortlib.header_api_version(CPP))
    if not ort_info.get("ok"):
        rep["reason"] = "pip onnxruntime shared library not usable for the C++ dev build: " + str(ort_info.get("error") or "unknown error")
        return rep
    library = Path(ort_info["library"])
    root = REPO / ".cache/devbuild" / _src_hash(str(ort_info.get("version") or ""), sha256(library))
    exe, golden = root / "build/partymimic", root / "build/dev/golden_actions"
    ort = root / "ort"
    ort_lib = ort / "lib"
    staged = ort_lib / library.name
    env = _devbuild_env(ort_lib)
    if exe.exists() and golden.exists() and staged.is_file():
        if not shutil.which("ldd"):
            return dict(ok=True, dir=str(root), exe=str(exe), golden=str(golden), env=env, cached=True,
                        onnxruntime=f"{ort_info.get('version')} ({library})", ort_library=str(library))
        linked, detail = _linked_ort(exe, env)
        if linked is not None and linked == staged.resolve():
            return dict(ok=True, dir=str(root), exe=str(exe), golden=str(golden), env=env, cached=True,
                        onnxruntime=f"{ort_info.get('version')} ({library})", ort_library=str(library))
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    src = root / "src"
    shutil.copytree(CPP, src, ignore=shutil.ignore_patterns("build", "logs", "assets", "analysis", ".git", "__pycache__"))
    (ort / "lib").mkdir(parents=True)
    shutil.copytree(CPP / "third_party/onnxruntime/include", ort / "include")
    staged = _stage_ort_library(ort, library)
    lg = root / "devbuild.log"
    lg.write_text("")
    if sh(["cmake", "-S", src, "-B", root / "build", "-DCMAKE_BUILD_TYPE=Release", f"-DPM_ORT_ROOT={ort}"], log=lg).returncode or \
       sh(["cmake", "--build", root / "build", "-j8", "--target", "partymimic", "golden_actions"], log=lg).returncode:
        shutil.rmtree(root, ignore_errors=True)
        rep["reason"] = f"dev build of the template failed (see {lg})"
        return rep
    linked, detail = _linked_ort(exe, env)
    if shutil.which("ldd") and (linked is None or linked != staged.resolve()):
        shutil.rmtree(root, ignore_errors=True)
        rep["reason"] = f"dev build does not load the pip onnxruntime {staged}: {detail or linked}"
        return rep
    write_json(root / "build.json", dict(created=now(), python=ort_info.get("python"), python_version=ort_info.get("python_version"),
                                         onnxruntime=ort_info.get("version"), library=str(library), library_sha256=sha256(library),
                                         source_hash=_src_hash(str(ort_info.get("version") or ""), sha256(library)), framework_version=framework_version()))
    return dict(ok=True, dir=str(root), exe=str(exe), golden=str(golden), env=env, cached=False,
                onnxruntime=f"{ort_info.get('version')} ({library})", ort_library=str(library))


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
               template_build="cached" if b.get("cached") else "built now", onnxruntime=b.get("onnxruntime"), python_replica_vs_cpp_max_abs=par,
               note="x86 dev PC with pip onnxruntime; the robot's own build.sh re-runs check + selfcheck on aarch64")
    return rep


# ----------------------------------------------------------------------------------------------------------------------------- zip
def _is_script(rel: str, data: bytes) -> bool:
    return rel.endswith((".sh", ".so")) or ".so." in rel or data[:2] == b"#!"


def write_zip(zpath: Path, stage: Path, files: list[Path], script_mode: int = 0o755, data_mode: int = 0o644, root: str = DEFAULT_ROOT) -> list[str]:
    """Deterministic zip: every entry gets an explicit Unix mode (file type bit + permission bits, create_system = Unix), directories get explicit entries. Returns the *.sh script list."""
    scripts: list[str] = []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        dirs = {root}
        for p in files:
            for q in p.relative_to(stage).parents:
                if str(q) != ".":
                    dirs.add(str(Path(root) / q))
        for d in sorted(dirs):
            zi = zipfile.ZipInfo(d.rstrip("/") + "/", date_time=(2026, 1, 1, 0, 0, 0))
            zi.create_system = 3
            zi.external_attr = ((_stat.S_IFDIR | 0o755) << 16) | 0x10
            zf.writestr(zi, b"")
        for p in files:
            rel = str(p.relative_to(stage))
            data = p.read_bytes()
            exe = _is_script(rel, data)
            zi = zipfile.ZipInfo(f"{root}/{rel}", date_time=(2026, 1, 1, 0, 0, 0))
            zi.create_system = 3
            zi.external_attr = (_stat.S_IFREG | (script_mode if exe else data_mode)) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)
            if exe and rel.endswith(".sh"):
                scripts.append(rel)
    return scripts


def verify_zip_permissions(zpath: Path, scripts: list[str], extractors=("unzip", "bsdtar", "python"), root: str = DEFAULT_ROOT) -> dict:
    """Check the finished zip: recorded modes, then extraction with every available extractor (every script must be executable right after extraction, no chmod). Failure aborts packaging."""
    res: dict = dict(scripts=scripts, extractors={})
    with zipfile.ZipFile(zpath) as zf:
        bad = []
        for rel in scripts:
            a = zf.getinfo(f"{root}/{rel}").external_attr >> 16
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
            miss = [rel for rel in scripts if not os.access(Path(td) / root / rel, os.X_OK)]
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
# -----------------------------------------------------------------------------------------------------------------------------  size report, chord rules, pack-info
SIZE_GROUPS = ("policy.onnx (per dance)", "policy_params.txt + motion.bin (per dance)", "ONNX Runtime aarch64 .so", "ONNX Runtime headers", "C++ sources + headers", "scripts + CMake + config.yaml", "docs / info files", "audio/ (dance music PCM)")


def _size_group(rel: str) -> str:
    rel = rel.replace("partymimic_cpp/", "", 1)
    if rel.startswith("assets/"):
        return SIZE_GROUPS[0] if rel.endswith("policy.onnx") else SIZE_GROUPS[1]
    if rel.startswith("audio/"):
        return SIZE_GROUPS[7]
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
        if rel.startswith("assets/") and rel.count("/") >= 2:   # assets/<dance>/<file>; assets/manifest.sha256 belongs to the fixed part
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
        files = [i for i in zf.infolist() if not i.filename.endswith("/")]
        root = _zip_root(i.filename for i in files)
        items = []
        for i in files:
            rel = i.filename[len(root) + 1:] if i.filename.startswith(root + "/") else i.filename
            items.append((rel, i.file_size, i.compress_size))
        return size_table(items)


def stage_size_table(stage: Path, files: list[Path] | None = None) -> dict:
    import zlib
    items = []
    for p in sorted(files or [q for q in stage.rglob("*") if q.is_file()]):
        b = p.read_bytes()
        items.append((str(p.relative_to(stage)), len(b), len(zlib.compress(b, 9)) if len(b) < (1 << 20) else int(len(b) * (0.923 if p.suffix == ".onnx" else 0.38))))
    return size_table(items)


def _yaml_cfg(text: str) -> dict:
    import yaml
    return yaml.safe_load(text) or {}


AUDIO_EXTS = (".pcm", ".wav")
DEFAULT_VOLUME = 60   # config.yaml dances[].audio.volume (0..100), user adjustable
AUDIO_DATASET_ENV = "PM_AUDIO_DIR"   # default ~/motion_datasets/audio: <dance>.pcm / <dance>.wav, the same name as the video / dance


def audio_block(n: str, music: dict | None) -> str:
    """per-dance `audio:` block of config.yaml. music = {file, offset_s, volume} (file = the name inside audio/) or None (music: false, the default name stays ready to be edited)."""
    mu = music or {}
    return (f"    audio:\n      music: {'true' if music else 'false'}\n      pcm: {mu.get('file', n + '.pcm')}\n      offset_s: {float(mu.get('offset_s', 0.0)):g}\n      volume: {int(mu.get('volume', DEFAULT_VOLUME))}\n")


def music_source(m: dict, spec: dict | None) -> dict | None:
    """Resolve the music of one library entry: an explicit spec {src, offset_s, volume} (CLI) wins, else <library>/<name>/music.pcm|wav. Returns {src, file, offset_s, volume} or None. Never fatal for a missing optional file."""
    spec = dict(spec or {})
    src = spec.get("src")
    if not src:
        adir = Path(os.environ.get(AUDIO_DATASET_ENV) or Path.home() / "motion_datasets" / "audio")
        for c in [Path(m["dir"]) / f"music{ext}" for ext in AUDIO_EXTS] + [adir / f"{m['name']}{ext}" for ext in AUDIO_EXTS]:   # library music first, then the audio dataset (same name as the video)
            if c.is_file():
                src = str(c)
                break
    if not src:
        return None
    sp = Path(src).expanduser()
    if not sp.is_file() or sp.suffix.lower() not in AUDIO_EXTS:
        die(f"--music for '{m['name']}': {src} is not a readable .pcm / .wav file (16 kHz mono signed 16-bit)", 6)
    off, vol = float(spec.get("offset_s", 0.0)), int(spec.get("volume", DEFAULT_VOLUME))
    if not (-5.0 <= off <= 30.0) or not (0 <= vol <= 100):
        die(f"music of '{m['name']}': offset_s must be in [-5, 30] and volume in [0, 100]", 6)
    return dict(src=str(sp), file=m["name"] + sp.suffix.lower(), offset_s=off, volume=vol)


def check_pcm(path: Path) -> dict:
    """Format check of a music file at packaging time (raw .pcm: even size, >= 0.1 s; .wav: PCM 16 kHz mono 16-bit). Returns {seconds, bytes}."""
    import wave
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as w:
                ch, sw, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        except Exception as ex:
            die(f"music {path}: not a readable wav ({ex})", 6)
        if (ch, sw, rate) != (1, 2, 16000):
            die(f"music {path}: wav must be 16 kHz mono 16-bit (this file: {rate} Hz, {ch} ch, {sw * 8} bit); convert: ffmpeg -i in.mp3 -ar 16000 -ac 1 -f s16le out.pcm", 6)
        return dict(seconds=n / 16000.0, bytes=path.stat().st_size)
    n = path.stat().st_size
    if n % 2 or n < 3200:
        die(f"music {path}: a raw .pcm must be 16 kHz mono s16le (even byte count, >= 0.1 s); convert: ffmpeg -i in.mp3 -ar 16000 -ac 1 -f s16le out.pcm", 6)
    return dict(seconds=n / 32000.0, bytes=n)


MANIFEST = "assets/manifest.sha256"


def _check_audio_sync(entries: list[dict], audio_info: dict, log) -> None:
    """the music of an AUDIO-SYNCED model (its own clip / time-stretch plan, i.e. a library music.pcm built by the pipeline) must cover the dance, or the tail of the dance would run
    silently. A hand-provided track (dataset PCM, --music) is only reported: it has always been allowed to be short and a package must not start failing for that. Length is in seconds of
    16 kHz mono s16le; the dance length is the motion's own frames / fps."""
    bad = []
    for e in entries:
        a = audio_info.get(e["name"])
        if not a or not a.get("audio_synced"):
            continue
        t = a["timing"]
        if t["ok"]:
            continue
        if a.get("plan_kind") == "identity":                 # an unchanged timeline keeps the original track as it is (it may be a little shorter / longer than the dance)
            continue
        bad.append(f"{e['name']}: audio/{a['file']} is {t['audio_s']:g} s for a {t['dance_s']:g} s dance (offset {t['offset_s']:+g} s): the music would stop {abs(t['delta_s']):.2f} s early")
    if bad:
        die("audio does not cover the motion: " + "; ".join(bad) + " (rebuild it: ./pm audio <dance>)", 6)
    for n, a in audio_info.items():
        if a.get("plan_kind") and not a.get("timing", {}).get("ok"):
            log("audio WARNING: the shipped music of this dance ends before its motion", dance=n, **a["timing"])


def manifest_lines(names_and_dirs) -> str:
    """Internal model-integrity list of a package (sha256sum format, paths relative to the package root). Written by the packager, verified by the binary at every start / load; the user never edits it."""
    out = []
    for n, d in names_and_dirs:
        for f in REG.FILES:
            out.append(f"{sha256(Path(d) / f)}  assets/{n}/{f}\n")
    return "".join(out)


def dance_block(m: dict, chord: str, enabled: bool = True) -> str:
    n = m["name"]
    exp = "    experimental: true\n" if m.get("grade") not in (None, "formal") else ""
    disabled = "" if enabled else "    enabled: false\n"
    return (f"  - name: {n}\n    trigger: {chord}\n{disabled}{exp}    run_s: {m['window_s']:g}\n" + audio_block(n, m.get("_music")))



def dance_entry(name: str, load: str | None = None, config: Path | None = None, apply_dir: Path | None = None) -> dict:
    """`./partymimic.sh dance-entry <registry-name> [--load CHORD] [--config config.yaml | --apply <unzipped package dir>]`: the YAML block (with sha256) + exact copy commands for adding
    a registered model to an installed package WITHOUT recompiling. --apply edits an unzipped package directory on the PC (copies assets/<name>/, appends the block, raises runtime.max_run_s
    when the new dance window needs it) and refuses on any conflict; the robot then only needs the changed files."""
    m = REG.load(name)
    cfgp = (Path(apply_dir) / "config.yaml") if apply_dir else (Path(config) if config else None)
    cfg = _yaml_cfg(cfgp.read_text()) if cfgp else {}
    ex = {d["name"]: d["trigger"] for d in cfg.get("dances", []) if d.get("trigger")}
    prep = (cfg.get("keys") or {}).get("prepare", PREPARE_CHORD)
    if name in [d["name"] for d in cfg.get("dances", [])]:
        die(f"dance '{name}' is already in {cfgp}", 6)
    if len(cfg.get("dances", [])) >= MAX_DANCES:
        die(f"at most {MAX_DANCES} dances per config.yaml", 6)
    if not load:
        load = next((c for c in CHORD_ORDER if not chord_problems(c, ex, prep)), None)
        if not load:
            die("no free default trigger chord left: give --load KEY+KEY", 6)
    bad = chord_problems(load, ex, prep)
    if bad:
        die(f"trigger chord {load}: " + "; ".join(bad), 6)
    mx = float(((cfg.get("runtime") or {}).get("max_run_s", base_runtime_default("max_run_s"))))
    need = max([float(m["window_s"])] + [float(d.get("run_s", 0)) for d in cfg.get("dances", [])])   # runtime.max_run_s must cover EVERY dance of the config
    notes = []
    if need > mx + 1e-9:
        notes.append(f"runtime.max_run_s {mx:g} < window {need:g}: set `max_run_s: {need:g}` in the runtime section of config.yaml (duration-derived timeout)")
    if cfg and cfg.get("dances"):  # robot-level parameters must be shared by every dance of one config.yaml (one guardian parameter set)
        d0 = cfg["dances"][0].get("params") or f"assets/{cfg['dances'][0]['name']}/policy_params.txt"   # the model paths default to assets/<name>/
        base = (cfgp.parent / d0)
        if base.is_file():
            def robot_lines(t):
                return [l for l in t.splitlines() if l.split(" ")[0] in ("joint_names", "kp", "kd", "pos_lo", "pos_hi", "vel_lim", "effort_lim")]
            if robot_lines(base.read_text()) != robot_lines((Path(m["dir"]) / "policy_params.txt").read_text()):
                die(f"'{name}' has different robot-level parameters (kp / kd / joint limits / velocity + effort limits) than {cfg['dances'][0]['name']}: all dances of one config.yaml must share them (the guardian holds the robot with ONE parameter set)", 6)
    m["_music"] = music_source(m, None)   # library/<name>/music.pcm|wav -> audio/<name>.pcm|wav
    blk = dance_block(m, load)
    cmds = [f"# 1) on the PC: the model files   ({m['dir']})",
            f"scp -r {m['dir']}/policy.onnx {m['dir']}/policy_params.txt {m['dir']}/motion.bin   unitree@<robot-ip>:~/<package dir>/assets/{name}/      # create the directory first: ssh ... mkdir -p",
            "# 2) on the robot: append the block below to the `dances:` list of config.yaml (before the line `modes:`)" + (f", and set runtime.max_run_s to {need:g}" if notes else ""),
            *([f"#    (music) scp {m['_music']['src']}  unitree@<robot-ip>:~/<package dir>/audio/{m['_music']['file']}"] if m.get("_music") else []),
            "# 3) on the robot: verify (no compile), then restart the service", "./build/partymimic check", "./start.sh --restart"]
    out = dict(name=name, load=load, block=blk, commands=cmds, notes=notes, window_s=float(m["window_s"]), grade=m.get("grade"), admitted=m.get("admitted"))
    if apply_dir:
        d = Path(apply_dir)
        dst = d / "assets" / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in REG.FILES:
            shutil.copy2(Path(m["dir"]) / f, dst / f)
        if m.get("_music"):
            (d / "audio").mkdir(exist_ok=True)
            shutil.copy2(m["_music"]["src"], d / "audio" / m["_music"]["file"])
        mp = d / MANIFEST   # keep the internal integrity list complete (the binary would otherwise add the new files on their first start)
        have = [l for l in (mp.read_text().splitlines(True) if mp.exists() else []) if f"assets/{name}/" not in l]
        mp.write_text("".join(have) + manifest_lines([(name, dst)]))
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


def _zip_root(names) -> str:
    """Top-level directory of a package zip (a single root; custom roots come from `--root-name`)."""
    top = {n.split("/", 1)[0] for n in names if n}
    return DEFAULT_ROOT if (DEFAULT_ROOT in top or len(top) != 1) else next(iter(top))


def pack_info(zpath: Path) -> dict:
    """What is inside a package zip (no extraction): grade, dances / chords / windows / model sha256, exact size table, per-file hash check against assets/manifest.sha256, music files. Admission details live NEXT to the zip (<pkg>.admission.json), older packages carry ADMISSION.json inside."""
    zpath = Path(zpath)
    side = zpath.with_name(zpath.name[:-4] + ".admission.json")
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        root = _zip_root(names)
        cfg = _yaml_cfg(zf.read(f"{root}/config.yaml").decode())
        adm = json.loads(side.read_text()) if side.exists() else (json.loads(zf.read(f"{root}/ADMISSION.json")) if f"{root}/ADMISSION.json" in names else {})
        exp_old = zf.read(f"{root}/EXPERIMENTAL_NOT_A_RELEASE.txt").decode() if f"{root}/EXPERIMENTAL_NOT_A_RELEASE.txt" in names else None
        man = {}
        if f"{root}/" + MANIFEST in names:
            for l in zf.read(f"{root}/" + MANIFEST).decode().splitlines():
                if len(l) > 66:
                    man[l[66:].strip() if l[64:66] == "  " else l[65:].strip()] = l[:64]
        bad, rows = [], []
        for d in cfg.get("dances", []):
            n = d["name"]
            paths = {k: d.get(k) or f"assets/{n}/" + {"onnx": "policy.onnx", "params": "policy_params.txt", "motion": "motion.bin"}[k] for k in ("onnx", "params", "motion")}
            for k, rel in paths.items():
                p = f"{root}/{rel}"
                want = (d.get("sha256") or {}).get(k) or man.get(rel)
                if p not in names:
                    bad.append(f"{n}: {rel} missing")
                elif want is None:
                    bad.append(f"{n}: {rel} is not listed in {MANIFEST}")
                elif hashlib.sha256(zf.read(p)).hexdigest() != want:
                    bad.append(f"{n}: {rel} sha256 differs from {MANIFEST if rel in man else 'config.yaml'}")
            au = d.get("audio") or {}
            au_s = None
            if au.get("music"):
                ap = f"{root}/audio/" + str(au.get("pcm", f"{n}.pcm"))
                if ap not in names:
                    bad.append(f"{n}: music file audio/{au.get('pcm', n + '.pcm')} missing (the dance would run without music)")
                else:
                    data = zf.read(ap)
                    au_s = (len(data) / 2 / 16000.0) if (len(data) % 2 == 0 and not ap.endswith(".wav")) else None
                    ref = next((x.get("dance_seconds") for x in (adm.get("dances") or []) if x.get("name") == n), None) or d["run_s"]
                    if au_s is not None and au_s + float(au.get("offset_s", 0.0)) < float(ref) - 0.25:
                        bad.append(f"{n}: music audio/{au.get('pcm', n + '.pcm')} is {au_s:.2f} s but the dance is {float(ref):g} s: the music would stop before the dance ends")
            rows.append(dict(name=n, trigger=d.get("trigger"), enabled=d.get("enabled", True), experimental=bool(d.get("experimental")), window_s=d["run_s"], onnx_sha256=man.get(paths["onnx"]) or (d.get("sha256") or {}).get("onnx", "?"),
                             music=bool(au.get("music")), music_file=au.get("pcm") if au.get("music") else None, music_offset_s=au.get("offset_s", 0.0) if au.get("music") else None,
                             music_volume=au.get("volume", 60) if au.get("music") else None, music_seconds=(round(au_s, 3) if au_s is not None else None)))
        unadm = f"{root}/UNADMITTED_DO_NOT_DEPLOY.txt" in names
    experimental = bool(exp_old) or any(r["experimental"] and r["enabled"] for r in rows) or adm.get("package_grade") == "experimental"
    reasons = exp_old or ("; ".join(adm.get("grade_reasons") or []) or None)
    return dict(zip=str(zpath), sha256=sha256(zpath), bytes=zpath.stat().st_size, root=root, package=cfg.get("package"), framework=cfg.get("framework"), grade=("UNADMITTED" if unadm else ("EXPERIMENTAL" if experimental else "FORMAL")),
                experimental_reasons=reasons, dances=rows, prepare=(cfg.get("keys") or {}).get("prepare"), max_run_s=(cfg.get("runtime") or {}).get("max_run_s"), problems=bad, size=zip_size_table(zpath), built=adm.get("built"),
                audio=cfg.get("audio") or {})


def pack_info_text(i: dict) -> str:
    L = [f"package   : {i['package']}  (framework {i['framework']})  grade {i['grade']}", f"root      : {i['root']}/", f"zip       : {i['zip']}", f"            {i['bytes'] / 1e6:.2f} MB  sha256 {i['sha256']}",
         f"prepare   : {i['prepare']}   runtime.max_run_s {i['max_run_s']}", "dances    :"]
    L += [f"  {d['name']:<22s} trigger {str(d['trigger']):<8s} window {d['window_s']} s  {'enabled ' if d['enabled'] else 'DISABLED'}{' EXPERIMENTAL' if d['experimental'] else ''}  onnx sha256 {d['onnx_sha256'][:12]}…" + (f"  music {d['music_file']} offset {d['music_offset_s']:+g}s vol {d['music_volume']}" if d.get("music") else "  music off") for d in i["dances"]]
    if i["experimental_reasons"]:
        L.append("EXPERIMENTAL: " + i["experimental_reasons"].splitlines()[0])
    L.append("integrity : " + ("assets/manifest.sha256 == every model file, music files present: OK" if not i["problems"] else "PROBLEMS: " + "; ".join(i["problems"])))
    L += ["", size_md(i["size"])]
    return "\n".join(L)


def _suffix(grade: str, admitted: bool) -> str:
    return ("" if admitted else "_UNADMITTED") + ("" if grade == "formal" else "_EXPERIMENTAL")


VOICE_ROWS = [("程序启动成功", "`./start.sh` 启动成功，服务开始监听（机器人不动）"), ("检查中", "F1+F3 被接受（进入舞蹈选择）"), ("舞蹈准备就绪", "进入舞蹈选择，等待舞蹈键"),
              ("开始舞蹈，请保持安全距离", "按下某个舞蹈键：实时准入检查（静默）通过后先播报，播报结束再等 announce_wait_s（默认 0.5 s）才接管"), ("急停", "双击 START（照常交还 WalkRun）"), ("阻尼模式", "L2+B（原有 PASSIVE 路径）")]


def voice_md() -> list[str]:
    return ["| 语音 | 触发条件 |", "|---|---|"] + [f"| “{a}” | {b} |" for a, b in VOICE_ROWS]


def _notes(entries: list[dict], cfginfo: dict, dcfg: dict, rep: dict, grade: str, why: list[str], admitted: bool, rules: dict, pname: str = "<package>", size: dict | None = None, root_name: str = DEFAULT_ROOT) -> str:
    """The generated status page of a package (grade, dances, chords, music, sizes), written NEXT to the zip as <pkg>.info.md. Operator documentation = the root README.md."""
    chords = cfginfo["chords"]
    rows = "\n".join(f"| `{e['name']}` | `{chords[e['name']]}` | {'启用' if e.get('enabled', True) else '禁用'} | {e['dance_s']:.2f} s（窗口 {e['window_s']:g} s） | {e['grade']} | {'PASS' if e.get('admitted') else '**未准入**'} | `{e['onnx_sha256'][:12]}…` |" for e in entries)
    par = rep.get("python_replica_vs_cpp_max_abs") or {}
    parx = "，".join(f"{k} {v:.1e}" for k, v in par.items() if isinstance(v, float)) or "-"
    music_on = [e["name"] for e in entries if e.get("_music")]
    music_line = "无（所有舞蹈 `music: false`，`audio/` 仅 `.keep`）" if not music_on else "、".join(music_on)
    L = [f"# PartyMimic 部署包 {pname}（固定 C++ 模板 {framework_version()}，config.yaml 驱动）", "",
         f"- 生成 {now()}；**包等级：{grade.upper()}**" + (f"（{'；'.join(why)}）" if why else ""),
         f"- 解压根目录：`{root_name}/`；zip 内只有这一个顶层目录。",
         f"- 音乐：{music_line}。",
         f"- 离线准入：{'PASS（Sim2Sim / ONNX 一致性 / 评估）——只允许进入有保护的真机试验，尚无真机结论' if admitted else '**UNADMITTED：禁止上机**'}；开发机 x86 check + selfcheck：{'PASS' if rep.get('passed') else ('跳过' if not rep.get('attempted') else 'FAIL')}；C++ 与 Python 复刻最大动作差：{parx}",
         f"- 按键：`{PREPARE_CHORD}`（可在 config.yaml 改）进入舞蹈选择 → 再按该舞蹈自己的舞蹈键启动；双击 START = 交还 WalkRun，L2+B = 紧急阻尼（固定，不可配置）。操作步骤见仓库根目录 README.md。", "",
         "| 舞蹈 | 舞蹈键 | 状态 | 时长 | 等级 | 准入 | policy.onnx sha256 |", "|---|---|---|---|---|---|---|", rows, ""]
    if size:
        L += ["## 包体积", "", size_md(size), ""]
    return "\n".join(L) + "\n"


def build_package(entries: list[dict], dcfg: dict, pname: str, out_dir: Path, grade: str = "formal", grade_reasons=(), allow_unadmitted: bool = False, build_check: bool | None = None,
                  log=None, extra: dict | None = None, root_name: str = DEFAULT_ROOT) -> dict:
    """Stage framework + config.yaml + assets, run the dev checks, write the zip (+ sha256), verify permissions and an extracted-tree `check`."""
    log = log or Logger(out_dir / "package.log")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", root_name or ""):
        die(f"--root-name must be a single safe directory name (got {root_name!r})", 6)
    admitted = all(e.get("admitted") for e in entries)
    if not admitted and not allow_unadmitted:
        die("a model of this package is NOT admitted (offline Sim2Sim / ONNX parity / eval gate): refusing to build a deployment package (offline inspection only: --allow-unadmitted -> UNADMITTED)", 5)
    base = out_dir / pname
    stage = base / root_name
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
    (stage / "audio").mkdir(exist_ok=True)   # dance music (PCM) of the package; per-dance settings: config.yaml dances[].audio (a dance without music simply has `music: false`)
    audio_info = {}
    for e in entries:
        mu = e.get("_music")
        if mu:
            shutil.copy2(mu["src"], stage / "audio" / mu["file"])
            audio_info[e["name"]] = dict(file=mu["file"], offset_s=mu["offset_s"], volume=mu["volume"], sha256=sha256(stage / "audio" / mu["file"]), **check_pcm(stage / "audio" / mu["file"]))
            audio_info[e["name"]]["timing"] = audio_timing(audio_info[e["name"]]["seconds"], e.get("dance_s"), e.get("window_s"), mu["offset_s"])
            rec = (e.get("audio") or {}) if Path(mu["src"]).parent == Path(e.get("dir") or "") else {}   # the plan the model's own music was built with
            audio_info[e["name"]]["audio_synced"] = bool(rec)
            if rec:
                audio_info[e["name"]].update(plan_kind=rec.get("kind"), plan_sha256=rec.get("plan_sha256"), plan_summary=rec.get("plan_summary"), motion_seconds=rec.get("motion_seconds"))
                if rec.get("plan"):
                    audio_info[e["name"]]["playback"] = playback(rec["plan"], audio_info[e["name"]]["seconds"], e.get("dance_s") or audio_info[e["name"]]["seconds"], e.get("window_s"), mu["offset_s"])
    if not audio_info:
        (stage / "audio" / ".keep").write_text("")   # keeps the (empty) directory in the zip: drop <dance>.pcm here and set `music: true` in config.yaml
    _check_audio_sync(entries, audio_info, log)
    cfg_text, cfginfo = render_config(entries, pname, dcfg.get("site_overrides"), chords=(extra or {}).get("chords"))
    (stage / "config.yaml").write_text(cfg_text)
    (stage / MANIFEST).write_text(manifest_lines((e["name"], stage / "assets" / e["name"]) for e in entries))   # internal model-integrity list (verified by the binary at every start / load)
    for e in entries:   # the library copy is the reference: what was copied must equal the registered hashes
        for f, h in (("policy.onnx", "onnx_sha256"), ("policy_params.txt", "params_sha256"), ("motion.bin", "motion_sha256")):
            if sha256(stage / "assets" / e["name"] / f) != e[h]:
                die(f"package staging: assets/{e['name']}/{f} differs from the library hash {h}", 6)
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
    info = dict(package_grade=grade, grade_reasons=list(grade_reasons), disabled=[e["name"] for e in entries if not e.get("enabled", True)], package=pname, framework_version=framework_version(), root=root_name, template=True, deploy_config=dict(name=dcfg["name"], sha256=dcfg["_sha256"]),
                dances=[dict(name=e["name"], dance=e["dance"], run=e["run"], iteration=e["iteration"], grade=e["grade"], admitted=e.get("admitted"), chord=cfginfo["chords"][e["name"]], enabled=bool(e.get("enabled", True)), window_s=e["window_s"],
                             dance_seconds=e["dance_s"], sha256=dict(onnx=e["onnx_sha256"], params=e["params_sha256"], motion=e["motion_sha256"]), clip=e.get("clip"), run_timeline=tls[e["name"]],
                             sim2sim=(e.get("admission") or {}).get("sim2sim"), onnx_parity=(e.get("admission") or {}).get("onnx_parity"), eval_gate=(e.get("admission") or {}).get("eval_gate"),
                             admission_provenance=(e.get("admission") or {}).get("provenance")) for e in entries],
                audio=audio_info, built=now(), admitted_offline=admitted, unadmitted_override=bool(allow_unadmitted and not admitted), run_caps=cfginfo["caps"], rules=rules, cpp_dev_selfcheck=rep,
                real_robot_status="NOT TESTED ON THE ROBOT. This package never connects to a robot by itself; ./start.sh only listens, the robot moves only after F1+F3 and a dance chord on the remote (no authorisation or confirmation step; see the repository README.md).")
    info.update(extra and {k: v for k, v in extra.items() if k != "chords"} or {})
    sz = stage_size_table(stage)
    info["size_table"] = sz
    # the package itself stays minimal (no admission record / status page inside the zip). They are written NEXT to the zip: <pkg>.admission.json and <pkg>.info.md.
    write_json(out_dir / f"{pname}.admission.json", info)
    (out_dir / f"{pname}.info.md").write_text(_notes(entries, cfginfo, dcfg, rep, grade, list(grade_reasons), admitted, rules, pname, sz, root_name))
    if not admitted:   # the only marker kept inside: an unadmitted package must never be mistaken for a deployable one
        (stage / "UNADMITTED_DO_NOT_DEPLOY.txt").write_text("Offline admission (Sim2Sim / ONNX parity / eval gate) did NOT pass. Do not put this package on a robot.\n")
    # zip (explicit file list; every entry with explicit unix mode)
    zpath = out_dir / f"{pname}.zip"
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    if zpath.exists():
        zpath.unlink()
    zc = dcfg.get("zip") or {}
    mode_of = lambda v, d: int(v, 8) if isinstance(v, str) else int(v if v is not None else d)
    scripts = write_zip(zpath, stage, files, mode_of(zc.get("script_mode"), 0o755), mode_of(zc.get("data_mode"), 0o644), root=root_name)
    zperm = verify_zip_permissions(zpath, scripts, tuple(zc.get("verify_extractors", ("unzip", "bsdtar", "python"))), root=root_name)
    log("zip permissions verified", **{k: v for k, v in zperm["extractors"].items()})
    # the finished ZIP is extracted and checked as a whole by the template binary: config.yaml valid, every dance's model files == their sha256
    zident = dict(extracted_check="dev build not run (skipped)")
    b = dev_template_build(log) if bc else {"ok": False}
    if b.get("ok"):
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(td)
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env={**os.environ, **b["env"], "PM_ROOT": str(Path(td) / root_name), "PM_LOGS": str(Path(td) / "l")}, timeout=300)
            if r.returncode:
                die("zip check FAILED: the template binary rejects the extracted package: " + (r.stdout + r.stderr)[:400], 6)
            zident = dict(extracted_check="OK: " + r.stdout.strip().splitlines()[0])
    log("zip verified", **zident)
    (out_dir / f"{pname}.zip.sha256").write_text(f"{sha256(zpath)}  {zpath.name}\n")
    out = dict(zip=str(zpath), sha256=sha256(zpath), size=zpath.stat().st_size, deploy_cfg=dcfg["name"], root=root_name, zip_identity=zident, stage=str(stage), admitted=admitted, selfcheck=rep.get("passed"), zip_permissions=zperm,
               grade=grade, dances=[e["name"] for e in entries])
    out["size_table"] = zip_size_table(zpath)
    log("package built", **{k: v for k, v in out.items() if k not in ("zip_permissions", "size_table")})
    (out_dir / f"{pname}.size.md").write_text(size_md(out["size_table"]) + "\n")
    return dict(out, info=info)


def package(run: Run, dcfg: dict, allow_unadmitted: bool = False, build_check: bool | None = None, log=None, compare_to: str | Path | None = None, grade: str = "formal", grade_reasons=()) -> dict:
    """`./pm package` / one-click: register the run's admitted final model (idempotent) and build the single-dance package of the fixed template."""
    log = log or Logger(run.logs / "package.log")
    if not dcfg.get("template"):
        die(f"deploy config {dcfg.get('name')} is a legacy per-package compiled-assets config: use --deploy-cfg cpp_g1_v4 (the default)", 6)
    meta = REG.register(run, grade=grade, grade_reasons=grade_reasons, allow_unadmitted=allow_unadmitted, log=log)
    # the model's own music (rendered / cropped / time-stretched by `register`, or backfilled for a historical entry) ships with a single-dance package too - before this, only
    # `pack --dances` attached music, so `./pm package` / one-click silently produced a package without it.
    if not (Path(meta["dir"]) / "music.pcm").is_file():
        REG.backfill_audio(meta["name"], log)
        meta = REG.load(meta["name"])
    meta = dict(meta, _music=music_source(meta, None))
    ok = bool(meta.get("admitted"))
    tag = f"{run.dance.name}_{run.id}_it{int(meta['iteration']):06d}_{dcfg['name']}" + _suffix(grade, ok)
    pname = f"{dcfg.get('package_prefix', 'partymimic_cpp')}_{tag}"
    run.deploy.mkdir(parents=True, exist_ok=True)
    res = build_package([meta], dcfg, pname, run.deploy, grade, grade_reasons, allow_unadmitted, build_check, log, extra=dict(dance=run.dance.name, run=run.id, iteration=meta["iteration"], clip=meta.get("clip")))
    write_json(run.deploy / "latest.json", res)
    return res


def pack_grade(entries: list[dict], force_experimental: bool = False) -> tuple[str, list[str]]:
    """Package grade = EXPERIMENTAL when any ENABLED member is experimental (marking only: no behavioural difference). A disabled experimental member is listed in ADMISSION.json (`disabled`) and does not change the grade."""
    why = []
    for e in entries:
        if e.get("grade") != "formal" and e.get("enabled", True):
            why.append(f"{e['name']}: " + ("; ".join(e.get("grade_reasons") or []) or "experimental"))
    if force_experimental:
        why.append("requested with --experimental")
    return ("experimental" if why else "formal"), why


def bundle(names: list[str], dcfg: dict, out_dir: Path | None = None, pname: str | None = None, chords: dict | None = None, experimental: bool = False, allow_unadmitted: bool = False,
           build_check: bool | None = None, log=None, disable: list[str] | None = None, music: dict | None = None, auto_register: bool = True, root_name: str = DEFAULT_ROOT) -> dict:
    """`./partymimic.sh pack --dances a,b,c`: ONE template package from library models. names[i] may carry its own trigger chord via `name:L1+B`; `chords` overrides; `disable` = dances shipped with
    `enabled: false`. Chords are auto-assigned in CHORD_ORDER (never L2+B). The first ENABLED dance is the default (pre-warmed first).
    A name that is not in the library yet is resolved to the best offline-ADMITTED run of that dance and registered first (auto_register);
    an unadmitted library entry is never packaged unless allow_unadmitted is given (marked UNADMITTED)."""
    from .core import RESULTS
    if not dcfg.get("template"):
        die(f"deploy config {dcfg.get('name')} is a legacy per-package compiled-assets config: use --deploy-cfg cpp_g1_v4 (the default)", 6)
    entries, ch = [], dict(chords or {})
    off = set(disable or [])
    for n in names:
        nm, _, c = n.partition(":")
        m = REG.resolve_model(nm, auto_register=auto_register, allow_unadmitted=allow_unadmitted, log=log)   # not in the library yet: best offline-admitted run of this dance, registered first
        if c:
            ch[nm] = c
        if (music or {}).get(nm) is None and not (Path(m["dir"]) / "music.pcm").is_file():
            REG.backfill_audio(nm, log)      # a model registered before the audio chain existed gets its music here (no retraining, no run needed)
            m = REG.load(nm)
        entries.append(dict(m, chord=ch.get(nm), enabled=nm not in off, _music=music_source(m, (music or {}).get(nm))))
    bad_music = set(music or {}) - {e["name"] for e in entries}
    if bad_music:
        die(f"--music / --music-offset / --music-volume names not in the package: {sorted(bad_music)}", 6)
    miss = off - {e["name"] for e in entries}
    if miss:
        die(f"--disable names not in the package: {sorted(miss)}", 6)
    pw = _params_consistency(entries)
    if pw:
        die(pw, 6)
    grade, why = pack_grade(entries, experimental)
    ok = all(e.get("admitted") for e in entries)
    pname = pname or (f"{dcfg.get('package_prefix', 'partymimic_cpp')}_pack_" + "_".join(e["name"] for e in entries)[:80] + f"_{dcfg['name']}" + _suffix(grade, ok))
    out_dir = out_dir or (REG.registry_root().parent / "dist")
    out_dir.mkdir(parents=True, exist_ok=True)
    return build_package(entries, dcfg, pname, out_dir, grade, why, allow_unadmitted, build_check, log, extra=dict(chords={e["name"]: e["chord"] for e in entries if e.get("chord")}), root_name=root_name)


def _params_consistency(entries: list[dict]) -> str:
    """Robot-level parameters (joint order, kp, kd, limits, velocity / effort limits) must be identical for every dance of one config.yaml (the guardian holds the robot with ONE parameter set)."""
    def robot(m):
        t = (Path(m["dir"]) / "policy_params.txt").read_text()
        return [l for l in t.splitlines() if l.split(" ")[0] in ("joint_names", "kp", "kd", "pos_lo", "pos_hi", "vel_lim", "effort_lim")]
    if len(entries) < 2:
        return ""
    ref = robot(entries[0])
    for e in entries[1:]:
        if robot(e) != ref:
            return f"dance '{e['name']}' has different robot-level parameters (kp / kd / joint limits / velocity + effort limits) than '{entries[0]['name']}': all dances of one config.yaml must share them"
    return ""


def pack_summary(out: dict) -> str:
    """Final table of `pack`: dance, chord, window, grade, enabled + the exact next commands."""
    info = out.get("info") or {}
    rows = info.get("dances") or []
    L = [f"[pm] package grade: {str(out['grade']).upper()}   admitted={out['admitted']}   dev-selfcheck={out['selfcheck']}", f"[pm] package: {out['zip']}", f"     sha256 {out['sha256']}  {out['size'] / 1e6:.1f} MB",
         "", f"{'dance':<22} {'chord':<9} {'window':>8} {'grade':<13} enabled", "-" * 64,
         f"{'(prepare)':<22} {PREPARE_CHORD:<9} {'':>8} {'':<13} (F1+F3 enters dance selection; then press a dance chord)"]
    for r in rows:
        L.append(f"{r['name']:<22} {r['chord']:<9} {r['window_s']:>7g}s {str(r['grade']).upper():<13} {'yes' if r.get('enabled', True) else 'NO (enabled: false)'}")
    zp = Path(out["zip"])
    root = out.get("root") or DEFAULT_ROOT
    L += ["", "next (PC -> robot, see README \"真机验证（ARM64）\"):", f"  scp {zp} {zp}.sha256 <user>@<robot-ip>:~/",
          f"  ssh <user>@<robot-ip> 'cd ~ && sha256sum -c {zp.name}.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new && unzip -q {zp.name} -d ~/pm_new && cd ~/pm_new/{root} && ./build.sh --jobs 4'",
          "  on the robot: ./start.sh   (then remote: F1+F3 -> dance chord)"]
    return "\n".join(L)


def pack_interactive() -> list[str]:
    """PC-side picker (TTY only, not a robot confirmation flow): numbered library list, type numbers and / or names separated by space or comma."""
    ms = REG.list_models()
    if not ms:
        die("the dance library is empty", 6)
    if not sys.stdin.isatty():
        die("`pack` without --dances needs a terminal; give --dances a,b,c", 6)
    print(list_library())
    ans = input("dances to pack (numbers or names, comma / space separated; first = default): ").replace(",", " ").split()
    names = []
    for t in ans:
        if t.isdigit() and 1 <= int(t) <= len(ms):
            names.append(ms[int(t) - 1]["name"])
        elif t in {m["name"] for m in ms}:
            names.append(t)
        else:
            die(f"'{t}' is not in the library", 6)
    if not names:
        die("nothing selected", 6)
    return names


def list_library(as_json: bool = False) -> str:
    """`./partymimic.sh list`: table of the dance library + the chord each dance would get by default (informational)."""
    ms = REG.list_models()
    ch = assign_chords([m["name"] for m in ms]) if ms and len(ms) <= MAX_DANCES else {}
    if as_json:
        return json.dumps([dict(m, default_chord=ch.get(m["name"])) for m in ms], indent=1, ensure_ascii=False, default=str)
    L = [f"library: {REG.registry_root()}",
         f"{'#':>2} {'name':<22} {'source (dance/run)':<26} {'it':>6} {'dur s':>6} {'window':>6} {'grade':<13} {'adm':<4} {'Sim2Sim':<8} {'size MB':>7}  {'default chord':<9} registered"]
    for i, m in enumerate(ms, 1):
        L.append(f"{i:>2} {m['name']:<22} {str(m['dance']) + '/' + str(m['run']):<26} {m['iteration']:>6} {m['dance_s'] or 0:>6.1f} {m['window_s'] or 0:>6g} {str(m['grade']).upper():<13} {'yes' if m['admitted'] else 'NO':<4} {m['sim2sim']:<8} {m['size_mb']:>7.1f}  {ch.get(m['name'], '-'):<9} {m['registered']}")
    if not ms:
        L.append("  (empty: finish a ./partymimic.sh run, or `./pm register <dance>[ --run-id R]`)")
    return "\n".join(L)


# -----------------------------------------------------------------------------------------------------------------------------  package grade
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
    if m.get("allow_qa_fail"):
        why.append("kinematic QA failure was explicitly allowed for experimental training")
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
    if pp:  # a post-processed reference is never part of the validated default recipe (opt-in tool, no training-benefit claim)
        why.append(f"reference motion post-processed (--postprocess {pp.get('profile', '?')}: {'+'.join(pp.get('steps') or [])}; {str(pp.get('status', 'experimental')).upper()}): not the validated default recipe")
    if dcfg["name"] != FORMAL_DEPLOY_CFG:
        why.append(f"deploy config '{dcfg['name']}' != {FORMAL_DEPLOY_CFG}")
    return ("experimental" if why else "formal"), why

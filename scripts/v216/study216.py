#!/usr/bin/env python
"""V2.16 地面标定与运动跟踪研究驱动：臂配置生成 + 单 GPU 串行、可断点恢复的“训练→评估”队列步。

与 V2.15 `research/v215/train/study.py` 的关系：同一套模式（复制冻结配方 → 追加开关 → `pm run --foreground`
→ 独立评估器），差别只有三处，都是本轮预登记的要求：
  1. 动作目录通过**预写 `results/<dance>/pm/index.json` 的 run 条目**绑定（`pm run` 没有 `--motion-dir`；
     `supervisor.train_argv` 读 `run.meta["motion_dir"]`），D0/D1 两条数据臂各自显式绑定，不依赖舞蹈默认值。
  2. 不传 `--allow-concurrent`：`cli.py:205-210` 的 GPU 守卫只统计**训练**进程，串行队列不需要绕过它；
     另加训练前预检（发现别的 run 的活训练器就先等），避免与孤儿训练器并发。
  3. run id 与配方 `name` 故意不同（`v216_<舞>_<臂>` vs `v216cfg_<舞>_<臂>`），使 tmux 会话
     `pm-<dance>-<run_id>` 与生产会话隔离（`Run.session_names`）。

对照臂复用 V2.15 已训好的 checkpoint（`REUSE`），不重跑同配方同种子的训练：训练代码 `src/partymimic` 本轮未改动，
`v215_base_seed3` / `v215_kunpp_base` / `v215_diy_base` 的 `args.json` 已核对为“冻结生产配方 + --ground_weld +
对应种子 + 对应 D0 动作目录”，复用前会再逐键核对一次（`check_args`），不一致即判该臂失败。

用法（仓库根目录）：
  .venv/bin/python scripts/v216/study216.py --stage A1 --dry-run
  .venv/bin/python scripts/v216/study216.py --stage A1
  .venv/bin/python scripts/v216/study216.py --stage A1 --eval-only
  .venv/bin/python scripts/v216/study216.py --stage A1 --arms d1,r1a --train-only
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path[:0] = [str(REPO / "pipeline"), str(REPO / "src")]

# 臂配方直接放在 pipeline/configs/train/ 下，文件名 = 配方 name（v216cfg_<舞>_<臂>.yaml）：
# manifest / index 记录的是 tcfg["name"]，`pm resume` 会用 load_cfg("train", name) 重新加载，
# 放在子目录里会让 name 无法解析（load_cfg 只对带后缀的名字按路径处理）。
CFG_DIR = Path("pipeline/configs/train")
OUT_DIR = Path("research/v216/train/study")
LOG_DIR = Path("research/v216/train/logs")
STATE = Path("research/v216/train/state216.json")
DEPLOY_CFG = "cpp_g1_v4"

# 与 V2.15 研究完全相同的 8 工况网格（评估器口径冻结）
CONDS = ["nominal", "delay20ms", "hard_delay25ms", "fric0.5", "hard_fric0.35", "kp0.85", "push_fwd0.5", "stress_combo"]

DANCES = {
    "tyt": dict(
        dance="tyt_c3", base="pipeline/configs/train/robust_d_v1.yaml", allow_qa_fail=False,
        d0=("results/tyt_c3/motions/tyt_c3_padded", "results/tyt_c3/motions/tyt_c3/tyt_c3.npz"),
        d1=("results/tyt_c3/motions/tyt_c3_gcal_padded", "results/tyt_c3/motions/tyt_c3_gcal/tyt_c3_gcal.npz"),
    ),
    "kun": dict(
        dance="kun_v2", base="pipeline/configs/train/robust_d_v1.yaml", allow_qa_fail=False,
        d0=("results/kun_v2/motions/kun_v2_ppcontactret_padded", "results/kun_v2/motions/kun_v2_ppcontactret/kun_v2_ppcontactret.npz"),
        d1=("results/kun_v2/motions/kun_v2_ppcontactret_gcal_padded", "results/kun_v2/motions/kun_v2_ppcontactret_gcal/kun_v2_ppcontactret_gcal.npz"),
    ),
    "diy": dict(
        dance="diy_repair", base="pipeline/configs/train/v213_slew.yaml", allow_qa_fail=True,
        d0=("results/diy_repair/motions/diy_repair_padded", "results/diy_repair/motions/diy_repair/diy_repair.npz"),
        d1=("results/diy_repair/motions/diy_repair_gcal_padded", "results/diy_repair/motions/diy_repair_gcal/diy_repair_gcal.npz"),
    ),
}

# (舞蹈, 臂) -> 已训好的同配方同种子对照 run（不重跑训练，只用 V2.16 评估器重评）
REUSE = {
    ("tyt", "d0s3"): "v215_base_seed3",
    ("kun", "d0"): "v215_kunpp_base",
    ("diy", "d0"): "v215_diy_base",
}

ARMS = {
    "d0": dict(kind="control", data="D0", flags=[],
               note="对照：冻结生产配方 + 显式 --ground_weld，原始生产参考（未标定）"),
    "d0s3": dict(kind="control", data="D0", flags=[], seed=3,
                 note="同配方换种子对照（seed 3），用于噪声带与成对复核"),
    "d1": dict(kind="data", data="D1", flags=[],
               note="数据臂：动作目录换成 <clip>_gcal_padded（groundcal v1.1，仅根 Z 标定），配方与 D0 逐项相同"),
    "r1a": dict(kind="reward", data="D0", flags=["--v19_pen_w=0.5"],
                note="实际足底几何穿透惩罚（14 个足底采样点最低点 − 半径，relu(−hs−1mm)/10mm 平方；无标签、仅训练期）"),
    "r1b": dict(kind="reward", data="D0", flags=["--v19_pen_w=2.0"], note="R1 权重扫描高档"),
    "r2a": dict(kind="reward", data="D0", flags=["--v19_slip_w=0.5"],
                note="接地门控（足底高度 ≤12 mm）的接触点水平速度惩罚；无标签"),
    "r2b": dict(kind="reward", data="D0", flags=["--v19_slip_w=2.0"], note="R2 权重扫描高档"),
    "r3": dict(kind="reward", data="D1", flags=["--v19_swing_w=0.5"],
               note="摆动期足底高度跟踪；**只在 D1 上跑**（PLAN §3.4 修订 4：未标定参考上该门在支撑期 29–79% 打开）"),
    "r4a": dict(kind="reward", data="D1", flags=["--contact_feat=sole", "--contact_labels", "@LABELS@"],
                note="接触指示改用足底几何（sole_h=12 mm）；只在 D1 上跑（组合实验）"),
    "r4b": dict(kind="reward", data="D1", flags=["--contact_feat=sole", "--contact_labels", "@LABELS@", "--cr_consist=0.5"],
                note="R4a + 支撑期悬空一致项；只在 D1 上跑（组合实验）"),
    "r5a": dict(kind="reward", data="D0", flags=["--v19_root_drift_w=1.0"],
                note="根 XY 漂移惩罚（世界根位置为特权量，不进观测；仅训练期）"),
    "r5c": dict(kind="reward", data="D0", flags=["--v19_root_drift_w=0.3"],
                note="R5 低权重档（C2，PLAN §11.4：R5a 在 seed0 上破 yaw 护栏、seed3 上代价仍在带外）"),
    "r5d": dict(kind="reward", data="D0", flags=["--v19_root_drift_w=0.1"],
                note="R5 更低权重档（C2）"),
    "r5b": dict(kind="reward", data="D0", flags=["--v19_root_drift_w=5.0"], note="R5 权重扫描高档"),
    "w1": dict(kind="wrist", data="D0", flags=["--wrist_frame=pelvis", "--wrist_kernel=0.05"],
               note="骨盆坐标系手腕奖励低权重扫描（生产为 world 0.5）"),
    "d1r5a": dict(kind="reward", data="D1", flags=["--v19_root_drift_w=1.0"],
                  note="组合：D1（标定参考）+ R5a（根 XY 漂移惩罚）；PLAN §8 阶段 C 的 D1+最佳 R"),
    "w2": dict(kind="wrist", data="D0", flags=["--wrist_frame=pelvis", "--wrist_kernel=0.15"],
               note="骨盆坐标系手腕奖励低权重扫描（生产为 world 0.5）"),
}

# 阶段定义（PLAN §8）。eval_its 是该阶段要评估的 checkpoint 迭代。
STAGES = {
    "A1": dict(dkey="tyt", arms=["d0", "d0s3", "d1", "r1a", "r1b", "r2a", "r2b", "r5a", "r5b", "w1", "w2"],
               iters=2000, eval_its=(2000,)),
    "A2": dict(dkey="kun", arms=["d0", "d1", "r1a", "r1b", "r2a", "r5a", "w1"], iters=2000, eval_its=(2000,)),
    "A3": dict(dkey="diy", arms=["d0", "d1", "r1a", "r2a", "r5a"], iters=2000, eval_its=(2000,)),
    # ---- B：6000 轮 + 第二种子成对复核（PLAN §7）。臂名加 `s3` 后缀 = 同开关换 seed 3。
    #      TYT：A1 通过的是 r5a（漂移）；D1 虽在压力工况护栏破口，但它是预登记阶段 C 组合（D1+R3 / R4 / 最佳 R）的必需对照，故一并升到 6000。
    "B1": dict(dkey="tyt", arms=["d0", "d0s3", "d1", "d1s3", "r5a", "r5as3"], iters=6000, eval_its=(2000, 6000)),
    # KUN 没有 V2.15 的 seed3 对照，B2 新训 d0s3 与 r1as3。
    "B2": dict(dkey="kun", arms=["d0", "d0s3", "r1a", "r1as3", "r1b", "r1bs3", "r5a", "r5as3"], iters=6000, eval_its=(2000, 6000)),
    # ---- C：组合实验（PLAN §8）：D1 + 最佳 R（r5a）、D1 + R3（摆动足高，只可在 D1）、D1 + R4a/R4b（足底接触特征 + 支撑悬空）。
    #      对照 = d1（B1/C1 自身）。R4 需要 --labels-dir（默认 research/v216/train/labels/<dkey>）。
    "C1": dict(dkey="tyt", arms=["d1", "r3", "r4a", "r4b", "d1r5a"], iters=6000, eval_its=(2000, 6000)),
    # C2：R5 低权重扫描（TYT + KUN），两个种子各一档；只补未跑过的臂。
    "C2": dict(dkey="tyt", arms=["r5c", "r5cs3", "r5d", "r5ds3"], iters=6000, eval_its=(2000, 6000)),
    "C3": dict(dkey="kun", arms=["r5c", "r5cs3", "r5d", "r5ds3"], iters=6000, eval_its=(2000, 6000)),
}

# 逐键核对训练参数时关心的键（其余 train_args 不参与判定）
CHECK_KEYS = ("seed", "ground_weld", "motion_dir", "wrist_kernel", "wrist_std_mult", "wrist_frame", "contact_reward",
              "w_target_limit", "std_scale", "contact_feat", "cr_consist", "contact_labels",
              "v19_pen_w", "v19_slip_w", "v19_swing_w", "v19_root_drift_w", "v19_vel_w", "v19_soft_pos_w")
CORE_KEYS = ("seed", "ground_weld", "motion_dir")


LABELS_DIR: str | None = None  # 由 --labels-dir 设置；仅 R4a/R4b 需要（sidecar 目录必须在动作目录之外）


def arm_of(name: str) -> dict:
    """臂定义。允许在既有臂名后加 `s<seed>` 后缀得到同开关、换种子的臂（B/C 阶段的成对复核复用它）：
    `r1bs3` == ARMS["r1b"] + seed=3，run_id / cfg 名自动带上后缀。"""
    if name in ARMS:
        return ARMS[name]
    for k in sorted(ARMS, key=len, reverse=True):
        if name.startswith(k) and len(name) > len(k) and name[len(k)] == "s" and name[len(k) + 1:].isdigit():
            out = dict(ARMS[k])
            out["seed"] = int(name[len(k) + 1:])
            out["base_arm"] = k
            return out
    raise SystemExit(f"未知臂 {name}")


def default_labels_dir(dkey: str) -> str:
    """R4a/R4b 的 sidecar 目录默认值：research/v216/train/labels/<dkey>（在动作目录之外，由 build_labels 生成）。"""
    return str(REPO / "research/v216/train/labels" / dkey)


def arm_flags(dkey: str, name: str, labels_dir: str | None = None) -> list[str]:
    a = arm_of(name)
    labels_dir = labels_dir or LABELS_DIR or (default_labels_dir(dkey) if any("@LABELS@" in f for f in a["flags"]) else None)
    flags = ["--ground_weld"] + list(a["flags"])
    if any(f == "@LABELS@" for f in flags):
        if not labels_dir:
            raise SystemExit(f"臂 {name} 需要 --labels-dir（sidecar 目录必须放在动作目录之外，见 PLAN §5/§8）")
        flags = [labels_dir if f == "@LABELS@" else f for f in flags]
    if a.get("seed"):
        flags.append(f"--seed={a['seed']}")
    return flags


def run_id(dkey: str, name: str) -> str:
    return REUSE.get((dkey, name), f"v216_{dkey}_{name}")


def cfg_name(dkey: str, name: str) -> str:
    return f"v216cfg_{dkey}_{name}"


def cfg_path(dkey: str, name: str) -> Path:
    return CFG_DIR / f"{cfg_name(dkey, name)}.yaml"


def motion(dkey: str, data: str) -> tuple[Path, Path]:
    md, mn = DANCES[dkey]["d0" if data == "D0" else "d1"]
    return REPO / md, REPO / mn


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"stages": {}, "meta": {"conds": CONDS, "deploy_cfg": DEPLOY_CFG}}


def save_state(path: Path, st: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def make_cfg(dkey: str, name: str, dry: bool) -> Path:
    """复制该舞蹈的冻结生产配方为新文件（不原地改），把开关追加到 train_args 末尾（argparse 后者生效）。"""
    p = cfg_path(dkey, name)
    flags = arm_flags(dkey, name)
    out = []
    for ln in (REPO / DANCES[dkey]["base"]).read_text().splitlines():
        if ln.startswith("name:"):
            out.append(f"name: {cfg_name(dkey, name)}")
        elif ln.startswith("description:"):
            out.append(f'description: "V2.16 研究 {dkey}/{name}：{DANCES[dkey]["base"]} + {" ".join(flags)}"')
        else:
            out.append(ln)
    idx = next(i for i, ln in enumerate(out) if ln.startswith("supervisor:"))
    out[idx:idx] = [f"  - {f}" for f in flags]
    txt = "\n".join(out) + "\n"
    if p.exists() and p.read_text() != txt:
        raise SystemExit(f"{p} 已存在且内容不同：配方或开关被改动，请先删除或换臂名")
    if not dry and not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
    return p


def ensure_index_entry(dkey: str, name: str, dry: bool) -> dict:
    """预写 run 条目（绝对 motion_dir / motion_npz + train_cfg）——`pm run` 的动作绑定机制。"""
    d = DANCES[dkey]
    idx_p = REPO / "results" / d["dance"] / "pm" / "index.json"
    idx = json.loads(idx_p.read_text())
    rid = run_id(dkey, name)
    md, mn = motion(dkey, arm_of(name)["data"])
    want = {"layout": "nested", "train_cfg": cfg_name(dkey, name), "motion_dir": str(md), "motion_npz": str(mn),
            "note": f"V2.16 {dkey}/{name}: {arm_of(name)['note']}"}
    cur = idx["runs"].get(rid)
    if cur is not None:
        for k in ("train_cfg", "motion_dir", "motion_npz"):
            if cur.get(k) != want[k]:
                raise SystemExit(f"index 条目 {rid} 的 {k}={cur.get(k)!r} 与预期 {want[k]!r} 不一致：拒绝覆盖已有 run")
        return want
    if not dry:
        want["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
        idx["runs"][rid] = want
        tmp = idx_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(idx, indent=1, ensure_ascii=False))
        os.replace(tmp, idx_p)
    return want


def expected_args(dkey: str, name: str) -> dict:
    from pmpipe import supervisor as SV
    import yaml
    tcfg = yaml.safe_load((REPO / DANCES[dkey]["base"]).read_text())
    # 训练器默认值（train.py argparse）：这些键若既不在 train_args 也不在臂开关里，就必须等于默认，
    # 否则“对照臂其实开着别的项”会漏检。
    defaults = {"wrist_frame": "world", "contact_feat": "ankle", "cr_consist": 0.0, "v19_pen_w": 0.0, "v19_slip_w": 0.0,
                "v19_swing_w": 0.0, "v19_root_drift_w": 0.0, "v19_vel_w": 0.0, "v19_soft_pos_w": 0.0}
    exp = dict(defaults)
    exp.update(SV.parse_argv_to_dict(list(tcfg["train_args"]) + arm_flags(dkey, name)))
    exp["seed"] = arm_of(name).get("seed", int(tcfg.get("seed", 0)))
    exp["ground_weld"] = True
    exp["motion_dir"] = str(motion(dkey, arm_of(name)["data"])[0])
    return {k: exp[k] for k in CHECK_KEYS if k in exp}


def check_args(dkey: str, name: str, args: dict) -> dict:
    """逐键核对实际训练参数与预期（用于复用臂与新臂的训练后校验）。"""
    exp = expected_args(dkey, name)
    mismatch, absent = [], []
    for k, v in exp.items():
        if k not in args:
            absent.append(k)
            continue
        got = args[k]
        if isinstance(v, float) or isinstance(got, float):
            same = isinstance(got, (int, float)) and abs(float(got) - float(v)) <= 1e-9
        else:
            same = got == v
        if not same:
            mismatch.append(dict(key=k, expected=v, got=got))
    return dict(expected=exp, mismatch=mismatch, absent=absent, absent_core=[k for k in CORE_KEYS if k in absent])


def train_cmd(dkey: str, name: str, iters: int) -> list[str]:
    d = DANCES[dkey]
    cmd = ["./pm", "run", d["dance"], "--run-id", run_id(dkey, name), "--train-cfg", str(cfg_path(dkey, name)),
           "--deploy-cfg", DEPLOY_CFG, "--foreground", "--stop-after", "train", "--no-eval", "--no-tb", "--no-package",
           "--no-gate", "--iters", str(iters)]
    if d["allow_qa_fail"]:
        cmd.append("--allow-qa-fail")
    return cmd


def wait_foreign_trainers(our_run_dir: Path, log) -> None:
    """队列是串行的：若 GPU 上还有别的 run 的活训练器（孤儿 / 上一条臂的尾巴），先等它结束再启动。"""
    from pmpipe import core
    while True:
        lines = [l for l in core.train_procs() if str(our_run_dir) not in l]
        if not lines:
            return
        log(f"[wait ] 别的 run 仍在训练，先等待：{lines[0][:160]}")
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--arms", default=None, help="逗号分隔的臂名（默认该阶段全部）")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--eval-its", default=None, help="逗号分隔，默认为阶段定义")
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--state", default=str(STATE))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--labels-dir", default=None, help="R4a/R4b 的 contact sidecar 目录（必须放在动作目录之外）")
    ap.add_argument("--smoke-ok", action="store_true",
                    help="允许 --iters < 1000 的冒烟目标（注意：目标必须 ≥ train_args 的 --log_every=25，"
                         "否则 train_log.csv 不会写出任何行，supervisor 永远等不到 train_done 并空转重启）")
    a = ap.parse_args()
    global LABELS_DIR
    LABELS_DIR = a.labels_dir

    stg = STAGES[a.stage]
    dkey = stg["dkey"]
    d = DANCES[dkey]
    names = stg["arms"] if not a.arms else [n.strip() for n in a.arms.split(",")]
    for n in names:
        arm_of(n)  # 未知臂在这里报错
    iters = a.iters or stg["iters"]
    if iters < 1000 and not a.smoke_ok:
        raise SystemExit(f"--iters {iters} < 1000：训练日志每 25 轮写一行，低于该量级的目标会让 supervisor "
                         f"永远等不到 train_done（实测 20 轮目标空转 14 次重启）。确需冒烟请加 --smoke-ok 且 iters ≥ 25。")
    eval_its = tuple(int(x) for x in a.eval_its.split(",")) if a.eval_its else tuple(stg["eval_its"])
    state_p, out_dir = Path(a.state), Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    st = load_state(state_p)
    srec = st["stages"].setdefault(a.stage, {"dance": d["dance"], "dkey": dkey, "iters": iters, "eval_its": list(eval_its),
                                             "reps": a.reps, "seed": a.seed, "arms": {}})
    if srec["arms"] and (srec["iters"] != iters or srec["eval_its"] != list(eval_its)):
        print(f"[warn ] 阶段 {a.stage} 已有状态，iters {srec['iters']}→{iters} / eval_its {srec['eval_its']}→{list(eval_its)}；"
              f"训练会从 last.pt 续训到新目标，评估按新 eval_its 补", flush=True)
        srec["iters"], srec["eval_its"] = iters, list(eval_its)

    for name in names:
        arm = arm_of(name)
        rid = run_id(dkey, name)
        reuse = (dkey, name) in REUSE
        rec = srec["arms"].setdefault(name, {"run": rid, "reuse": reuse, "kind": arm["kind"], "data": arm["data"],
                                             "flags": arm_flags(dkey, name), "train_rc": None, "evals": {}, "args_check": None})
        run_dir = REPO / "results" / d["dance"] / "runs" / rid
        train_dir = run_dir / "train"
        logf = open(LOG_DIR / f"{dkey}_{name}.log", "a")

        def log(*x):
            msg = " ".join(str(i) for i in x)
            print(msg, flush=True)
            logf.write(msg + "\n")
            logf.flush()

        md, _ = motion(dkey, arm["data"])
        log(f"\n===== [{a.stage}] {dkey}/{name} ({arm['kind']}, data {arm['data']}, reuse={reuse}) run={rid}")
        log(f"      motion_dir={md}")
        if not reuse:
            make_cfg(dkey, name, a.dry_run)
            entry = ensure_index_entry(dkey, name, a.dry_run)
            log(f"      index entry: train_cfg={entry['train_cfg']} motion_dir={entry['motion_dir']}")
            cmd = train_cmd(dkey, name, iters)
            log(f"[plan ] {' '.join(cmd)}")
        else:
            log(f"      复用 V2.15 对照 run {rid}（不重跑训练）")
        if a.dry_run:
            logf.close()
            continue

        # ---- 训练（可断点：supervisor 自己从 last.pt 续训）----
        if not reuse and not a.eval_only and rec.get("train_rc") != 0:
            wait_foreign_trainers(train_dir, log)
            t0 = time.time()
            with open(LOG_DIR / f"{dkey}_{name}.train.log", "a") as tl:
                rc = subprocess.run(train_cmd(dkey, name, iters), cwd=REPO, stdout=tl, stderr=subprocess.STDOUT).returncode
            rec["train_rc"], rec["train_seconds"] = rc, round(time.time() - t0, 1)
            save_state(state_p, st)
            log(f"[train] rc={rc} ({rec['train_seconds']} s)")

        # ---- 训练参数核对（复用臂与新臂都做：绑定失败会在这里被抓到）----
        aj = train_dir / "args.json"
        if aj.exists():
            chk = check_args(dkey, name, json.loads(aj.read_text()))
            rec["args_check"] = chk
            if chk["mismatch"] or chk["absent_core"]:
                log(f"[FAIL ] {name}: 训练参数与预期不一致 {json.dumps(chk, ensure_ascii=False)}")
                rec["evals"]["args"] = "args mismatch"
                save_state(state_p, st)
                logf.close()
                continue
            log(f"[args ] {name}: {len(chk['expected'])} 键核对通过（absent {chk['absent']}）")
        else:
            log(f"[args ] {name}: {aj} 不存在，跳过核对")

        if a.train_only or (not reuse and rec.get("train_rc") != 0 and not a.eval_only):
            logf.close()
            continue

        # ---- 评估（独立评估器；主口径 + D1 臂的跨口径次要诊断）----
        import torch
        from pmpipe import evaluator as EV
        jobs = [(md, "", "primary")]
        if arm["data"] == "D1":
            jobs.append((motion(dkey, "D0")[0], "__xrefD0", "cross"))
        for it in eval_its:
            for jdir, suffix, caliber in jobs:
                key = f"{it}{suffix}"
                out_p = out_dir / f"{dkey}_{name}__it{it}{suffix}.json"
                if out_p.exists() or rec["evals"].get(key) == 0:
                    log(f"[skip ] {name} it{it}{suffix}")
                    continue
                cp = train_dir / f"ckpt_{it:06d}.pt"
                if not cp.exists():
                    log(f"[miss ] {name} it{it}: {cp} 不存在")
                    continue
                t0 = time.time()
                log(f"[eval ] {name} it{it}{suffix} caliber={caliber} dir={jdir} reps={a.reps}")
                try:
                    res = EV.evaluate(str(cp), str(jdir), a.reps, a.seed, hard=True, conds=CONDS, ground_weld=True)
                    res["study"] = dict(stage=a.stage, dance=d["dance"], dkey=dkey, arm=name, kind=arm["kind"], data=arm["data"],
                                        flags=arm_flags(dkey, name), note=arm["note"], iteration=it, run=rid, reuse=reuse,
                                        caliber=caliber, motion_dir=str(jdir))
                    tmp = out_p.with_suffix(".tmp")
                    tmp.write_text(json.dumps(res, ensure_ascii=False))
                    os.replace(tmp, out_p)
                    rec["evals"][key] = 0
                    nom = res["conditions"]["nominal"]
                    log(f"[done ] {name} it{it}{suffix}: balance {res['scores']['balance']:.1f} fidelity {res['scores']['fidelity']:.1f} "
                        f"surv_robust {res['scores']['survival_robust']:.2f} mpjpe_nom "
                        f"{'None' if nom['mpjpe_mm'] is None else format(nom['mpjpe_mm'], '.1f') + 'mm'} "
                        f"mpjpe_zfree {format(nom['mpjpe_zfree_mm'], '.1f') + 'mm'} "
                        f"drift_end {format(nom['drift_end_m'], '.3f') + 'm'} ({time.time() - t0:.0f}s)")
                except Exception as e:  # 记录后继续；状态已落盘，可重跑
                    rec["evals"][key] = f"{type(e).__name__}: {e}"
                    log(f"[fail ] {name} it{it}{suffix}: {type(e).__name__}: {e}")
                save_state(state_p, st)
                gc.collect()
                torch.cuda.empty_cache()
        logf.close()

    if not a.dry_run:                      # --dry-run 不得落盘（否则会给真跑留下空的阶段记录）
        save_state(state_p, st)
    bad = []
    for name in names:
        r = srec["arms"][name]
        if (isinstance(r.get("train_rc"), int) and r["train_rc"] != 0) or any(v != 0 for v in (r.get("evals") or {}).values()):
            bad.append(name)
    print(f"[end  ] 阶段 {a.stage} {'（dry-run，未落盘）' if a.dry_run else '状态已保存'}；未完成的臂：{bad}", flush=True)
    if bad and not a.dry_run:
        sys.exit(1)


if __name__ == "__main__":
    main()

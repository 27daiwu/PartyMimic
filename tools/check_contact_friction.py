"""Checks that the domain randomization's contact friction really reaches MuJoCo's contacts (V2.15).

Two independent readings of the same setup:
  1. what the randomizer writes into the batched sim model (per env): the sliding friction of the robot geoms and of
     the ground, the torsional friction of the feet and of the ground, and the geoms' contact dimension (condim);
  2. the friction MuJoCo computes for the foot-ground contacts of env 0 (the robot lowered onto the floor until its
     feet touch): ``mjContact.friction`` (2 sliding, 1 torsional, 2 rolling) and ``mjContact.dim``.
MuJoCo combines a pair elementwise by the maximum, and a geom with the higher priority decides the contact's friction
and condim alone; the torsional / rolling components are used only at condim >= 4 / 6. So this is what the check
looks for:
  * ground selected (``--ground_weld``): the ground sits at the bottom of the range and the robot's sampled sliding
    friction decides the contact; without it the floor keeps MuJoCo's 1.0 and masks every sample below it;
  * torsion (``--dr_torsion``): the foot-ground contacts must have dim >= 4 and carry the sampled torsion.

With ``--dr_torsion`` on a GPU it also steps the batched solver for 60 steps with the robot standing on its
feet: MuJoCo-Warp's sparse Jacobian + Newton solver returns NaN as soon as a condim >= 4 contact goes active,
so ``make_sim`` gives torsion runs the dense Jacobian and this check guards that.

    python tools/check_contact_friction.py --robot g1mj [--envs 4] [--dr_torsion 0.002,0.02] [--no-ground_weld] [--seed 0]
Exit code 0 = every enabled term reaches the contacts; 1 = at least one does not (or nothing could be read).
"""

import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default="g1mj")
parser.add_argument("--envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--dr_torsion", type=str, default="", help="lo,hi (as in train.py); '' = the MJCF's")
parser.add_argument("--ground_weld", action="store_true", default=True)
parser.add_argument("--no-ground_weld", dest="ground_weld", action="store_false")
parser.add_argument("--json", type=str, default=None, help="also write the full result here")
args = parser.parse_args()

import dataclasses  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.scene import Scene  # noqa: E402
from mjlab.sim import Simulation  # noqa: E402

import partymimic.dr as pm_dr  # noqa: E402
from partymimic.dr import TORSION_FOOT_BODIES, DomainRandomizer, XiLayout  # noqa: E402
from partymimic.env import make_scene_cfg, make_sim  # noqa: E402
from partymimic.robot import get_robot  # noqa: E402


class _Env:
    """What DomainRandomizer reads from the environment: the batched sim, the robot entity and the scene."""

    def __init__(self, robot, num_envs: int, device: str):
        self.device, self.N, self.num_envs = device, num_envs, num_envs
        self.scene = Scene(make_scene_cfg(robot, num_envs), device=device)
        model = self.scene.compile()
        pm_dr.raise_torsion_condim(model, robot)  # before put_model: the row budget is sized from the condim there
        self.sim = Simulation(num_envs=num_envs, cfg=make_sim(robot), model=model, device=device)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]
        self.cmd_delay = torch.zeros(num_envs, dtype=torch.long, device=device)


def main() -> int:
    torch.manual_seed(args.seed)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    robot = pm_dr.apply_cli(get_robot(args.robot), {"dr_torsion": args.dr_torsion})
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, ground_weld=args.ground_weld or bool(args.dr_torsion)))
    env = _Env(robot, args.envs, dev)
    layout = XiLayout(robot, dev)
    rnd = DomainRandomizer(robot, layout, env, eval_mode=False)
    xi = torch.zeros(args.envs, layout.dim, device=dev)
    rnd.startup(xi)

    mj, sim = env.sim.mj_model, env.sim
    name = lambda g: mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f"geom{int(g)}"  # noqa: E731
    body = lambda g: (mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, int(mj.geom_bodyid[int(g)])) or "").split("/")[-1]  # noqa: E731
    fric = sim.model.geom_friction.detach().cpu().numpy()  # (N, ngeom, 3): sliding, torsional, rolling
    condim = sim.model.geom_condim.detach().cpu().numpy()  # (ngeom,): mjlab keeps condim shared by all envs
    condim = condim[0] if condim.ndim == 2 else condim
    ground = rnd.ground_geoms.cpu().numpy()
    # the geoms the contacts are read on: the DR selection, or (ground_weld off: mjlab's floor is on its own static body,
    # which the local geom_bodyid == 0 rule does not select) the geoms welded to the world, to show what the floor does
    ground_all = ground if len(ground) else np.nonzero(pm_dr.ground_geom_mask(mj, True))[0]
    feet = getattr(rnd, "torsion_geoms", torch.zeros(0, dtype=torch.long)).cpu().numpy()
    robot_geoms = rnd.friction_geoms.cpu().numpy()
    xi_f = xi[:, layout.slices["friction"]].flatten().tolist()
    xi_t = xi[:, layout.slices["torsion"]].flatten().tolist() if "torsion" in layout.slices else None
    print(f"robot {robot.name}: {mj.ngeom} geoms, {len(robot_geoms)} friction geoms, {len(feet)} torsion geoms, "
          f"{len(ground)} ground geoms ({[name(g) for g in ground[:4]]})", flush=True)
    print(f"ground_weld {robot.dr.ground_weld}, torsion_range {robot.dr.torsion_range}, friction_range {robot.dr.friction_range}, "
          f"xi friction {[round(x, 3) for x in xi_f]}, xi torsion {xi_t}", flush=True)

    # ---- 1. what the randomizer wrote ----
    out = {"robot": robot.name, "ground_weld": robot.dr.ground_weld, "torsion_range": robot.dr.torsion_range,
           "friction_range": list(robot.dr.friction_range), "xi_friction": xi_f, "xi_torsion": xi_t,
           "model": {}, "contacts": []}  # fmt: skip
    for label, ids in (("ground", ground), ("torsion", feet), ("robot", robot_geoms)):
        if not len(ids):
            continue
        out["model"][label] = {"n": int(len(ids)), "geoms": [name(g) for g in ids[:8]],
                               "sliding": [float(fric[:, ids, 0].min()), float(fric[:, ids, 0].max())],
                               "torsional": [float(fric[:, ids, 1].min()), float(fric[:, ids, 1].max())],
                               "condim": sorted({int(c) for c in condim[ids].flatten()}),
                               "priority": sorted({int(p) for p in mj.geom_priority[ids]})}  # fmt: skip
        m = out["model"][label]
        print(f"  {label:7s}: sliding {m['sliding'][0]:.4f}..{m['sliding'][1]:.4f}, torsional {m['torsional'][0]:.5f}..{m['torsional'][1]:.5f}, "
              f"condim {m['condim']}, priority {m['priority']}", flush=True)

    # ---- 2. what MuJoCo computes for env 0's foot-ground contacts ----
    mj.geom_friction[:] = fric[0]  # env 0's sampled values (the CPU model is a scratch copy from here on)
    mj.geom_condim[:] = condim
    d = mujoco.MjData(mj)
    q = robot.default_joint_pos_list()
    free = None
    for j in range(mj.njnt):
        adr = mj.jnt_qposadr[j]
        if mj.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            free = adr
            d.qpos[adr : adr + 7] = (0.0, 0.0, 1.2, 1.0, 0.0, 0.0, 0.0)
        elif mj.jnt_type[j] != mujoco.mjtJoint.mjJNT_BALL:
            jn = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, j)
            d.qpos[adr] = q[robot.joint_names.index(jn)] if jn in robot.joint_names else 0.0
    assert free is not None, "no free joint: the robot cannot be placed on the floor"
    ground_set = {int(g) for g in ground_all}
    foot_set = {int(g) for g in feet} or {g for g in robot_geoms if body(g) in TORSION_FOOT_BODIES}
    foot_set = {int(g) for g in foot_set}
    pairs = lambda: [(int(d.contact[i].geom[0]), int(d.contact[i].geom[1])) for i in range(d.ncon)  # noqa: E731
                     if {int(d.contact[i].geom[0]), int(d.contact[i].geom[1])} & ground_set
                     and ({int(d.contact[i].geom[0]), int(d.contact[i].geom[1])} - ground_set) & foot_set]  # fmt: skip
    for _ in range(2000):  # lower the robot until a foot touches the floor
        mujoco.mj_forward(mj, d)
        if pairs():
            break
        d.qpos[free + 2] -= 0.002
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom[0]), int(c.geom[1])
        if not ({g1, g2} & ground_set) or not (({g1, g2} - ground_set) & foot_set):
            continue
        gr = next(iter({g1, g2} - ground_set))
        gg = next(iter({g1, g2} & ground_set))
        pr, pg = int(mj.geom_priority[gr]), int(mj.geom_priority[gg])
        fr, fg = mj.geom_friction[gr], mj.geom_friction[gg]
        exp = fr if pr > pg else (fg if pg > pr else np.maximum(fr, fg))
        rule = f"priority {pr}>{pg}: the foot's" if pr > pg else (f"priority {pg}>{pr}: the ground's" if pg > pr else "max of the pair")
        out["contacts"].append({"geoms": [name(gg), name(gr)], "dim": int(c.dim), "rule": rule,
                                "friction": [round(float(x), 6) for x in c.friction],
                                "expected": [round(float(x), 6) for x in (exp[0], exp[0], exp[1], exp[2], exp[2])],
                                "foot": [round(float(x), 5) for x in fr], "ground": [round(float(x), 5) for x in fg]})  # fmt: skip
    print(f"  {len(out['contacts'])} foot-ground contacts at root z {float(d.qpos[free + 2]):.3f}", flush=True)
    for c in out["contacts"][:6]:
        print(f"    {c['geoms'][0]} x {c['geoms'][1]}: dim {c['dim']}, friction {c['friction']}, expected {c['expected']} ({c['rule']})", flush=True)

    # ---- verdicts ----
    ok = True
    if not out["contacts"]:
        print("FAIL: no foot-ground contact to read", flush=True)
        return _finish(out, False)
    for c in out["contacts"]:
        if max(abs(a - b) for a, b in zip(c["friction"], c["expected"])) > 1e-6:
            print(f"FAIL: {c['geoms'][1]}: contact friction {c['friction']} != {c['expected']} ({c['rule']})", flush=True)
            ok = False
    masked = [c for c in out["contacts"] if c["rule"].startswith("max") and c["ground"][0] > c["foot"][0]]
    if masked:
        print(f"FAIL: the ground's {masked[0]['ground'][0]:.3f} masks the robot's sampled {masked[0]['foot'][0]:.3f} on "
              f"{len(masked)}/{len(out['contacts'])} foot contacts (ground_weld {robot.dr.ground_weld})", flush=True)
        ok = False
    else:
        print(f"OK: sliding friction of the contacts is the robot's sampled value "
              f"({[c['friction'][0] for c in out['contacts'][:3]]}; rule: {out['contacts'][0]['rule']})", flush=True)
    if robot.dr.torsion_range is not None:
        dims = sorted({c["dim"] for c in out["contacts"]})
        tor = [c["friction"][2] for c in out["contacts"]]
        if min(dims) < 4:
            print(f"FAIL: contact dim {dims} < 4 - MuJoCo ignores the torsional friction of these contacts "
                  f"(foot condim {out['model']['torsion']['condim']}, ground condim {out['model']['ground']['condim']})", flush=True)
            ok = False
        elif xi_t is not None and abs(tor[0] - xi_t[0]) > 1e-6:
            print(f"FAIL: contact torsional friction {tor[0]:.5f} != the sampled {xi_t[0]:.5f}", flush=True)
            ok = False
        else:
            print(f"OK: contact torsional friction = the sampled {tor[0]:.5f} at dim {dims}", flush=True)
    else:
        print(f"NOTE: no torsion DR - the contacts use the MJCF's torsional friction "
              f"{out['contacts'][0]['friction'][2]} at dim {sorted({c['dim'] for c in out['contacts']})}", flush=True)
    if robot.dr.torsion_range is not None and dev.startswith("cuda"):
        # The batched engine has to accept the raised condim *and stay finite*. MuJoCo-Warp's sparse
        # Jacobian + Newton solver returns NaN (free-joint qvel) as soon as a condim >= 4 contact goes
        # active, which is why make_sim() switches torsion runs to the dense Jacobian; step the robot
        # standing on its feet (the pose the CPU pass found) and watch for NaN.
        jac = mujoco.mjtJacobian(int(mj.opt.jacobian)).name
        try:
            ent = env.robot
            qpos = torch.as_tensor(np.asarray(d.qpos), dtype=torch.float32, device=dev)
            N = args.envs
            q = qpos[7:][None].expand(N, -1).contiguous()
            origin = env.scene.env_origins[0].reshape(-1)[:3]
            ent.write_root_link_pose_to_sim(torch.cat((qpos[:3] + origin, qpos[3:7]))[None].expand(N, 7).contiguous())
            ent.write_root_link_velocity_to_sim(torch.zeros(N, 6, device=dev))
            ent.write_joint_position_to_sim(q)
            ent.write_joint_velocity_to_sim(torch.zeros_like(q))
            ent.set_joint_position_target(q)
            bad = None
            for t in range(60):
                sim.step()
                if bool(torch.isnan(sim.data.qpos).any()):
                    bad = t
                    break
            if bad is None:
                print(f"OK: the GPU solver stays finite for 60 steps with the raised condim (jacobian {jac})", flush=True)
            else:
                print(f"FAIL: the GPU solver returns NaN at step {bad} with the raised condim (jacobian {jac})", flush=True)
                ok = False
        except Exception as e:  # noqa: BLE001
            print(f"FAIL: the GPU solver rejects the raised condim: {str(e)[:200]}", flush=True)
            ok = False
    return _finish(out, ok)


def _finish(out: dict, ok: bool) -> int:
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
    print("RESULT:", "ok" if ok else "FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

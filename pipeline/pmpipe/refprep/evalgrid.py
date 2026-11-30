"""V1.9 B1 - training-evaluator grid (GPU; V1.1 evaluator, 14 conditions x 8 reps, seed 1234) of the ablation models on the COMMON (original) reference and on their OWN reference.
ALWAYS run under the shared GPU lock:   flock /tmp/pm_gpu.lock python -m pmpipe.refprep.evalgrid --keys A C0 ...     (one invocation = a few minutes; never hold the lock > 20 min)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..core import Dance, read_json, write_json
from .clcompare import models


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--keys", nargs="*", default=None); ap.add_argument("--dance", default="shuo_ai_ni"); ap.add_argument("--reps", type=int, default=8); ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args(); d = Dance(a.dance); M = models(d); out = d.dir / "v19/B_ref/grid"; out.mkdir(parents=True, exist_ok=True)
    from .. import evaluator as E
    for k in (a.keys or list(M)):
        ck, own = M[k]
        if not Path(ck).exists():
            print(f"[skip] {k}: {ck} missing", flush=True); continue
        for rn, ref in (("original_ref", d.padded_dir), ("own_ref", Path(own).parent)):
            f = out / f"{k}_{rn}.json"
            if f.exists():
                continue
            if rn == "own_ref" and Path(own) == d.padded_npz:
                write_json(f, read_json(out / f"{k}_original_ref.json")); continue  # identical reference: reuse
            r = E.evaluate(str(ck), str(ref), a.reps, a.seed); write_json(f, r)
            print(k, rn, json.dumps({x: round(v, 3) for x, v in r["scores"].items() if isinstance(v, (int, float))}), flush=True)


if __name__ == "__main__":
    main()

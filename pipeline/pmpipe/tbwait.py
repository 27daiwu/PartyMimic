#!/usr/bin/env python3
"""Start TensorBoard only after the trainer has written a valid training row.

Used as the first half of the `tensorboard` tmux window. `./partymimic.sh`/`./pm` announce the URL
only after this returns 0; a failed/crashed training run (fatal preflight record) never gets a URL.
"""
from __future__ import annotations

import argparse
import math
import sys
import time

from .core import Dance
from .preflight import read_fatal_error

_URL_FILE = "tensorboard.url"


def valid_training_data(run) -> bool:
    """A real training row, not an empty/header-only or partially written CSV."""
    rows = run.train_rows(1)
    if not rows:
        return False
    row = rows[0]
    try:
        if int(float(row.get("iteration", 0))) <= 0:
            return False
        for k in ("wm_loss", "pi_loss", "v_loss", "sim_rew", "term_frac", "it_per_s"):
            if not math.isfinite(float(row[k])):
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def url_file(run):
    return run.logs / _URL_FILE


def write_url(run, port: int) -> str:
    url = f"http://localhost:{int(port)}"
    url_file(run).parent.mkdir(parents=True, exist_ok=True)
    url_file(run).write_text(url + "\n")
    return url


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dance", required=True); ap.add_argument("--run-id", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds to wait for the first valid row")
    a = ap.parse_args(argv)
    run = Dance(a.dance).run(a.run_id)
    deadline = time.time() + a.timeout
    while True:
        if valid_training_data(run):
            url = write_url(run, a.port)
            print(f"[pm] tensorboard: {url}", flush=True)
            return 0
        fatal = read_fatal_error(run)
        if fatal:
            print(f"[pm] tensorboard: not started; training stopped on {fatal.get('kind', 'a deterministic error')}: {fatal.get('title', '')}", flush=True)
            return 1
        if run.done("train_done"):
            print("[pm] tensorboard: not started; training finished without valid training rows", flush=True)
            return 1
        if time.time() >= deadline:
            print(f"[pm] tensorboard: not started; no valid training row within {a.timeout:g}s", flush=True)
            return 1
        time.sleep(max(0.2, a.poll))


if __name__ == "__main__":
    sys.exit(main())

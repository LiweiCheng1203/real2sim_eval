"""Run disjoint workers with a fresh native renderer per episode."""

import os
from protocol import CAMS, CASES, HERE, O
from concurrent.futures import ThreadPoolExecutor
import subprocess, time


def worker(t):
    index = dict(align=1, grind_solid=2, shiguan=0)[t]
    errors = []
    for r in CASES:
        if r["task"] != t:
            continue
        c = r["case"]
        paths = [O / "logged/v1" / t / c / (cam + ".npz") for cam in CAMS[1:]]
        if all(p.exists() for p in paths):
            continue
        now = time.monotonic()
        log = O / (t + "_" + c + ".log")
        with log.open("w") as f:
            ok = subprocess.run(
                ["bash", str(HERE / "v1.sh"), t, c],
                env=dict(os.environ, GPU=str(index)),
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if ok.returncode != 0 or not all(p.exists() for p in paths):
            errors.append((t, c))
        print(t, c, ok.returncode, round(time.monotonic() - now, 2), flush=True)
    return errors


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        errors = sum(list(pool.map(worker, ["shiguan", "grind_solid", "align"])), [])
    assert not errors, errors

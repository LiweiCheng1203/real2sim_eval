"""RoboSimReady 7f2aa14, offline ARX2 adapter. Scoring and ROI routines come from verified sources."""

import os, ast, csv, hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import cv2
from scipy.ndimage import uniform_filter  # noqa: F401 - original SSIM
from eval_sink import DATA, CAMS, read_json as J

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
E = HERE.parent
O = Path(os.environ.get("O", E / "results/robosimready_check_20261212/appearance"))
I = O.parent / "interaction/six"
M = DATA.parents[1] / "scenes_mujoco4"
CASES = J(I / "manifest.json")
EP = {
    (r["task"], r["case"], r["version"]): r
    for r in csv.DictReader(open(I / "episodes.csv"))
}
assert len(CASES) == 30 and len(EP) == 60
META = J(DATA / "depth/camera_alignment.json")["cameras"]
K = J(next((DATA / "hardware").glob("*/calibration.json")))
VERS = ["v1", "mujoco"]
LABEL = {"v1": "V1", "mujoco": "MuJoCo"}
PHASES = ["start", "settled", "mid", "end"]
ARM = ["left", "right"]


def sha(f):
    with open(f, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def pinned(filename, checksum, funcs, constants=""):
    path = HERE / "pinned" / (filename + ".py")
    assert sha(path) == checksum, path
    nodes = [
        x
        for x in ast.parse(path.read_text()).body
        if (isinstance(x, ast.FunctionDef) and x.name in funcs.split())
        or (
            isinstance(x, ast.Assign)
            and any(
                getattr(t, "id", None) in constants.split()
                for t in ast.walk(x.targets[0])
            )
        )
    ]
    assert len(nodes) == len(funcs.split()) + len(constants.split())
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), "exec"), globals())


pinned(
    "recording",
    "65c92536f0de3a1383cb2dd8eea2021cb49a17e557f25ebd21e4b984aaa01a82",
    "contact_events",
    "HOLD_BAND GRIP_TICK CREEP_STEPS",
)
raw_events = globals()["contact_events"]
pinned(
    "metrics",
    "5bb551ae0cd623fb9e07053cc2b9de1346e220b3a6fb7f87a1958dcc3dfbc2c5",
    "to_gray psnr ssim stereo_depth view_shift held_out",
    "STEREO_BASELINE_M REGION_M OBJECT_MARGIN_M SHIFT_PX MISSING_DEPTH_ERROR",
)
import sys

metrics = sys.modules[__name__]  # noqa: F841 - globals of controls.py
pinned(
    "controls",
    "b52b0125eca9281120c621c55ce187fb4b123cc718af61d4aae53b3bb3dfb35b",
    "film_steps box_region real_region object_regions appearance",
    "HALF",
)


def contact_events(rec):
    return rec.events


def pad_center(rec, step):
    return rec.eef[step]


def mjpath(t, c):
    return (
        M
        / {
            "shiguan": "shiguan/refinement_03/experiments/rack_pegs",
            "align": "align_v3/runs",
            "grind_solid": "grind_solid/iteration_01/runs",
        }[t]
        / c
    )


def records(t, c):
    z = np.load(I / "robot" / t / (c + ".npz"))
    out = {}
    log = {
        arm: NS(
            ns=z[arm + "_ns"],
            eef=z[arm + "_eef"],
            grip=z[arm + "_grip"],
            rig=NS(opening=lambda g: 0.08 * (1 - g)),
        )
        for arm in ARM
    }
    for a, r in log.items():
        assert np.all(np.diff(r.ns) >= 0)
        r.events = raw_events(r)
        assert 0 < r.events["settled"] < r.events["opening"] < len(r.ns) - 2
        if t != "shiguan":
            r.cams = [CAMS[0], a + "_wrist_0"]
            out[a] = r
    if t == "shiguan":
        r = log["right"]
        l = log["left"]
        op = l.events["opening"]
        idx = np.argmin(abs(r.ns - l.ns[op]))
        assert r.events["settled"] < r.events["opening"] < idx < len(r.ns) - 2
        r.eef[idx] = l.eef[op]
        r.events["opening"] = int(idx)
        r.cams = list(CAMS)
        out["handover"] = r
    return out


def plan(t, c, clocks):
    recs = records(t, c)
    out = {}
    for cam in CAMS:
        ts = np.asarray(clocks[cam + "_rgb"], dtype=np.int64) * 1000000
        assert np.all(np.diff(ts) >= 0) and all(
            np.array_equal(ts, np.asarray(clocks[cam + p], np.int64) * 1000000)
            for p in ("_ir_left", "_ir_right")
        )
        rows = []
        for arm, r in recs.items():
            if cam not in r.cams:
                continue
            for phase, step in zip(PHASES, film_steps(r)):  # noqa: F821 - pinned controls.py
                idx = int(np.argmin(abs(ts - r.ns[step])))
                rows.append(
                    dict(
                        arm=arm,
                        phase=phase,
                        step=int(step),
                        index=idx,
                        ns=int(ts[idx]),
                        dt_ms=(int(ts[idx]) - int(r.ns[step])) / 1e6,
                    )
                )
        out[cam] = rows
    return out


def intr(cam):
    m = META[cam]
    k = K["cameras"][m["calibration_key"]]["intrinsics"]
    return [k[i] for i in ["fx", "cx", "fy", "cy"]]


def wr(path, data):
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **data)
    file.with_suffix(".tmp").replace(file)


def video(t, c, cam):
    return O / "data" / t / c / (cam + ".npz")


def point(t, c, cam):
    return O / "projection" / t / c / (cam + ".npz")


def csvwrite(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def readcsv(path):
    return list(csv.DictReader(open(path)))

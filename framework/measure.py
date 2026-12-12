"""Extract paired real-only foreground appearance and depth plus visible-object observations on fixed RGB exposures."""

import hashlib
import os
import pickle
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.append("/dev/shm/sam3_env/.venv/lib/python3.11/site-packages")
import av
from eval_sink import DATA, L, loc
from eval_sink import read_json as J
from metrics import calibration, registered

if not __debug__:
    raise RuntimeError("Run without -O so data validation stays enabled")

cv2.setNumThreads(1)
E = Path("/mnt/data/clw/project/real2sim_eval")
F = Path(os.getenv("F", E / "results/framework_20261212"))
CAM = "base_0"
VERS = ("v1", "mujoco")
GROUPS = {
    "shiguan": [
        ["test tube"],
        ["white holder", "yellow test tube rack", "plastic cup"],
    ],
    "grind_solid": [["white pestle", "white bowl"], ["white square tray"]],
    "align": [["wooden block", "toy brick"], ["wooden shape sorting board"]],
}
NAMES = {
    "shiguan": [["tube_5", "tube_1", "tube_2"], ["tube5", "tube0", "tube1"]],
    "grind_solid": [["mortar", "pestle", "small_bowl"], ["mortar", "pestle", "rest"]],
    "align": [["piece_left", "piece_right"], ["block0", "block1"]],
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sim(p, sel, meta):
    h = hashlib.sha256()
    with (p / "frames.lz4").open("rb", buffering=8 << 20) as f:
        for i in range(meta["frames"]):
            mats = []
            for sh, ty in (
                ((480, 640, 3), "u1"),
                ((4, 480 * 640), "u1"),
                ((480, 640), "<u2"),
            ):
                a = f.read(4)
                (size,) = struct.unpack("<I", a)
                b = f.read(size)
                h.update(a)
                h.update(b)
                if i in sel:
                    im = np.empty(sh, ty)
                    decoded = L.LZ4_decompress_safe(b, im.ctypes.data, size, im.nbytes)
                    if decoded != im.nbytes:
                        raise ValueError(f"Invalid LZ4 frame {i} in {p}")
                    mats.append(im)
            if mats:
                yield (
                    i,
                    mats[0],
                    mats[1].T.copy().view("<f4").reshape(480, 640),
                    mats[2],
                )
        assert h.hexdigest() == meta["sha256"] and not f.read(1)


def source(p, sel, n, fmt):
    with av.open(str(p)) as f:
        s = f.streams.video[0]
        s.thread_count = 1
        for i, r in enumerate(f.decode(s)):
            if i in sel:
                if fmt != "rgb24":
                    assert r.format.name == fmt
                yield i, r.to_ndarray(format=fmt)
        assert i == n - 1


def moments(rgb, z, mask, xy):
    y, x = np.nonzero(mask)
    a = len(x)
    if a < 12:
        return [a] + [np.nan] * 10
    color = np.median(rgb[y, x], 0)
    d = z[y, x]
    good = d > 0
    d = d[good]
    if len(d) > 10:
        xyz = np.column_stack((xy[y[good], x[good]] * d[:, None], d))
        center = np.median(xyz, axis=0)
        spread = np.median(np.abs(d - center[2]))
    else:
        center = [np.nan] * 3
        spread = np.nan
    return [a, np.mean(x), np.mean(y), *center, spread, *color, len(d)]


def ssim_map(a, b):
    def mu(x):
        return cv2.blur(x, (7, 7), borderType=cv2.BORDER_REFLECT)

    x = cv2.transform(a.astype("f4"), np.array([[1 / 3, 1 / 3, 1 / 3]], "f4"))
    y = cv2.transform(b.astype("f4"), np.array([[1 / 3, 1 / 3, 1 / 3]], "f4"))
    u, v = mu(x), mu(y)
    return ((2 * u * v + 2.55**2) / (u * u + v * v + 2.55**2)) * (
        (2 * (mu(x * y) - u * v) + 7.65**2)
        / (mu(x * x) - u * u + mu(y * y) - v * v + 7.65**2)
    )


def extract(item):
    t, c = item
    out = F / "samples" / t / (c + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        return str(out)
    p = Path(t) / "val" / c
    raw = DATA / "raw" / p
    info = J(E / "results/streams" / t / c / CAM / "verified.json")
    n = info["n"]
    cl = pickle.load((raw / "image_timestamps.pkl").open("rb"))
    ts = np.array(cl[CAM + "_rgb"], np.int64)
    assert (
        n == len(ts)
        and np.all(np.diff(ts) >= 0)
        and all(np.array_equal(ts, cl[CAM + k]) for k in ["_ir_left", "_ir_right"])
    )
    grid = np.arange(ts[0], ts[-1], 200)  # 5 Hz, plus final exposure
    cand = np.searchsorted(ts, grid).clip(1, n - 1)
    sel = set(
        [0, n - 1]
        + np.where(
            abs(ts[cand] - grid) < abs(ts[cand - 1] - grid), cand, cand - 1
        ).tolist()
    )
    mp = DATA / "masks" / p / (CAM + "_masks.mkv")
    dp = DATA / "depth" / p / (CAM + "_depth.mkv")
    rp = raw / (CAM + "_rgb.mp4")
    for path in (mp, dp, rp):
        assert sha(path) == info["source_sha256"][str(path)]
    acts = sha(raw / "action_traces.pkl")
    sims = []
    for v in VERS:
        path = loc(v, t, c, CAM)
        meta = J(path / "meta.json")
        assert meta == info["sim"][v]
        prov = meta["provenance"]
        assert acts == prov.get("action_sha256", prov.get("recorded_actions_sha256"))
        sims.append(sim(path, sel, meta))
    sources = [
        source(path, sel, n, fmt)
        for path, fmt in [(rp, "rgb24"), (mp, "gray"), (dp, "gray16le")]
    ]
    xy = calibration(CAM)[0]
    lab = info["sam_labels"]
    ids = [int(k) for k, l in lab.items() if l in GROUPS[t][0]]
    focus = np.zeros(256, "u1")
    for k, l in lab.items():
        for ii, g in enumerate(GROUPS[t]):
            if l in g:
                focus[int(k)] = ii + 1
    keys = [{s: int(k) for k, s in info["sim"][v]["ids"].items()} for v in VERS]
    feat = []
    stat = []
    frames = []
    original = focus.copy()
    if t == "align":
        for k, l in lab.items():
            if l == "toy brick":
                original[int(k)] = 0
    for a, b, d, u, w in zip(*sources, *sims, strict=True):
        i = a[0]
        assert i == b[0] == d[0] == u[0] == w[0]
        rgb, mask, z = a[1], b[1], registered(CAM, d[1])
        group = cv2.LUT(mask, focus)
        raw_group = cv2.LUT(mask, original)
        if i == 0:
            for k in ids:
                yy, xx = np.nonzero(mask == k)
                if not len(xx):
                    continue
                if (
                    t == "grind_solid"
                    and lab[str(k)] == "white pestle"
                    and yy.mean() < 145
                ):
                    focus[k] = 0
                if (
                    t == "align"
                    and lab[str(k)] == "toy brick"
                    and not (215 < xx.mean() < 435 and 320 < yy.mean() < 408)
                ):
                    focus[k] = 0
            if t == "align":
                for k in ids:
                    if lab[str(k)] == "toy brick" and not (mask == k).any():
                        focus[k] = 0
        group = cv2.LUT(mask, focus)
        f = [moments(rgb, z, mask == k, xy) for k in ids]
        per = []
        for j, (_, im, dep, sm) in enumerate((u, w)):
            f.extend(moments(im, dep, sm == keys[j][name], xy) for name in NAMES[t][j])
            s = ssim_map(rgb, im)
            stats = []
            for roi in (group > 0, group == 1, group == 2, raw_group > 0):
                avl = roi & (z > 0)
                ref = z[avl]
                pred = dep[avl]
                err = np.abs(ref - pred)
                valid = (pred > 0) & (pred < 50)
                m = cv2.mean(s, mask=roi.astype("u1"))[0]
                stats.append(
                    [
                        int(roi.sum()),
                        m,
                        len(ref),
                        *[(valid & (err < tau)).sum() for tau in (0.01, 0.02, 0.05)],
                        valid.sum(),
                        cv2.norm(rgb, im, cv2.NORM_L2SQR, roi.astype("u1")),
                    ]
                )
            per.append(stats)
        feat.append(f)
        stat.append(per)
        frames.append(i)
    assert frames == sorted(sel)
    obs = pickle.load((raw / "robot_state_dict.pkl").open("rb"))
    actions = pickle.load((raw / "action_traces.pkl").open("rb"))
    ats = np.array([w["metadata"]["wall_time_ns"] for w in actions], np.int64)
    st = ts[frames] * 1000000
    idx = np.searchsorted(ats, st, "right") - 1
    active = []
    for i, side in enumerate(["left", "right"]):
        tele = obs[side]
        live = np.interp(
            (st - st[0]) / 1e9,
            (np.array(tele["timestamps"], np.int64) * 1000000 - st[0]) / 1e9,
            np.array(tele["joint"])[:, 6],
        )
        cmd = np.stack([x["action"] for x in actions])[idx.clip(min=0), 7 * i + 6]
        active.append((idx >= 0) & (np.minimum(live, cmd) < 0.075))
    path = out.with_suffix(".tmp")
    with path.open("wb") as h:
        np.savez_compressed(
            h,
            ix=frames,
            ts=ts[frames],
            ids=ids,
            prompts=[lab[str(k)] for k in ids],
            feat=feat,
            stat=stat,
            action=acts,
            active=np.array(active).T,
        )
    path.replace(out)
    return (t, c, len(sel), ids)


if __name__ == "__main__":
    jobs = [
        (t, p.name)
        for t in GROUPS
        for p in sorted((E / "results/streams" / t).glob("*"))
        if (not sys.argv[1:] or p.name in sys.argv[1:])
    ]
    start = time.time()
    with ProcessPoolExecutor(int(os.getenv("WORKERS", "9"))) as pool:
        for j, res in enumerate(pool.map(extract, jobs)):
            print(j + 1, round(time.time() - start, 1), res, flush=True)

"""Paired target displacement ADE for the ARX2 5 Hz observation cache.

Feature columns are area, u, v, X, Y, Z, depth MAD, R, G, B, valid pixels.
Coordinates and depth are in metres in base_0 camera space. The real reference
is reconstructed without inspecting simulation channels or task outcomes.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

TARGETS = {
    "shiguan": ("tube",),
    "grind_solid": ("mortar", "pestle"),
    "align": ("left", "right"),
}
ENGINES = ("V1", "MuJoCo")


def _dist(x):
    return np.linalg.norm(x, axis=-1)


def _valid(x):
    """Reject implausible area changes, sparse or noisy depth and invalid positions."""
    area = x[:, 0]
    return (
        (area >= max(35, 0.15 * area[0]))
        & (area < 6 * area[0])
        & (x[:, 10] >= 0.4 * area)
        & (x[:, 5] > 0.15)
        & (x[:, 5] < 0.9)
        & (x[:, 6] < 0.04)
        & np.isfinite(x[:, 1:7]).all(axis=1)
    )


def _tube(f, on, ts):
    # The initial workpiece is on the right of the two spare tubes.
    a, u, v = f[:, :, :3].transpose(2, 0, 1)
    spares = (a[0] > 400) & (u[0] < 425)
    work = np.flatnonzero((a[0] > 400) & (u[0] > 425))
    if spares.sum() != 2 or len(work) != 1:
        return None
    inside = (a > 100) & (a < 6000) & (u > 100) & (u < 560) & (v > 20) & (v < 405)
    allowed = inside & ~spares
    for x, y in f[0, spares, 1:3]:
        allowed &= np.hypot(u - x, v - y) > 20
    # Prefer the original ID. Otherwise require a unique remaining candidate.
    keep = allowed[:, work[0]].copy()
    allowed[keep] = False
    allowed[keep, work[0]] = True
    r = f[np.arange(len(on)), allowed.argmax(axis=1)].copy()
    r[allowed.sum(axis=1) != 1] = np.nan
    same = (f[:, :, :3] == r[:, None, :3]).all(axis=2)
    original = np.where(same.sum(axis=1) == 1, same.argmax(axis=1), -1)
    linked = original.copy()
    baseline = _valid(r)
    # Continue a re-acquired SAM identity after three consistent observations.
    # Only an actual measurement at i can be used, even if its label is stable.
    for i in range(3, len(on)):
        j = linked[i - 1]
        if original[i] >= 0 or j < 0 or not np.all(linked[i - 3 : i] == j):
            continue
        if (
            inside[i, j]
            and _dist(f[i, j, 1:3] - r[i - 1, 1:3]) <= 80
            and np.any((original[:i] == j) & baseline[:i])
        ):
            r[i] = f[i, j]
            linked[i] = j
    ok = _valid(r)
    if not ok[0]:
        # A stationary consensus before first activity can replace bad t=0 depth.
        pre = (np.cumsum(on) == 0) & (ts - ts[0] <= 2000)
        same_pixel = _dist(r[:, 1:3] - r[0, 1:3]) < 3
        similar_area = abs(r[:, 0] - r[0, 0]) < 0.2 * r[0, 0]
        pts = r[pre & same_pixel & similar_area & ok, 3:6]
        if len(pts) < 3:
            return None
        stable = _dist(pts - np.median(pts, axis=0)) < 0.010
        if stable.sum() < 3 or stable.mean() < 0.75:
            return None
        r[0, 3:6] = np.median(pts[stable], axis=0)
        ok[0] = True
    return r, ok, 0


def _grind(f, prompts, q, on, ts):
    center = ((320, 240), (295, 230))[q]
    same = prompts == ("white bowl", "white pestle")[q]
    dist = _dist(f[0, :, 1:3] - center)
    candidates = same & (dist <= 65)
    if not candidates.any():
        return None
    r = f[:, np.where(candidates, dist, np.inf).argmin()].copy()
    ok = _valid(r)
    if not ok[0]:
        return None
    if q == 1 or not (on & ok).any():
        return r, ok, 0

    # A newly appearing mortar ID may replace a lost one after occlusion.
    # A pre-existing dish, jump, long gap or ambiguous continuation is rejected.
    last = np.flatnonzero(on & ok)[-1]
    choices = []
    for j in np.flatnonzero(same):
        x = f[:, j].copy()
        if np.any(x[: last + 1, 0] >= 35):
            continue
        x[0] = r[0]
        usable = _valid(x) & on & (np.arange(len(on)) > last)
        usable &= (x[:, 0] >= 0.30 * r[0, 0]) & (x[:, 0] <= 2 * r[0, 0])
        usable &= (x[:, 1] > 250) & (x[:, 1] < 550) & (x[:, 2] > 120) & (x[:, 2] < 330)
        usable &= np.ptp(x[:, 7:10], axis=1) < 65
        ix = np.flatnonzero(usable)
        if len(ix) < 5 or np.diff(ix).max() > 4:
            continue
        dt = (ts[ix[0]] - ts[last]) / 1000
        dx = _dist(x[ix[0], 3:6] - r[last, 3:6])
        speed = _dist(np.diff(x[ix, 3:6], axis=0)) / (np.diff(ts[ix]) / 1000)
        if 0 < dt <= 5 and dx <= min(0.20, 0.4 * dt) and speed.max() <= 0.7:
            choices.append((ix, x))
    if len(choices) == 1:
        ix, x = choices[0]
        r[ix] = x[ix]
        ok[ix] = True
    return r, ok, 0


def _chrom(rgb):
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1)


def _block(f, q, first):
    """Find a unique stationary block in the initial slot and re-link by colour."""
    u0, v0 = ((265, 369), (386, 369))[q]
    area, u, v, _, _, depth, mad, _, _, _, count = f.transpose(2, 0, 1)
    enough = (mad < 0.04) & (count >= 0.4 * area)
    seed = enough & (np.hypot(u - u0, v - v0) < 30) & (area >= 150) & (area < 1400)
    seed &= (depth > 0.15) & (depth < 0.9)
    starts = np.flatnonzero(seed[: min(10, first)].sum(axis=1) == 1)
    if not len(starts):
        return None
    h = int(starts[0])
    j0 = seed[h].argmax()
    s = f[h, j0]
    chrom = _chrom(f[:, :, 7:10])
    color_dist = _dist(chrom - chrom[h, j0])
    same = enough & (np.hypot(u - s[1], v - s[2]) <= 14) & (abs(depth - s[5]) <= 0.025)
    same &= (area >= 0.2 * s[0]) & (area < 1.8 * s[0]) & (color_dist < 0.1)
    same[same.sum(axis=1) != 1] = False
    same[first + 11 :] = False
    # Last unambiguous run of three determines the tracked ID.
    times, ids = np.where(same[2:] & same[1:-1] & same[:-2])
    if not len(times):
        return None
    j = ids[-1]
    start = times[-1]
    while start > 0 and same[start - 1, j]:
        start -= 1
    r = f[:, j].copy()
    r[: h if j == j0 else start] = np.nan
    r[h] = s
    ok = _valid(np.vstack([s, r]))[1:]
    ok &= (r[:, 1] > 130) & (r[:, 1] < 540) & (r[:, 2] > 75) & (r[:, 2] < 440)
    ok &= color_dist[:, j] < 0.14
    ok[:h] = False
    ok[h] = True
    prev = h
    for i in np.flatnonzero(ok):
        if _dist(r[i, 3:6] - r[prev, 3:6]) > min(0.26, 0.12 * (i - prev) + 0.01):
            ok[i] = False
        else:
            prev = i
    return r, ok, h


def _wrist(rows, anchor, ts, first, cfg):
    """Anchor each wrist ID independently, then reject long gaps or teleports."""
    by_id = defaultdict(list)
    for i, lag, sid, area, fraction, mad, distance, red, green, blue, x, y, z in rows:
        if (
            abs(lag) <= cfg["wrist_time_le_ms"]
            and 3000 <= area <= 18000
            and distance < cfg["wrist_distance_lt_mm"]
            and fraction > 0.70
            and mad < 10
            and _dist(_chrom(anchor[7:10]) - _chrom(np.array([red, green, blue]))) < 0.09
        ):
            by_id[sid].append((int(i), (x, y, z)))
    candidates = []
    for points in by_id.values():
        times, coords = zip(*sorted(points), strict=True)
        ix = np.array(times)
        xyz = np.array(coords)
        near = np.flatnonzero((_dist(xyz - anchor[3:6]) < 0.020) & (ix <= first + 12))
        # Three exposures in four sampled times, near the initial block.
        starts = near[:-2][ix[near[2:]] - ix[near[:-2]] <= 3]
        if not len(starts):
            continue
        last = starts[0]
        keep = [last]
        for i in range(last + 1, len(ix)):
            dt = (ts[ix[i]] - ts[ix[last]]) / 1000
            if dt > 1.05:
                break
            if _dist(xyz[i] - xyz[last]) <= 0.025 + 0.55 * dt:
                keep.append(i)
                last = i
        candidates.append((ix[keep], xyz[keep]))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 2:
        # Consecutive IDs of the same stationary block may have changed at the join.
        (ia, xa), (ib, xb) = sorted(candidates, key=lambda p: p[0][0])
        if ib[0] == ia[-1] + 1 and _dist(xb[0] - xa[-1]) < 0.010 and _dist(xa[-1] - anchor[3:6]) < 0.020:
            return np.r_[ia, ib], np.vstack([xa, xb])
    return np.array([], dtype=int), np.empty((0, 3))


def _align(f, q, on, ts, tcp, wrist, cfg):
    ix = np.flatnonzero(on)
    if set(tcp) != set(ix):
        raise ValueError("Expected one TCP observation per active align sample")
    if any(row[0] not in tcp for row in wrist):
        raise ValueError("Wrist data outside the active align samples")
    estimate = _block(f, q, ix[0])
    if estimate is None:
        return None
    r, ok, h = estimate
    # Suppress implausible head depth near closed fingers. A wrist measurement
    # can replace it only if it agrees with any valid original head measurement.
    gripper = np.array([tcp[i] for i in ix])
    conflict = (
        (gripper[:, 3] <= 40)
        & (_dist(gripper[:, 1:3] - r[ix, 1:3]) < 25)
        & (abs(gripper[:, 0] - r[ix, 5]) > 0.065)
    )
    ids, xyz = _wrist(wrist, r[h], ts, ix[0], cfg)
    disagree = ok[ids] & (_dist(r[ids, 3:6] - xyz) > cfg["max_camera_disagreement_mm"] / 1000)
    ok[ix[conflict]] = False
    r[ids, 3:6] = xyz
    ok[ids] = ~disagree
    return r, ok, h


def _score(on, estimate, simulated, cfg):
    """Average both models on identical time indices relative to one anchor.

    Eligibility is determined solely by the real reference. Visibility and
    common counts use the eligible reference frames as their denominator.
    Zero shared support leaves both ADE values undefined.
    """
    ix = np.flatnonzero(on)
    late = np.array_split(ix, 3)[-1]
    row = {
        "n_active": len(ix),
        "n_real": 0,
        "n_late": len(late),
        "n_real_late": 0,
        "eligible": False,
        "n_common": 0,
        "V1_mm": None,
        "MuJoCo_mm": None,
        "n_visible_V1": 0,
        "n_visible_MuJoCo": 0,
    }
    if estimate is None:
        return row
    real, ok, h = estimate
    if not len(ix) or h >= ix[0] or not ok[h]:
        return row
    ref = on & ok
    n = int(ref.sum())
    row.update(n_real=n, n_real_late=int(ok[late].sum()))
    if n < cfg["min_valid_frames"] or n / len(ix) < cfg["min_real_fraction"]:
        return row
    row["eligible"] = True
    common = ref.copy()
    for name, x in zip(ENGINES, simulated, strict=True):
        visible = _valid(x)
        visible &= visible[h]
        row["n_visible_" + name] = int((visible & ref).sum())
        common &= visible
    row["n_common"] = int(common.sum())
    if row["n_common"]:
        dr = (real[common, 3:6] - real[h, 3:6]) * 1000
        for name, x in zip(ENGINES, simulated, strict=True):
            ds = (x[common, 3:6] - x[h, 3:6]) * 1000
            row[name + "_mm"] = float(_dist(ds - dr).mean())
    return row


def _tables(folder):
    tcp = defaultdict(dict)
    wrist = defaultdict(list)
    with (folder / "align/tcp.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            series = tcp[row["case"], row["object"]]
            i = int(row["i"])
            values = [float(row[k]) for k in ("Z", "proj_u", "proj_v", "width_mm")]
            if i in series or not np.isfinite(values).all():
                raise ValueError(f"Duplicate or invalid TCP sample in {row['case']} at {i}")
            series[i] = values
    columns = [
        "i",
        "delta_ms",
        "id",
        "area",
        "valid_frac",
        "mad",
        "dist_mm",
        "r",
        "g",
        "b",
        "x",
        "y",
        "z",
    ]
    for side, directory in (("left", "wrist_left"), ("right", "wrist")):
        seen = set()
        with (folder / directory / "raw.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                key = (row["case"], int(row["i"]), int(row["id"]))
                values = [float(row[k]) for k in columns]
                if key in seen or not np.isfinite(values).all():
                    raise ValueError(f"Duplicate or invalid {side} wrist sample {key}")
                seen.add(key)
                wrist[row["case"], side].append(values)
    return tcp, wrist


def _case(path, task, tcp, wrist, cfg):
    with np.load(path, allow_pickle=False) as z:
        ts, active, feat, prompts = z["ts"], z["active"], z["feat"], z["prompts"]
        k = len(z["ids"])
    stride = 2 if task == "align" else 3
    if (
        ts.ndim != 1
        or not len(ts)
        or not np.isfinite(ts).all()
        or np.any(ts[1:] <= ts[:-1])
        or active.shape != (len(ts), 2)
        or active.dtype != np.bool_
        or prompts.shape != (k,)
        or feat.shape != (len(ts), k + 2 * stride, 11)
    ):
        raise ValueError("Invalid time grid or feature layout")
    f = feat[:, :k]
    for q, name in enumerate(TARGETS[task]):
        on = (
            active.any(axis=1) if task == "shiguan" else active[:, 1 - q if task == "grind_solid" else q]
        )
        estimate = None
        if on.any() and k:
            if task == "shiguan":
                estimate = _tube(f, on, ts)
            elif task == "grind_solid":
                estimate = _grind(f, prompts, q, on, ts)
            else:
                key = (path.stem, name)
                estimate = _align(f, q, on, ts, tcp[key], wrist[key], cfg)
        sim = (feat[:, k + q], feat[:, k + stride + q])
        yield dict(task=task, case=path.stem, object=name, **_score(on, estimate, sim, cfg))


def evaluate(root: Path, cfg: dict) -> list[dict]:
    """Return one result per candidate object, including inactive and excluded ones."""
    if (
        cfg.get("sample_rate_hz", 5) != 5
        or cfg.get("min_command_or_live_width_lt_mm", 75) != 75
        or cfg.get("source", "strict") != "strict"
        or cfg.get("require_same_times_for_both_versions", True) is not True
    ):
        raise ValueError("Expected 5 Hz, 75 mm activity and strict paired support")
    if "targets" in cfg and cfg["targets"] != {k: list(v) for k, v in TARGETS.items()}:
        raise ValueError("Target order must match motion cache")
    limits = [
        cfg[name]
        for name in (
            "min_valid_frames",
            "min_real_fraction",
            "wrist_distance_lt_mm",
            "wrist_time_le_ms",
            "max_camera_disagreement_mm",
        )
    ]
    if (
        not np.isfinite(limits).all()
        or cfg["min_valid_frames"] < 1
        or not 0 <= cfg["min_real_fraction"] <= 1
        or cfg["wrist_distance_lt_mm"] <= 0
        or cfg["wrist_time_le_ms"] < 0
        or cfg["max_camera_disagreement_mm"] < 0
    ):
        raise ValueError("Invalid motion thresholds")
    base = root / "observations/samples"
    tcp, wrist = _tables(root / "tracking") if (base / "align").is_dir() else ({}, {})
    rows = []
    for task in TARGETS:
        folder = base / task
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No target trajectory features in {folder}")
        for path in files:
            try:
                rows.extend(_case(path, task, tcp, wrist, cfg))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
    return rows

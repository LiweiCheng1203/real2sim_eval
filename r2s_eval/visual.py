"""Score verified per-frame ledgers and the initial task-region measurements.

The GPU extractor is evaluate.py (TorchMetrics and objects.cc). The initial
base_0 region and nearest-neighbour precision/recall come from framework/surface.py.
No task summaries or previous rankings are used.
"""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

VERSIONS = {"v1": "V1", "mujoco": "MuJoCo"}
VIEWS = ("base_0", "left_wrist_0", "right_wrist_0")
GLOBAL = ("psnr_db", "ssim", "lpips_alex")
STREAM_COLUMNS = ("frame", "exposure_ms", "sim_minus_rgb_ms", *GLOBAL, "n_ref", "n_sim", "tp")


def _stream(path, meta, sim):
    """Verify the stored measurements, then reduce one view over all exposures."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["result_sha256"][path.name]:
        raise ValueError(f"{path}: SHA-256 mismatch")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        header = next(csv.reader(f), [])
        if len(set(header)) != len(header) or not set(STREAM_COLUMNS).issubset(header):
            raise ValueError(f"{path}: missing or duplicate frame columns")
        table = np.loadtxt(f, delimiter=",", ndmin=2, comments=None)
    n = meta["n"]
    if not n or table.shape != (n, len(header)):
        raise ValueError(f"{path}: expected {n} frames, got shape {table.shape}")
    col = dict(zip(header, table.T, strict=True))
    if not all(np.isfinite(col[k]).all() for k in STREAM_COLUMNS):
        raise ValueError(f"{path}: non-finite input")
    ts = col["exposure_ms"]
    if (
        not np.array_equal(col["frame"], np.arange(n))
        or np.any(np.diff(ts) < 0)
        or (ts[0], ts[-1]) != (meta["first_ms"], meta["last_ms"])
        or not np.array_equal(col["sim_minus_rgb_ms"], sim["sim_time_error_ms"])
    ):
        raise ValueError(f"{path}: frame number or timestamp mismatch")
    if (
        (col["psnr_db"] < 0).any()
        or (np.abs(col["ssim"]) > 1.000001).any()
        or (col["lpips_alex"] < 0).any()
    ):
        raise ValueError(f"{path}: visual measurements outside valid range")

    # Average per-frame F1, not the ratio of pooled TP and instance counts.
    # If neither side contains an instance, this frame has no defined F1.
    nr, ns, tp = (col[k] for k in ("n_ref", "n_sim", "tp"))
    if (
        any((x < 0).any() or (x != np.floor(x)).any() for x in (nr, ns, tp))
        or (tp > np.minimum(nr, ns)).any()
    ):
        raise ValueError(f"{path}: impossible instance counts")
    den = nr + ns
    mask = den > 0
    f1 = np.divide(2 * tp, den, out=np.full(n, np.nan), where=mask)
    if "object_f1" in col and not np.allclose(
        f1, col["object_f1"], atol=1e-10, rtol=1e-7, equal_nan=True
    ):
        raise ValueError(f"{path}: stored F1 disagrees with instance counts")
    row = {k: float(np.mean(col[k])) for k in GLOBAL}
    row.update(
        frames=n, object_frames=int(mask.sum()), object_f1=float(f1[mask].mean()) if mask.any() else None
    )
    return row, ts, nr


def _surfaces(path):
    """Read only the primary task-object support, excluding the rays/raw controls."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["support"] != "ids":
                continue
            key = r["task"], r["case"], r["engine"]
            if key in rows or key[2] not in VERSIONS:
                raise ValueError(f"{path}: duplicate or unknown region {key}")
            pixels, ref, sim = (int(r[k]) for k in ("roi_pixels", "ref_points", "sim_points"))
            ssim, mae, p, recall = (float(r[k]) for k in ("ssim", "rgb_mae", "p10", "r10"))
            if not (
                0 < ref <= pixels
                and sim > 0
                and -1.000001 <= ssim <= 1.000001
                and 0 <= mae <= 255
                and 0 <= p <= 1
                and 0 <= recall <= 1
            ):
                raise ValueError(f"{path}: invalid region measurements for {key}")
            f1 = 2 * p * recall / (p + recall) if p + recall else 0.0
            if "f10" in r and not math.isclose(f1, float(r["f10"]), abs_tol=1e-10):
                raise ValueError(f"{path}: stored surface F1 disagrees with precision/recall for {key}")
            rows[key] = (ref, dict(roi_ssim=ssim, rgb_mae=mae, surface_f1_10mm=f1, roi_pixels=pixels))
    return rows


def _episode(streams, task, case, views):
    """Check all six streams refer to the same recorded action."""
    rows = []
    actions = set()
    for view in views:
        folder = streams / task / case / view
        meta = json.loads((folder / "verified.json").read_text(encoding="utf-8"))
        expected = (task, case, view)
        if (meta["task"], meta["case"], meta["cam"]) != expected:
            raise ValueError(f"{folder}: mismatched stream identity")
        reference = None
        for engine, version in VERSIONS.items():
            sim = meta["sim"][engine]
            if (sim["task"], sim["case"], sim["cam"], sim["version"], sim["frames"]) != (
                *expected,
                engine,
                meta["n"],
            ):
                raise ValueError(f"{folder}: mismatched {engine} identity")
            src = sim["provenance"]
            action = src.get("action_sha256", src.get("recorded_actions_sha256", ""))
            if len(action) != 64 or len(bytes.fromhex(action)) != 32:
                raise ValueError(f"{folder}: missing action digest")
            actions.add(action)
            stats, ts, nr = _stream(folder / (engine + ".csv.gz"), meta, sim)
            if reference is not None:
                if not np.array_equal(reference[0], ts) or not np.array_equal(reference[1], nr):
                    raise ValueError(
                        f"{folder}: versions use different real timestamps or object counts"
                    )
            reference = (ts, nr)
            rows.append(dict(task=task, case=case, version=version, view=view, **stats))
    if len(actions) != 1:
        raise ValueError(f"{task}/{case}: conflicting recorded action hashes")
    return rows, actions.pop()


def evaluate(root: Path, cfg: dict) -> tuple[list[dict], list[dict]]:
    """Return episode scores (equal view weights) and individual view details."""
    views = cfg["views"]
    if sorted(views) != sorted(VIEWS) or cfg["surface_mm"] != 10 or cfg["roi_support"] != "ids":
        raise ValueError(
            "This protocol requires all three views, ids support and a 10 mm surface threshold"
        )
    streams = Path(root) / "streams"
    regions = _surfaces(Path(root) / "framework_20261212" / "surfaces.csv")
    ids = sorted({p.parts[-4:-2] for p in streams.glob("*/*/*/verified.json")})
    if not ids or set(regions) != {(t, c, e) for t, c in ids for e in VERSIONS}:
        raise ValueError("Visual episodes and initial task regions do not match")
    episodes, details = [], []
    seen = set()
    for task, case in ids:
        rows, action = _episode(streams, task, case, views)
        if action in seen:
            raise ValueError(f"{task}/{case}: recorded action reused in another episode")
        seen.add(action)
        details.extend(rows)
        real_roi = set()
        for engine, version in VERSIONS.items():
            ref, region = regions[task, case, engine]
            real_roi.add((ref, region["roi_pixels"]))
            subset = [r for r in rows if r["version"] == version]
            out = dict(task=task, case=case, version=version, visual_action_sha256=action)
            for field in (*GLOBAL, "object_f1"):
                vals = [r[field] for r in subset if r[field] is not None]
                out[field] = float(np.mean(vals)) if vals else None
            for field in ("frames", "object_frames"):
                out[field] = sum(r[field] for r in subset)
            episodes.append({**out, **region})
        if len(real_roi) != 1:
            raise ValueError(f"{task}/{case}: real ROI differs between versions")
    return episodes, details

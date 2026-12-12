"""Recover anchors and maintain validated track IDs. All gating uses real data."""

import csv, os, sys
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent.parent / "framework_20261212"
sys.path.insert(0, str(root))
from evaluate import track, good

CS = ["P012", "P040", "P046", "P090", "P063"]


def first_anchor(r, on, ts):
    """Estimate a stationary starting reference only for a rejected first frame."""
    pre = (np.cumsum(on) == 0) & (ts - ts[0] <= 2000)
    stable = (np.linalg.norm(r[:, 1:3] - r[0, 1:3], axis=1) < 3) & (
        abs(r[:, 0] / r[0, 0] - 1) < 0.2
    )
    candidates = np.flatnonzero(pre & stable & good(r))
    v = r[candidates, 3:6]
    if len(v) < 3:
        return None, candidates
    center = np.median(v, axis=0)
    # Require a 3/4 majority and at least 3 accepted estimates within 1 cm.
    inn = np.linalg.norm(v - center, axis=1) < 0.010
    if inn.sum() < 3 or inn.mean() < 0.75:
        return None, candidates
    return np.median(v[inn], axis=0), candidates[inn]


def continuity(z, r, limit=80.0):
    """Allow extra points only while a reacquired SAM ID stays temporally consistent."""
    feat = z["feat"][:, : len(z["ids"])]
    u = r.copy()
    # Match the exact row selected by the original real-only association rule.
    same = (feat[:, :, 0:3] == r[:, None, 0:3]).all(axis=2)
    ix = np.where(same.sum(1) == 1, same.argmax(1), -1)
    linked = ix.copy()
    base = good(r)
    for i in range(3, len(r)):
        j = linked[i - 1]
        if ix[i] != -1 or j < 0 or not np.all(linked[i - 3 : i] == j):
            continue
        obs = feat[i, j]
        if not (100 < obs[0] < 6000 and 100 < obs[1] < 560 and 20 < obs[2] < 405):
            continue
        # Never carry an ID through an empty segment or a large 2D step.
        if np.linalg.norm(obs[1:3] - u[i - 1, 1:3]) > limit:
            continue
        if not np.any((ix[:i] == j) & base[:i]):
            continue
        u[i] = obs
        linked[i] = j
    return u, ix, linked


def run():
    rows = []
    stats = []
    detail = []
    for c in CS:
        z = dict(np.load(root / "samples/shiguan" / f"{c}.npz", allow_pickle=False))
        on = z["active"].any(1)
        r = track("shiguan", 0, z)
        g = good(r)
        center, ii = first_anchor(r, on, z["ts"])
        if not g[0]:
            assert center is not None
        u, old, linked = continuity(z, r)
        ok = good(u)
        anchor = u[0, 3:6] if g[0] else center
        if anchor is not None:
            u[0, 3:6] = anchor
            ok[0] = True
        old_ok = g & g[0]
        assert not (old_ok & ~ok).any()
        n = int((ok & on).sum())
        assert n >= 5 and n * 2 >= on.sum()
        assert np.isfinite(u[ok, 3:6]).all()
        alt = [
            int((good(continuity(z, r, limit=l)[0]) & on).sum()) for l in [40, 60, 100]
        ]
        v = r[ii, 3:6]
        pos = np.median(v, axis=0)
        sc = np.linalg.norm(v - pos, axis=1).max() * 1000
        boot = (
            max(
                np.linalg.norm(np.median(np.delete(v, k, axis=0), axis=0) - pos)
                for k in range(len(v))
            )
            * 1000
        )
        stats.append(
            [
                c,
                len(on),
                int(on.sum()),
                r[0, 6] * 1000,
                len(ii),
                sc,
                boot,
                float(np.linalg.norm(anchor - r[0, 3:6]) * 1000),
                int((old_ok & on).sum()),
                int((g & on).sum()),
                n,
                *alt,
            ]
        )
        for i, valid in enumerate(ok):
            label = (
                "static_anchor"
                if i == 0 and not g[0]
                else "id_continuity"
                if old[i] != linked[i]
                else "baseline"
            )
            rows.append(
                [
                    "shiguan",
                    c,
                    "tube",
                    i,
                    int(valid),
                    *(u[i, 3:6] if valid else [""] * 3),
                    label,
                ]
            )
            detail.append(
                [
                    c,
                    i,
                    z["ix"][i],
                    int(on[i]),
                    int(g[i]),
                    int(old_ok[i]),
                    int(valid),
                    label,
                    z["ids"][linked[i]] if linked[i] >= 0 else "",
                    int(i in ii),
                ]
            )
    for f, cols, body in [
        ("updates", "task case object i ref_valid x y z method", rows),
        (
            "diagnostics",
            "case samples active mad0_mm anchor_frames anchor_max_radius_mm leave_one_out_max_mm anchor_change_mm original_valid_active anchored_valid_active final_valid_active max_step_40px max_step_60px max_step_100px",
            stats,
        ),
        (
            "association",
            "case i video_frame active baseline_good original_ref new_ref method sam_id anchor_candidate",
            detail,
        ),
    ]:
        with (here / (f + ".csv")).open("w", newline="") as h:
            w = csv.writer(h)
            w.writerow(cols.split())
            w.writerows(body)


if __name__ == "__main__":
    run()

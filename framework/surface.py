"""Initial visible surfaces and frame-0 visual audit."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from measure import (
    CAM,
    DATA,
    GROUPS,
    VERS,
    E,
    F,
    J,
    calibration,
    loc,
    registered,
    sim,
    source,
    ssim_map,
)


def first(it):
    try:
        return next(it)
    finally:
        it.close()


def cloud(xy, z, r):
    m = r & np.isfinite(z) & (z > 0) & (z < 50)
    return np.c_[xy[m] * z[m, None], z[m]] * 1000


def task_objects(t, ids):
    types = {
        "shiguan": ["tube", "white_rack", "yellow_rack", "beaker", "cup"],
        "grind_solid": ["mortar", "pestle", "small_bowl", "rest", "tray"],
        "align": ["board", "sorting_board", "piece_", "block", "base_", "layer_"],
    }
    return [int(i) for i, s in ids.items() if any(s.startswith(k) for k in types[t])]


def extract(p):
    t = p.parent.name
    c = p.stem
    pr = Path(t) / "val" / c
    info = J(E / "results/streams" / t / c / CAM / "verified.json")

    def load(f, fmt):
        return first(source(f, {0}, info["n"], fmt))[1]

    rgb = load(DATA / "raw" / pr / (CAM + "_rgb.mp4"), "rgb24")
    z = registered(CAM, load(DATA / "depth" / pr / (CAM + "_depth.mkv"), "gray16le"))
    m = load(DATA / "masks" / pr / (CAM + "_masks.mkv"), "gray")
    roi = np.zeros(m.shape, bool)
    audit = []
    for k, name in info["sam_labels"].items():
        y, x = np.nonzero(m == int(k))
        if not len(x):
            continue
        keep = name in GROUPS[t][0] + GROUPS[t][1]
        if t == "grind_solid" and name == "white pestle" and y.mean() < 145:
            keep = False
        if (
            t == "align"
            and name == "toy brick"
            and not (215 < x.mean() < 435 and 320 < y.mean() < 408)
        ):
            keep = False
        if keep:
            roi |= m == int(k)
        audit.append(
            dict(
                task=t,
                case=c,
                id=k,
                label=name,
                keep=int(keep),
                area=len(x),
                u=round(x.mean(), 2),
                v=round(y.mean(), 2),
            )
        )
    # Real-only refinements for the reference at initialization. Avoid
    # counting desk toys as task parts and recover visibly missing white trays.
    raw = roi.copy()
    added = 0
    if t == "align":
        for entry in audit:
            if entry["keep"] and not (
                225 < entry["u"] < 430 and 265 < entry["v"] < 420
            ):
                roi[m == int(entry["id"])] = False
                entry["keep"] = 0
    if t == "grind_solid" and not any(e["keep"] and e["u"] > 380 for e in audit):
        y, x = np.indices(m.shape)
        white = (
            (x > 365) & (y > 195) & (y < 305) & (x < 515) & (rgb.min(2) > 185)
        ).astype("u1")
        n, labels, stats, cent = cv2.connectedComponentsWithStats(white)
        i = 1 + stats[1:, 4].argmax()
        assert 1800 < stats[i, 4] < 4200, (c, stats[i])
        contours, _ = cv2.findContours(
            (labels == i).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        patch = cv2.drawContours(np.zeros_like(white), contours, -1, 1, -1).astype(bool)
        roi |= patch
        added = int(patch.sum())
        audit.append(
            dict(
                task=t,
                case=c,
                id=0,
                label="tray_rgb_recovery",
                keep=1,
                area=added,
                u=round(cent[i, 0], 2),
                v=round(cent[i, 1], 2),
            )
        )
    xy = calibration(CAM)[0]
    ref = cloud(xy, z, roi)
    stat = np.load(p)["stat"][0]
    out = []
    for j, v in enumerate(VERS):
        meta = info["sim"][v]
        _, im, d, sm = first(sim(loc(v, t, c, CAM), {0}, meta))
        assert (
            raw.sum() == stat[j, 0, 0]
            and np.count_nonzero(raw & (z > 0)) == stat[j, 0, 2]
        )
        ss = ssim_map(rgb, im)
        assert abs(ss[raw].mean(dtype="f8") - stat[j, 0, 1]) < 1.0e-6
        for support, r in [
            ("rays", roi),
            ("ids", np.isin(sm, task_objects(t, meta["ids"]))),
            ("raw", np.isin(sm, task_objects(t, meta["ids"]))),
        ]:
            region = raw if support == "raw" else roi
            ref = cloud(xy, z, region)
            pred = cloud(xy, d, r)
            a = cKDTree(ref).query(pred)[0]
            b = cKDTree(pred).query(ref)[0]
            row = dict(
                task=t,
                case=c,
                engine=v,
                support=support,
                ref_points=len(ref),
                sim_points=len(pred),
                ssim=float(ss[region].mean(dtype="f8")),
                rgb_mae=float(np.mean(np.abs(rgb[region].astype(float) - im[region]))),
                roi_pixels=int(region.sum()),
                recovered=added,
            )
            # Perturb a perfect copy to test exactly what each score can see.
            if support == "ids":
                moved = ref + [0, 0, 30]
                p1 = (cKDTree(ref).query(moved)[0] < 10).mean()
                r1 = (cKDTree(moved).query(ref)[0] < 10).mean()
                row["offset_f10"] = 2 * p1 * r1 / (p1 + r1) if p1 + r1 else 0.0
                swap = rgb[:, :, ::-1].copy()
                row["swap_ssim"] = ssim_map(rgb, swap)[region].mean(dtype="f8")
                row["swap_rgb_mae"] = np.mean(
                    np.abs(rgb[region].astype(float) - swap[region])
                )
            else:
                row.update(offset_f10="", swap_ssim="", swap_rgb_mae="")
            for tau in (5, 10, 20, 50):
                prc = (a < tau).mean()
                rec = (b < tau).mean()
                row.update(
                    {
                        f"p{tau}": prc,
                        f"r{tau}": rec,
                        f"f{tau}": 2 * prc * rec / (prc + rec) if prc + rec else 0,
                    }
                )
            out.append(row)
    return out, audit


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        inputs = sorted((F / "samples").glob("*/*.npz"))
        assert len(inputs) == 60
        results = list(pool.map(extract, inputs))
        for i, name in enumerate(["surfaces", "roi_audit"]):
            rows = [r for z in results for r in z[i]]
            with (F / (name + ".csv")).open("w") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            if i == 0:
                for t in GROUPS:
                    for v in VERS:
                        for s in ["ids", "rays"]:
                            q = [
                                r
                                for r in rows
                                if (r["task"], r["engine"], r["support"]) == (t, v, s)
                            ]
                            print(
                                t,
                                v,
                                s,
                                np.array(
                                    [
                                        [r[k] for k in ("f5", "f10", "f20", "f50")]
                                        for r in q
                                    ]
                                )
                                .mean(0)
                                .round(4),
                            )

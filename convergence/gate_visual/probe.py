"""Collect depth repeatability and counterfactuals from cached main camera streams on pro5000."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import cv2
import numpy as np
from scipy.spatial import cKDTree
from surface import (
    E,
    F,
    DATA,
    CAM,
    VERS,
    source,
    sim,
    first,
    loc,
    task_objects,
    J,
    calibration,
    registered,
    cloud,
    ssim_map,
)

ROOT = Path(__file__).resolve().parent
TAU = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 50]


def read(name):
    with (F / name).open() as f:
        return list(csv.DictReader(f))


audit = read("roi_audit.csv")
check = {
    (r["task"], r["case"], r["engine"]): r
    for r in read("surfaces.csv")
    if r["support"] == "ids"
}


def tray(rgb):
    y, x = np.indices(rgb.shape[:2])
    area = ((x > 365) & (y > 195) & (y < 305) & (x < 515) & (rgb.min(2) > 185)).astype(
        "u1"
    )
    _, label, sizes, _ = cv2.connectedComponentsWithStats(area)
    best = 1 + sizes[1:, 4].argmax()
    c = cv2.findContours(
        (label == best).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    return cv2.drawContours(np.zeros_like(area), c, -1, 1, -1).astype(bool)


def probe(p):
    t, c = p.parent.name, p.stem
    with np.load(p) as z:
        k = int(z["ix"][1])
        dt = int(z["ts"][1] - z["ts"][0])
        assert not np.any(z["active"][:2])
    info = J(E / "results/streams" / t / c / CAM / "verified.json")

    def pair(where, suffix, fmt):
        path = DATA / where / t / "val" / c / (CAM + suffix)
        stream = source(path, {0, k}, info["n"], fmt)
        try:
            return next(stream)[1], next(stream)[1]
        finally:
            stream.close()

    rgb, rgb_next = pair("raw", "_rgb.mp4", "rgb24")
    masks = pair("masks", "_masks.mkv", "gray")
    depths = [registered(CAM, z) for z in pair("depth", "_depth.mkv", "gray16le")]
    ids = [
        int(r["id"])
        for r in audit
        if (r["task"], r["case"]) == (t, c) and int(r["keep"])
    ]
    rois = [np.isin(m, [i for i in ids if i]) for m in masks]
    if 0 in ids:
        for roi, img in zip(rois, (rgb, rgb_next)):
            roi |= tray(img)
    region = rois[0]
    xy = calibration(CAM)[0]
    common = region & rois[1] & (depths[0] > 0) & (depths[1] > 0)
    dz = np.abs(depths[0][common] - depths[1][common]) * 1000
    iou = (region & rois[1]).sum() / (region | rois[1]).sum()
    ref = cloud(xy, depths[0], region)
    ref_tree = cKDTree(ref)
    rows = []

    def measure(kind, pts=None, img=None):
        row = dict(
            task=t,
            case=c,
            kind=kind,
            delta_ms=dt,
            repeat_iou=iou,
            median_dz_mm=np.median(dz),
            p95_dz_mm=np.quantile(dz, 0.95),
            ssim=None,
            rgb_mae=None,
            **{f"f{tau}": None for tau in TAU},
        )
        if img is not None:
            row.update(
                ssim=ssim_map(rgb, img)[region].mean(dtype="f8"),
                rgb_mae=np.mean(np.abs(rgb[region].astype(float) - img[region])),
            )
        if pts is not None:
            a = ref_tree.query(pts)[0]
            b = cKDTree(pts).query(ref)[0]
            for tau in TAU:
                # Synthetic translations can put many distances exactly on a threshold.
                limit = tau - 1e-9 if kind[0] in "xyz" else tau
                pr, rc = np.mean(a < limit), np.mean(b < limit)
                row[f"f{tau}"] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rows.append(row)
        return row

    for v in VERS:
        meta = info["sim"][v]
        _, im, d, sm = first(sim(loc(v, t, c, CAM), {0}, meta))
        pred = cloud(xy, d, np.isin(sm, task_objects(t, meta["ids"])))
        row = measure(v, pred, im)
        for field in ["ssim", "rgb_mae", "f5", "f10", "f20", "f50"]:
            assert abs(row[field] - float(check[t, c, v][field])) < 1e-8, (
                t,
                c,
                v,
                field,
            )
        task_mask = np.isin(sm, task_objects(t, meta["ids"]))
        for axis in (0, 1):
            for delta in (-2, 2):
                rolled = lambda x: np.roll(x, delta, axis=axis)
                valid = rolled(task_mask)
                edge = slice(0, delta) if delta > 0 else slice(delta, None)
                np.swapaxes(valid, 0, axis)[edge] = False
                assert valid.sum() == task_mask.sum()
                assert not np.any(np.swapaxes(region, 0, axis)[edge])
                pts = cloud(xy, rolled(d), valid)
                measure(f"{v}_{'yx'[axis]}{delta:+}px", pts, rolled(im))
        for delta in (-5, 5):
            measure(f"{v}_z{delta:+}mm", pred + np.array([0, 0, delta]))
    measure("repeat", cloud(xy, depths[1], rois[1]), rgb_next)
    measure("swap", img=rgb[:, :, ::-1].copy())
    measure("blur", img=cv2.GaussianBlur(rgb, (15, 15), 3))
    measure("shift2px", img=np.roll(rgb, 2, axis=1))
    measure("shift5px", img=np.roll(rgb, 5, axis=1))
    for a in [0, 1, 2]:
        for offset in [7.5, 15, 30]:
            row = measure("xyz"[a] + str(offset), ref + np.eye(3)[a] * offset)
            if (a, offset) == (2, 30):
                assert abs(row["f10"] - float(check[t, c, "v1"]["offset_f10"])) < 1e-8
    return rows


if __name__ == "__main__":
    paths = sorted((F / "samples").glob("*/*.npz"))
    assert len(paths) == 60
    with ProcessPoolExecutor(6) as pool:
        rows = [r for q in pool.map(probe, paths) for r in q]
    with (ROOT / "probe.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("Reproduced 120 archived engine scores and 60 synthetic 30-mm offsets.")

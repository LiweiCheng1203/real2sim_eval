"""Audit full 5Hz active windows against source imagery, retaining raw observed masks."""

from align_relink import active, base, dest, estimate, load, good, track, save
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from measure import source, sha, DATA, J, E, registered, CAM
import cv2


def border(img, mask, col):
    contours, _ = cv2.findContours(
        mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(img, contours, -1, col, 1)


def text(a, s, col=(255, 255, 255)):
    cv2.putText(
        a, s, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 3, cv2.LINE_AA
    )
    cv2.putText(a, s, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)


def process(c):
    t = "align"
    z = load(t, c)
    dirs = Path(t) / "val" / c
    info = J(E / "results/streams" / t / c / CAM / "verified.json")
    seq = z["ix"]
    choose = set(seq[z["active"].any(1)].tolist() + seq[:5].tolist())
    raw = {}
    for path, fmt in [
        (DATA / "masks" / dirs / (CAM + "_masks.mkv"), "gray"),
        (DATA / "raw" / dirs / (CAM + "_rgb.mp4"), "rgb24"),
        (DATA / "depth" / dirs / (CAM + "_depth.mkv"), "gray16le"),
    ]:
        assert sha(path) == info["source_sha256"][str(path)]
        raw[fmt] = {i: a for i, a in source(path, choose, info["n"], fmt)}
    groups = []
    detail = []
    for q in range(2):
        on = active(t, q, z)
        if not on.any():
            continue
        name = c + "_" + "LR"[q]
        est = estimate(z, q)
        k = est["seed"]
        j0 = est["orig"]
        j = est["final"]
        x = est["r"]
        orig = track(t, q, z)
        oldgood = good(orig) & good(orig)[0]
        newgood = est["ok"]
        rows = []
        toshow = np.r_[k, np.flatnonzero(on)]
        for i in toshow:
            ix = int(seq[i])
            im = raw["rgb24"][ix][:, :, ::-1].copy()
            m = raw["gray"][ix]
            d = registered(CAM, raw["gray16le"][ix])
            v = m == (j0 if i == k else j)
            a = m == j0
            if j != j0:
                border(im, a, (60, 70, 245))
            col = (25, 255, 110) if newgood[i] else (0, 185, 255)
            border(im, v, col)
            if newgood[i]:
                uu, vv = x[i, 1:3]
                cv2.drawMarker(
                    im, (round(uu), round(vv)), (255, 255, 150), cv2.MARKER_CROSS, 6, 1
                )
                # Inspect projected center and surroundings at every retained sample.
                patch = im[
                    round(vv) - 55 : round(vv) + 55, round(uu) - 68 : round(uu) + 68
                ]
                assert patch.shape[:2] == (110, 136)
                detail.append(
                    dict(
                        case=c,
                        obj="LR"[q],
                        i=i,
                        frame=ix,
                        sam_id=j0 if k == i else j,
                        xpix=round(uu),
                        ypix=round(vv),
                        z_mm=round(1000 * x[i, 5]),
                        area=x[i, 0],
                    )
                )
            else:
                patch = cv2.resize(
                    im[150:420, 175:470], (136, 110), interpolation=cv2.INTER_AREA
                )
            tile = cv2.copyMakeBorder(
                patch, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 34, 40)
            )
            text(
                tile,
                ("%03d " % i)
                + ("%dmm" % round(x[i, 5] * 1000) if newgood[i] else "missing")
                + (" +" if not oldgood[i] and newgood[i] else ""),
                col,
            )
            rows.append(tile)
            if j0 != j and (
                i
                in (
                    k,
                    est["at"],
                    np.flatnonzero(on)[len(toshow) // 2],
                    np.flatnonzero(on)[-1],
                )
            ):
                tile = im[112:422, 140:540].copy()
                text(tile, f"{name}  #{i}  id{j0} -> {j}")
                groups.append(tile)
        cols = 8
        while len(rows) % cols:
            rows.append(np.zeros_like(rows[0]))
        tile = np.vstack(
            [np.hstack(rows[i : i + cols]) for i in range(0, len(rows), cols)]
        )
        cv2.imwrite(
            str(dest / "review" / (name + ".jpg")), tile, [cv2.IMWRITE_JPEG_QUALITY, 92]
        )
    if groups:
        while len(groups) % 3:
            groups.append(np.zeros_like(groups[0]))
        cv2.imwrite(
            str(dest / "review" / (c + ".jpg")),
            np.vstack([np.hstack(groups[i : i + 3]) for i in range(0, len(groups), 3)]),
        )
    return detail


if __name__ == "__main__":
    (dest / "review").mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        entries = sum(
            pool.map(
                process, sorted(p.stem for p in (base / "samples/align").glob("*.npz"))
            ),
            [],
        )
    save(dest / "pixels.csv", entries)

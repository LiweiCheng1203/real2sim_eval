"""Independent pixel checks on every scored view. Save real and simulated crops for the HTML report."""

import json
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from score import METRICS, TASKS, load_view, regions
from protocol import CAMS, LABEL, O, VERS, csvwrite, readcsv, records
from collections import defaultdict
import base64


def image64(pic, fmt=".jpg", flags=None):
    ok, b = cv2.imencode(fmt, pic, flags or [])
    assert ok
    return base64.b64encode(b).decode("ascii")


def check(a, b, roi, score, z, d):
    # Use full precision and OpenCV's reflected box filter as a second SSIM implementation.
    assert np.any(score)
    mse = np.mean(np.square(a[score].astype("f8") - b[score]))
    db = 20 * np.log10(255 / np.sqrt(mse)) if mse else 99.0
    y, x = np.where(roi)
    clip = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    aa = a[clip].astype("f8").mean(2)
    bb = b[clip].astype("f8").mean(2)
    bb[~score[clip]] = aa[~score[clip]]

    def mu(x):
        return cv2.blur(x, (7, 7), borderType=cv2.BORDER_REFLECT)

    u, v = mu(aa), mu(bb)
    L = (2 * u * v + 2.55**2) / (u * u + v * v + 2.55**2)
    S = (2 * (mu(aa * bb) - u * v) + 7.65**2) / (
        mu(aa * aa) - u * u + mu(bb * bb) - v * v + 7.65**2
    )
    error = []
    miss = []
    for dep in d:
        sel = score & np.isfinite(dep)
        g = dep[sel].astype("f8")
        p = z[sel].astype("f8")
        good = (p > 0) & (p < 50) & np.isfinite(p)
        rel = np.ones(len(g))
        rel[good] = np.abs(p[good] / g[good] - 1)
        error.append(float(np.median(rel)) if len(g) >= 16 else None)
        miss.append(int(np.count_nonzero(~good)))
    return [db, (L * S).mean(), *error], miss


def episode(t, c, q):
    rec = records(t, c)
    photos = {}
    cases = []
    stats = []
    for cam in CAMS:
        v, p, logged = load_view(t, c, cam)
        for row in json.loads(str(v["rows"])):
            i = int(np.flatnonzero(v["ix"] == row["index"])[0])
            shift = tuple(map(int, p["shift"]))
            mask = np.roll(p["masks"][i], shift, axis=(0, 1))
            real = v["real"][i]
            images = [real]
            zs = []
            photo = cam + "_" + str(i)
            for ver in VERS:
                rgb, z = (
                    (logged[ver]["rgb"][i], logged[ver]["z"][i])
                    if cam != CAMS[0]
                    else (v[ver + "_rgb"][i], v[ver + "_z"][i])
                )
                images.append(np.roll(rgb, shift, axis=(0, 1)))
                zs.append(np.roll(z, shift, axis=(0, 1)))
            if photo not in photos:
                photos[photo] = image64(
                    np.ascontiguousarray(np.hstack(images)[:, :, ::-1]),
                    flags=[cv2.IMWRITE_JPEG_QUALITY, 87],
                )
            for comp, roi in regions(
                cam, rec[row["arm"]], row["step"], p["poses"][i], shift
            ).items():
                score = roi & ~mask
                entry = dict(
                    cam=cam,
                    component=comp,
                    arm=row["arm"],
                    phase=row["phase"],
                    photo=photo,
                    index=row["index"],
                    dt=row["dt_ms"],
                    pixels=int(score.sum()),
                    region=int(roi.sum()),
                    shift=shift,
                )
                if score.any():
                    mark = np.zeros((*score.shape, 4), np.uint8)
                    mark[~score] = [34, 24, 10, 149]
                    mark[
                        score
                        & ~cv2.erode(
                            score.astype("uint8"), np.ones((3, 3), np.uint8)
                        ).astype(bool)
                    ] = [133, 255, 92, 250]
                    entry["mask"] = image64(
                        mark, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 6]
                    )
                    yy, xx = np.where(roi)
                    entry["clip"] = [
                        int(xx.min()),
                        int(yy.min()),
                        int(xx.max() - xx.min() + 1),
                        int(yy.max() - yy.min() + 1),
                    ]
                for k, ver in enumerate(VERS):
                    r = q[cam, row["arm"], row["phase"], comp, LABEL[ver]]
                    assert (
                        int(r["index"]) == row["index"]
                        and int(r["pixels"]) == score.sum()
                        and int(r["region_px"]) == roi.sum()
                    )
                    val = [float(r[field]) if r[field] else None for field in METRICS]
                    if score.any():
                        test, miss = check(
                            real,
                            images[k + 1],
                            roi,
                            score,
                            zs[k],
                            [v["sad"][i], v["fs"][i]],
                        )
                        for x, y in zip(test, val):
                            assert (x == y == None) or (
                                x is not None and y is not None and abs(x - y) < 1.0e-6
                            ), (r, val, test)
                        stats.append(
                            dict(
                                task=t,
                                case=c,
                                cam=cam,
                                arm=row["arm"],
                                phase=row["phase"],
                                component=comp,
                                version=LABEL[ver],
                                pixels=int(score.sum()),
                                sad_valid=int(r["sad_pixels"]),
                                sad_missing=miss[0],
                                fs_valid=int(r["fs_pixels"]),
                                fs_missing=miss[1],
                            )
                        )
                    else:
                        assert all(x is None for x in val)
                    entry[LABEL[ver]] = val
                cases.append(entry)
    return t, c, photos, cases, stats


def process(args):
    return episode(*args)


if __name__ == "__main__":
    by = defaultdict(dict)
    for r in readcsv(O / "frames.csv"):
        if r["mode"] != "logged":
            continue
        by[r["task"], r["case"]][
            r["cam"], r["arm"], r["phase"], r["component"], r["version"]
        ] = r
    obj = {}
    out = []
    with ProcessPoolExecutor(6) as pool:
        for t, c, photos, rows, stats in pool.map(
            process, [(t, c, q) for (t, c), q in by.items()]
        ):
            obj[t + "/" + c] = dict(photos=photos, rows=rows)
            out.extend(stats)
    assert len(obj) == 30 and len(out) == 1340
    csvwrite(O / "depth_coverage.csv", out)
    (O / "photos.json").write_text(
        json.dumps(obj, allow_nan=False, separators=(",", ":"))
    )
    print(
        "Independently verified",
        len(out),
        "nonempty region-scores,",
        len(obj),
        "episodes,",
        sum(len(x["photos"]) for x in obj.values()),
        "image triplets.",
    )
    for task in TASKS:
        for ver in LABEL.values():
            lst = [
                x
                for x in out
                if x["task"] == task
                and x["component"] == "wrist"
                and x["version"] == ver
            ]
            print(
                task,
                ver,
                len(lst),
                "wrist ref valid",
                *[
                    round(
                        sum(x[d + "_valid"] for x in lst)
                        / sum(x["pixels"] for x in lst),
                        4,
                    )
                    for d in ["sad", "fs"]
                ],
                "sim missing",
                *[
                    round(
                        sum(x[d + "_missing"] for x in lst)
                        / sum(x[d + "_valid"] for x in lst),
                        4,
                    )
                    for d in ["sad", "fs"]
                ],
            )

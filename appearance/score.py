"""Score real-defined windows at four filmed events per transfer, then pool within episode."""

import sys
import json
import cv2
import numpy as np
from protocol import (
    CAMS,
    CASES,
    EP,
    LABEL,
    O,
    VERS,
    appearance,
    csvwrite,
    held_out,
    intr,
    object_regions,
    point,
    real_region,
    records,
    video,
)
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from metrics import calibration

COMP = ["wrist", "scene", "moved", "target"]
METRICS = ["psnr_db", "ssim", "sad_absrel", "fs_absrel"]
TASKS = ["shiguan", "grind_solid", "align"]


@lru_cache
def grid(cam, shift):
    fx, cx, fy, cy = intr(cam)
    # The original pinhole boxes are expressed on the same distorted D405 RGB raster as both renderers.
    y, x = np.mgrid[:240, :320]
    dy, dx = shift
    xy = calibration(cam)[0]
    row = np.clip((y - dy) * 2, 0, 479)
    col = np.clip((x - dx) * 2, 0, 639)
    offset = xy[row, col] * [fx, fy] + [cx, cy] - np.stack((col, row), axis=2)
    return (np.stack((x, y), axis=2) + offset / 2).astype("f4")


def regions(cam, rec, step, pose, shift):
    camera = {"intrinsics": intr(cam)}
    args = rec, camera, shift, (240, 320), pose

    def native(r):
        return cv2.remap(
            r.astype("u1"), grid(cam, shift), None, cv2.INTER_NEAREST
        ).astype(bool)

    if cam == CAMS[0]:
        sub = object_regions(*args, step)
        return dict(
            scene=np.ones((240, 320), bool),
            moved=native(sub["moved"]),
            target=native(sub["target"]),
        )
    return dict(wrist=native(real_region(*args)))


def measure(f, shift):
    scored = f["region"] & ~np.roll(f["robot"], shift, axis=(0, 1))
    pixel_count = int(scored.sum())
    a = held_out([f], shift)
    assert bool(a["frames"]) == bool(pixel_count)
    fs_n = int((scored & np.isfinite(f["fs"])).sum())
    sad_n = int((scored & np.isfinite(f["stereo"])).sum())
    b = held_out([{**f, "stereo": f["fs"]}], shift)
    assert (a["depth_abs_rel_derived"] is not None) == (sad_n >= 16)
    assert (b["depth_abs_rel_derived"] is not None) == (fs_n >= 16)
    assert all(
        v is None or np.isfinite(v)
        for v in [
            a["ssim"],
            a["psnr_db"],
            a["depth_abs_rel_derived"],
            b["depth_abs_rel_derived"],
        ]
    )
    return dict(
        region_px=int(f["region"].sum()),
        pixels=pixel_count,
        sad_pixels=sad_n,
        fs_pixels=fs_n,
        psnr_db=a["psnr_db"],
        ssim=a["ssim"],
        sad_absrel=a["depth_abs_rel_derived"],
        fs_absrel=b["depth_abs_rel_derived"],
    )


def load_view(t, c, cam):
    v = dict(np.load(video(t, c, cam)))
    pr = dict(np.load(point(t, c, cam)))
    assert np.array_equal(pr["ix"], v["ix"]) and np.array_equal(pr["ns"], v["ns"])
    assert (
        str(v["action"])
        == EP[t, c, "V1"]["action_sha256"]
        == EP[t, c, "MuJoCo"]["action_sha256"]
    )
    rend = {}
    for ver in VERS:
        if cam == CAMS[0]:
            continue
        q = dict(np.load(O / "logged" / ver / t / c / (cam + ".npz")))
        assert all(np.array_equal(q[k], pr[k]) for k in ["ix", "ns", "poses"])
        assert q["control"].shape == (4, 2) and (q["control"] <= [0.5, 0.0005]).all()
        assert np.isfinite(q["z"]).all() and q["rgb"].dtype == np.uint8
        rend[ver] = q
    return v, pr, rend


@np.errstate(
    invalid="ignore"
)  # invalid IR pixels are +inf in upstream held_out and explicitly excluded
def one(r):
    t, c = r["task"], r["case"]
    recs = records(t, c)
    out = []
    audit = []
    for cam in CAMS:
        v, p, logged = load_view(t, c, cam)
        rows = json.loads(str(v["rows"]))
        offset = tuple(int(x) for x in p["shift"])
        for ver in VERS:
            ref = logged.get(ver)
            audit.append(
                dict(
                    task=t,
                    case=c,
                    cam=cam,
                    version=LABEL[ver],
                    unique_frames=len(v["ix"]),
                    dy=offset[0],
                    dx=offset[1],
                    max_exposure_ms=max(abs(x["dt_ms"]) for x in rows),
                    max_render_ms=float(abs(v[ver + "_err"]).max()),
                    control_max_mean_rgb=float(ref["control"][:, 0].max())
                    if ref
                    else None,
                    control_max_mean_z_m=float(ref["control"][:, 1].max())
                    if ref
                    else None,
                    action_sha256=str(v["action"]),
                    stream_sha256=str(v[ver + "_hash"]),
                    ir_left_sha256=str(v["left_sha"]),
                    ir_right_sha256=str(v["right_sha"]),
                )
            )
            for mode in (
                ["logged", "zero_shift"]
                if cam == CAMS[0]
                else ["logged", "zero_shift", "native_wrist"]
            ):
                shift = (0, 0) if mode == "zero_shift" else offset
                vals = []
                for row in rows:
                    (i,) = np.flatnonzero(v["ix"] == row["index"])
                    assert v["ns"][i] == row["ns"]
                    use = ref is not None and mode != "native_wrist"
                    regs = regions(
                        cam, recs[row["arm"]], row["step"], p["poses"][i], shift
                    )
                    f = dict(
                        real=v["real"][i],
                        robot=p["masks"][i],
                        stereo=v["sad"][i],
                        fs=v["fs"][i],
                        rendered=ref["rgb"][i] if use else v[ver + "_rgb"][i],
                        depth=ref["z"][i] if use else v[ver + "_z"][i],
                        regions=regs,
                    )
                    vals.append(f)
                    for comp, reg in regs.items():
                        result = measure({**f, "region": reg}, shift)
                        out.append(
                            dict(
                                task=t,
                                case=c,
                                version=LABEL[ver],
                                mode=mode,
                                cam=cam,
                                component=comp,
                                **row,
                                dy=shift[0],
                                dx=shift[1],
                                sim_error_ms=float(v[ver + "_err"][i]),
                                **result,
                            )
                        )
                # Verify exact agreement with upstream sequence-level RGB computation for every exterior or wrist stream.
                if cam == CAMS[0]:
                    app = appearance(None, [cam], lambda role: (vals, shift))
                    scores = dict(scene=app["scene"], **app["object"])
                else:
                    scores = {
                        "wrist": held_out(
                            [{**f, "region": f["regions"]["wrist"]} for f in vals],
                            shift,
                        )
                    }
                for key, s in scores.items():
                    check = [
                        u
                        for u in out
                        if u["component"] == key
                        and u["cam"] == cam
                        and u["mode"] == mode
                        and u["version"] == LABEL[ver]
                        and u["pixels"]
                    ]
                    assert len(check) == s["frames"]
                    for metric in ("psnr_db", "ssim"):
                        if check:
                            assert (
                                abs(np.mean([a[metric] for a in check]) - s[metric])
                                < 1.0e-10
                            )
    return out, audit


def avg(vals, median=False):
    a = [float(v) for v in vals if v is not None]
    return float(np.median(a) if median else np.mean(a)) if a else None


def summarize(f):
    episodes = []
    for r in CASES:
        t, c = r["task"], r["case"]
        q = [x for x in f if x["task"] == t and x["case"] == c]
        for version in LABEL.values():
            for mode in ["logged", "native_wrist", "zero_shift"]:
                a = dict(task=t, case=c, version=version, mode=mode)
                for k in COMP:
                    m = "logged" if k != "wrist" and mode == "native_wrist" else mode
                    frames = [
                        x
                        for x in q
                        if x["version"] == version
                        and x["mode"] == m
                        and x["component"] == k
                    ]
                    a[k + "_requests"] = len(frames)
                    a[k + "_frames"] = sum(bool(x["pixels"]) for x in frames)
                    for v in METRICS:
                        a[k + "_" + v] = avg([x[v] for x in frames])
                    for d in ("fs", "sad"):
                        a[k + "_" + d + "_frames"] = sum(
                            x[d + "_absrel"] is not None for x in frames
                        )
                a["appearance"] = (
                    100 * avg([a[k + "_ssim"] for k in COMP])
                    if all(a[k + "_frames"] for k in COMP)
                    else None
                )
                episodes.append(a)
    summary = []
    for task in TASKS + ["all"]:
        for mode in ["logged", "native_wrist", "zero_shift"]:
            for version in LABEL.values():
                group = [
                    v
                    for v in episodes
                    if (v["task"] == task or task == "all")
                    and v["version"] == version
                    and v["mode"] == mode
                ]
                row = dict(task=task, version=version, mode=mode, n=len(group))
                for k in COMP:
                    row[k + "_n"] = sum(bool(x[k + "_frames"]) for x in group)
                    for count in ["requests", "frames", "sad_frames", "fs_frames"]:
                        row[k + "_" + count] = sum(x[k + "_" + count] for x in group)
                    for v in METRICS:
                        row[k + "_" + v] = avg(
                            [x[k + "_" + v] for x in group], v.endswith("absrel")
                        )
                    for d in ("fs", "sad"):
                        row[k + "_" + d + "_n"] = sum(
                            bool(x[k + "_" + d + "_frames"]) for x in group
                        )
                row["appearance"] = 100 * avg([row[k + "_ssim"] for k in COMP])
                summary.append(row)
                print(
                    task,
                    mode,
                    version,
                    *[round(100 * row[k + "_ssim"], 2) for k in COMP],
                    round(row["appearance"], 2),
                    row["wrist_frames"],
                    row["wrist_sad_absrel"],
                    row["wrist_fs_absrel"],
                    flush=True,
                )
    return episodes, summary


if __name__ == "__main__":
    f = []
    au = []
    samples = [x for x in CASES if len(sys.argv) == 1 or x["case"] in sys.argv[1:]]
    with ProcessPoolExecutor(7) as pool:
        for frames, stats in pool.map(one, samples):
            f.extend(frames)
            au.extend(stats)
    if len(samples) == len(CASES):
        episodes, summary = summarize(f)
        for path, rows in [
            ("frames.csv", f),
            ("audit.csv", au),
            ("episodes.csv", episodes),
            ("summary.csv", summary),
        ]:
            csvwrite(O / path, rows)
    else:
        for k in COMP:
            a = [
                x
                for x in f
                if x["component"] == k
                and x["version"] == "V1"
                and x["mode"] == "logged"
            ]
            print(
                k,
                len(a),
                sum(bool(x["pixels"]) for x in a),
                [avg([x[v] for x in a]) for v in METRICS],
            )

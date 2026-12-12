"""pro5000 only. Real controls on FIT. No simulation inputs or success labels."""

import os, pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from measure import DATA, J, CAM, GROUPS, source, registered, moments, calibration, sha
from inputs import CAL, mount, origin, J as JOINTS
from scipy.spatial.transform import Rotation
from tcp_check import fk

ROOT = Path(__file__).resolve().parent
K = CAL["cameras"]["head"]["intrinsics"]
A = np.linalg.inv(CAL["cameras"]["head"]["T_common_camera"])


def head(t, c, role):
    rel = Path(t) / role / c
    raw = DATA / "raw" / rel

    def pkl(n):
        with (raw / (n + ".pkl")).open("rb") as f:
            return pickle.load(f)

    cl = pkl("image_timestamps")
    ts = np.array(cl[CAM + "_rgb"], np.int64)
    grid = np.arange(ts[0], ts[-1], 200)
    b = np.searchsorted(ts, grid).clip(1, len(ts) - 1)
    ix = np.unique(
        np.r_[
            0,
            np.where(abs(ts[b] - grid) < abs(ts[b - 1] - grid), b, b - 1),
            len(ts) - 1,
        ]
    )
    obs = pkl("robot_state_dict")
    actions = pkl("action_traces")
    ats = np.array([w["metadata"]["wall_time_ns"] for w in actions], np.int64)
    st = ts[ix] * 1000000
    idx = np.searchsorted(ats, st, "right") - 1

    def joint(st, q):
        z = obs[("left", "right")[q]]
        return np.stack(
            [
                np.interp(
                    (st - st[0]) / 1e9,
                    (np.array(z["timestamps"], np.int64) * 1000000 - st[0]) / 1e9,
                    v,
                )
                for v in np.array(z["joint"]).T
            ],
            axis=1,
        )

    qq = [joint(st, q) for q in range(2)]
    cmd = np.stack([x["action"] for x in actions])[idx.clip(min=0)][:, [6, 13]]
    grip = np.minimum(cmd, np.stack([x[:, 6] for x in qq], axis=1))
    grip[idx < 0] = np.inf
    active = grip < 0.075

    def frames(cam, sel):
        mp = DATA / "masks" / rel / (cam + "_masks.mkv")
        dp = DATA / "depth" / rel / (cam + "_depth.mkv")
        rp = raw / (cam + "_rgb.mp4")
        meta = J(mp.with_name(cam + "_masks_meta.json"))
        n = meta["frames_written"]
        assert (
            meta["status"] == "ok"
            and n == len(cl[cam + "_rgb"])
            and np.array_equal(cl[cam + "_rgb"], cl[cam + "_ir_left"])
            and np.array_equal(cl[cam + "_rgb"], cl[cam + "_ir_right"])
        )
        labs = {
            int(k): d["prompt"]
            for k, d in meta["instances"].items()
            if d["prompt"] in GROUPS[t][0]
        }
        out = [
            source(p, set(sel), n, fmt)
            for p, fmt in [(rp, "rgb24"), (mp, "gray"), (dp, "gray16le")]
        ]
        return labs, zip(*out, strict=True)

    labs, stream = frames(CAM, ix)
    feats = []
    xy = calibration(CAM)[0]
    for j, ((i, r), (k, m), (l, z)) in enumerate(stream):
        assert i == k == l == ix[j]
        d = registered(CAM, z)
        feats.append([moments(r, d, m == h, xy) for h in labs])
    assert len(feats) == len(ix)
    out = dict(
        ts=ts[ix],
        ix=ix,
        ids=list(labs),
        prompts=list(labs.values()),
        feat=feats,
        active=active,
        grip=grip,
        action=sha(raw / "action_traces.pkl"),
    )
    if t != "align":
        return out
    for q, side in enumerate(["left", "right"]):
        offset = np.array(CAL["joint_total_offsets_rad"])[6 * q : 6 * q + 6]
        x = fk(qq[q][:, :6] + offset, side)
        xyz = x @ A[:3, :3].T + A[:3, 3]
        u, v, d = xyz.T
        out["tcp" + side] = np.column_stack(
            (
                xyz,
                np.round(K["cx"] + u / d * K["fx"], 1),
                np.round(K["cy"] + v / d * K["fy"], 1),
                np.round(qq[q][:, 6] * 1e3, 2),
            )
        )
        cam = side + "_wrist_0"
        tm = np.array(cl[cam + "_rgb"], np.int64)
        on = np.where(active[:, q])[0]
        near = {int(np.argmin(abs(tm - ts[ix[i]]))): i for i in on}
        assert len(near) == len(on)
        W = np.array(CAL["cameras"][side + "_wrist"]["T_terminal_camera"])
        tcp = (np.linalg.inv(W) @ origin(JOINTS[side + "_gripper_fixed_joint"]))[:3, 3]
        xy = calibration(cam)[0]
        wrist = []
        if near:
            keys, stream = frames(cam, near)
            qs = joint(tm * 1000000, q)
            for (i, r), (k, m), (l, z) in stream:
                assert i == k == l
                j = near[i]
                H = mount(side)
                for h, theta in enumerate(qs[i, :6] + offset):
                    part = JOINTS[side + "_joint" + str(h + 1)]
                    H = H @ origin(part)
                    axis = np.fromstring(part.find("axis").get("xyz"), sep=" ")
                    H[:3, :3] = (
                        H[:3, :3] @ Rotation.from_rotvec(theta * axis).as_matrix()
                    )
                H = A @ H @ W
                dep = registered(cam, z)
                for sid in sorted(set(np.unique(m)) & set(keys)):
                    y, x = np.where(m == sid)
                    Z = dep[y, x]
                    valid = (Z > 0) & (Z < 1)
                    if len(y) < 60 or valid.sum() < 20:
                        continue
                    points = np.c_[xy[y[valid], x[valid]] * Z[valid, None], Z[valid]]
                    center = np.median(points, 0)
                    dist = np.linalg.norm(center - tcp)
                    if dist > 0.09:
                        continue
                    p = H[:3, :3] @ center + H[:3, 3]
                    mad = np.median(abs(points[:, 2] - center[2])) * 1e3
                    wrist.append(
                        [
                            j,
                            tm[i] - ts[ix[j]],
                            sid,
                            len(y),
                            valid.mean(),
                            mad,
                            dist * 1e3,
                            *np.median(r[y, x], 0),
                            *p,
                        ]
                    )
        out["wrist" + side] = np.array(wrist)
    return out


def extract(job):
    t, c, role = job
    dst = ROOT / "fit" / role / t / (c + ".npz")
    if dst.exists():
        return str(dst) + " cached"
    data = head(t, c, role)
    dst.parent.mkdir(exist_ok=True, parents=True)
    with dst.with_suffix(".tmp").open("wb") as h:
        np.savez_compressed(h, **data)
    dst.with_suffix(".tmp").replace(dst)
    return (t, c, len(data["ix"]), len(data["ids"]))


if __name__ == "__main__":
    jobs = [
        (t, d.name, "fit")
        for t in ("shiguan", "grind_solid", "align")
        for d in sorted((DATA / "masks" / t / "fit").iterdir())
        if d.is_dir()
    ]
    assert len(jobs) == 90
    check = [
        (t, c, "val")
        for t, c in [
            ("shiguan", "P012"),
            ("grind_solid", "G148"),
            ("align", "P025"),
            ("align", "P047"),
        ]
    ]
    with ProcessPoolExecutor(int(os.getenv("NJ", "12"))) as pool:
        for i, r in enumerate(pool.map(extract, check + jobs)):
            print(i + 1, r, flush=True)

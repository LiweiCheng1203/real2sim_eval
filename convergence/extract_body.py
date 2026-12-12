"""Audit the moving visible-surface proxy against the same point on the recorded rigid object."""

from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation, Slerp
from concurrent.futures import ProcessPoolExecutor
from measure import E, F, J, CAM, sha, NAMES
from inputs import CAL
from baseline import load
from evaluate import T, O

A = np.linalg.inv(CAL["cameras"]["head"]["T_common_camera"])
OUT = Path(__file__).resolve().parent / "body"


def get(item):
    t, c = item
    out = OUT / t / (c + ".npz")
    if out.exists():
        return str(out)
    sim = J(E / "results/streams" / t / c / CAM / "verified.json")["sim"]
    v, m = [sim[k]["provenance"] for k in ["v1", "mujoco"]]
    z = load(t, c)
    if t == "shiguan":
        a = v["sealed_inputs"]["trajectory"]
        src = Path(a["path"])
        expected = a["sha256"]
        ns0 = round(v["exposure_origin_s"] * 1e3) * 1000000
    else:
        src = Path(v["trajectory"])
        expected = v["trajectory_sha256"]
        run = Path(v["native_run"])
        if t == "align":
            p = run / "inputs_package/prepared" / c / "input.json"
            if not p.exists():
                p = (
                    Path(
                        "/mnt/data/zyc/align_phoenix_policy_fit_20261129_ScZDN28i/fit60/prepared"
                    )
                    / c
                    / "input.json"
                )
            ns0 = int(J(p)["origin_wall_ns"])
        else:
            ns0 = (
                round(
                    J(run / "prepared_inputs/prepared" / c / "input_audit.json")[
                        "action_start_ms"
                    ]
                )
                * 1000000
            )
    srcm = Path(m["source"])
    assert (
        sha(src) == expected
        and sha(srcm / "trajectory.npz") == m["trajectory_sha256"]
        and sha(srcm / "scene.xml") == m["xml_sha256"]
    )
    assert (
        str(z["action"])
        == v.get("action_sha256", v.get("recorded_actions_sha256"))
        == m["action_sha256"]
    )
    ns = z["ts"] * 1000000
    times = (ns - ns0) * 1e-9 + np.array(sim["v1"]["sim_time_error_ms"])[z["ix"]] / 1e3
    poses = []
    n = len(O[t])
    with np.load(src) as f:
        ids = [f["object_names"].tolist().index(j) for j in NAMES[t][0][:n]]
        x = f["objects"][:, ids, :]
        tm = f["time"].astype(float)
        assert np.max(abs(np.clip(times, tm[0], tm[-1]) - times)) < 0.04, (
            t,
            c,
            times[[0, -1]],
            tm[[0, -1]],
        )
        u = np.clip(times, tm[0], tm[-1])
        for i in range(n):
            xyz = np.column_stack([np.interp(u, tm, y) for y in x[:, i, :3].T])
            r = Slerp(tm, Rotation.from_quat(x[:, i, 3:]))(u)
            poses.append(np.c_[xyz, r.as_quat()])
    model = mj.MjModel.from_xml_path(str(srcm / "scene.xml"))
    d = mj.MjData(model)
    with np.load(srcm / "trajectory.npz") as f:
        a = f["wall_ns"]
        b = np.searchsorted(a, ns).clip(1, len(a) - 1)
        ids = np.where(abs(ns - a[b]) < abs(ns - a[b - 1]), b, b - 1)
        assert np.max(abs(ns - a[ids])) <= 521000
        qs = f["qpos"][ids]
    idx = [model.body(j).id for j in NAMES[t][1][:n]]
    path = []
    for q in qs:
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        path.append(np.column_stack((d.xpos[idx], d.xquat[idx][:, [1, 2, 3, 0]])))
    mj.mj_forward(model, d)
    cam = d.camera(CAM)
    assert np.max(abs(cam.xpos - np.linalg.inv(A)[:3, 3])) < 1e-4
    assert (
        np.max(
            abs(
                cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1]) - np.linalg.inv(A)[:3, :3]
            )
        )
        < 1e-4
    )
    poses.extend(np.stack(path, axis=1))
    pos = np.stack(poses).reshape(2, n, len(times), 7)
    assert np.isfinite(pos).all()
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.with_suffix(".tmp").open("wb") as h:
        np.savez_compressed(
            h,
            world=pos,
            cam=A,
            ts=z["ts"],
            action=z["action"],
            v1_hash=expected,
            mj_hash=m["trajectory_sha256"],
        )
    out.with_suffix(".tmp").replace(out)
    return (t, c, len(times))


if __name__ == "__main__":
    todo = [(t, f.stem) for t in T for f in sorted((F / "samples" / t).glob("*.npz"))]
    assert len(todo) == 60
    with ProcessPoolExecutor(7) as pool:
        for i, r in enumerate(pool.map(get, todo)):
            print(i + 1, r, flush=True)

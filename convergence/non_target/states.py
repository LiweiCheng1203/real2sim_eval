"""Evaluate visibility-induced motion on known rigid states in sealed native archives."""

import json, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import numpy as np
import mujoco as mj

E = Path("/mnt/data/clw/project/real2sim_eval")
O = Path(__file__).resolve().parent
G = {
    (r["task"], r["case"], r["engine"], r["object"])
    for r in csv.DictReader(
        (E / "results/framework_20261212/gate/gate_objects.csv").open()
    )
}


def checked(path, stamp):
    with open(path, "rb") as h:
        assert hashlib.file_digest(h, "sha256").hexdigest() == stamp


def process(p):
    t, c = p.parent.name, p.stem
    d = json.loads(
        (E / "results/streams" / t / c / "base_0/verified.json").read_bytes()
    )
    v, m = [d["sim"][k]["provenance"] for k in ("v1", "mujoco")]
    w = (
        v["sealed_inputs"]["trajectory"]
        if t == "shiguan"
        else dict(path=v["trajectory"], sha256=v["trajectory_sha256"])
    )
    checked(w["path"], w["sha256"])
    j = Path(m["source"])
    checked(j / "trajectory.npz", m["trajectory_sha256"])
    checked(j / "scene.xml", m["xml_sha256"])
    with np.load(p) as z, np.load(w["path"]) as a, np.load(j / "trajectory.npz") as b:
        model = mj.MjModel.from_xml_path(str(j / "scene.xml"))
        tt = z["ts"] * 1000000
        times = b["wall_ns"]
        sec = (tt - times[0]) / 1e9
        if t == "align":
            sec = (tt - tt[0]) / 1e9 + v["first_last_exposure_s"][0]
            assert abs(sec[-1] - v["first_last_exposure_s"][1]) < 0.0011
            sec = np.clip(sec, *v["sim_range_s"])
        elif t == "shiguan":
            sec = tt / 1e9 - v["exposure_origin_s"]
        else:
            ns0 = (
                round(
                    json.loads(
                        (
                            Path(v["native_run"])
                            / "prepared_inputs/prepared"
                            / c
                            / "input_audit.json"
                        ).read_bytes()
                    )["action_start_ms"]
                )
                * 1000000
            )
            sec = (tt - ns0) / 1e9
        av = a["time"]
        ix = np.searchsorted(times, tt).clip(1, len(times) - 1)
        ix -= ((tt - times[ix - 1]) < (times[ix] - tt)).astype(int)
        obj = a["objects"]
        names = a["object_names"].tolist()
        qpos = b["qpos"]
        assert qpos.shape[1] == model.nq
        flags = []
        motions = []
        for version in ("v1", "mj"):
            for objname in z[version]:
                name = str(objname)
                free = (t, c, "mujoco" if version == "mj" else "v1", name) in G
                if version == "mj" and name not in d["sim"]["mujoco"]["ids"].values():
                    assert t == "shiguan" and c == "P090" and name == "beaker"
                    motion = np.full((len(sec), 2), np.nan)
                    flags.append(-1)
                    motions.append(motion)
                    continue
                if version == "v1":
                    assert free == (name in names)
                    if free:
                        raw = obj[:, names.index(name)]
                        r = np.column_stack([np.interp(sec, av, h) for h in raw.T])
                else:
                    body = model.body(name)
                    assert int(body.parentid[0]) == 0
                    assert int(body.jntnum[0]) == int(free)
                    if free:
                        jt = int(body.jntadr[0])
                        q = int(model.jnt_qposadr[jt])
                        assert model.jnt_type[jt] == mj.mjtJoint.mjJNT_FREE
                        r = qpos[ix, q : q + 7]
                if free:
                    mm = np.linalg.norm(r[:, :3] - r[0, :3], axis=1) * 1000
                    rot = r[:, 3:7]
                    rot = rot / np.linalg.norm(rot, axis=1, keepdims=True)
                    deg = np.rad2deg(2 * np.arccos(np.abs(rot @ rot[0]).clip(0, 1)))
                    motion = np.column_stack([mm, deg])
                else:
                    motion = np.zeros((len(sec), 2))
                motions.append(motion)
                flags.append(int(free))
        out = O / "states" / t / p.name
        out.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            out,
            ix=z["ix"],
            v1=z["v1"],
            mj=z["mj"],
            free=flags,
            motion=np.stack(motions, 1),
        )
        return str(p)


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        for i, p in enumerate(
            pool.map(process, sorted((O / "samples").glob("*/*.npz")))
        ):
            print(i + 1, p, flush=True)

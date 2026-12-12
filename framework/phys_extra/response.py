"""Paired response check from archived measured robot states, independent of task outcomes."""

import csv, sys, os, json, hashlib, pickle
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor

C = Path("/mnt/data/clw")
D = C / "datasets/real2sim_5tasks"
E = C / "project/real2sim_eval"
M = C / "scenes_mujoco4"
S = C / "scenes"
O = Path(os.environ.get("RESPONSE_OUT", E / "results/framework_20261212/phys_extra"))
O.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(M / "align_v3/src"))
from inputs import CAL, SIDES, J, mount, origin


def j(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, rows):
    with (O / p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fk(q, side):
    # q contains six calibrated angles, both ARX URDF jaw centres are 188.6 mm from the terminal.
    T = mount(side)
    for i in range(6):
        jt = J[side + "_joint" + str(i + 1)]
        T = T @ origin(jt)
        ax = np.fromstring(jt.find("axis").get("xyz"), sep=" ")
        T = np.broadcast_to(T, (len(q), 4, 4)).copy()
        T[:, :3, :3] = (
            T[:, :3, :3] @ Rotation.from_rotvec(q[:, i, None] * ax).as_matrix()
        )
    return (T @ origin(J[side + "_gripper_fixed_joint"]))[:, :3, 3]


def poly(t, tm, x):
    return np.stack([np.interp(t, tm, x[:, i]) for i in range(x.shape[1])], axis=1)


def process(row):
    t, c = row["task"], row["case"]
    meta = j(E / "results/streams" / t / c / "base_0/verified.json")
    v = meta["sim"]["v1"]["provenance"]
    m = meta["sim"]["mujoco"]["provenance"]
    raw = D / "raw" / t / "val" / c
    act = raw / "action_traces.pkl"
    assert (
        sha(act)
        == v.get("action_sha256", v.get("recorded_actions_sha256"))
        == m["action_sha256"]
        == row["source_action_sha256"]
    )
    # clocks as in each native release
    if t == "shiguan":
        a = v["sealed_inputs"]["trajectory"]
        src = Path(a["path"])
        expected = a["sha256"]
        ns0 = round(v["exposure_origin_s"] * 1000) * 1000000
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
            ns0 = int(j(p)["origin_wall_ns"])
        else:
            ns0 = (
                round(
                    j(run / "prepared_inputs/prepared" / c / "input_audit.json")[
                        "action_start_ms"
                    ]
                )
                * 1000000
            )
    zpath = Path(m["source"]) / "trajectory.npz"
    assert sha(src) == expected and sha(zpath) == m["trajectory_sha256"], (t, c, src)
    with np.load(src) as z:
        if t == "shiguan":
            oo = z["objects"]
            nn = z["object_names"].tolist()
            # FingerDrive0..3 actuate pad_*, skin_* are secondary compliant layers.
            f = oo[:, [nn.index("pad_" + str(i)) for i in range(4)]]
            w = oo[:, [nn.index("wrist_" + str(i)) for i in range(2)]]
        else:
            w = z["hand_terminal"]
            f = z["finger_body"]
            assert z["finger_link_names"].tolist() == [
                "left_link7",
                "left_link8",
                "right_link17",
                "right_link18",
            ]
        tm = z["time"].astype(float)
    with np.load(zpath) as z:
        q = z["qpos"][:, :16]
        mt = (z["wall_ns"] - ns0) / 1e9
    assert abs(mt[0]) < 0.1, (t, c, mt[0])
    obs = pickle.load(open(raw / "robot_state_dict.pkl", "rb"))
    traces = pickle.load(open(act, "rb"))
    assert all(x["action_space"] == "abs_qpos" for x in traces)
    at = (
        np.array([x["metadata"]["wall_time_ns"] for x in traces], np.int64) - ns0
    ) / 1e9
    command = np.stack([x["action"] for x in traces]).astype(float)
    assert (
        np.all(np.diff(at) > 0) and np.all(np.diff(tm) > 0) and np.all(np.diff(mt) > 0)
    )
    arm = []
    data = {}
    for i, side in enumerate(SIDES):
        st = (np.array(obs[side]["timestamps"], np.int64) * 1000000 - ns0) / 1e9
        state = np.array(obs[side]["joint"], float)
        assert np.all(np.diff(st) >= 0)
        # Select the common interval of the lower-rate archived V1 samples.
        keep = (tm >= max(st[0], mt[0])) & (tm <= min(st[-1], mt[-1]))
        tt = tm[keep]
        assert tt[0] < 0.08 and tt[-1] > min(mt[-1], tm[-1]) - 0.2
        idx = np.searchsorted(at, tt, "right") - 1
        obs_q = poly(tt, st, state)
        cmd = np.vstack([command[:, 7 * i : 7 * i + 7], obs_q[0]])[idx]
        R = Rotation.from_quat(w[keep, i, 3:]).as_matrix()
        V1w = np.sum((f[keep, 2 * i + 1, :3] - f[keep, 2 * i, :3]) * R[:, :, 1], axis=1)
        offset = origin(J[side + "_gripper_fixed_joint"])[:3, 3]
        V1tcp = w[keep, i, :3] + R @ offset
        motor = poly(tt, mt, q[:, 8 * i : 8 * i + 8])
        MJw = motor[:, 6] + motor[:, 7]
        bs = np.array(CAL["joint_total_offsets_rad"][6 * i : 6 * i + 6])
        TCPs = [
            fk(obs_q[:, :6] + bs, side),
            V1tcp,
            fk(motor[:, :6], side),
            fk(cmd[:, :6] + bs, side),
        ]
        # Displacement removes fixed mount offset (including right arm align) and V1 finger-origin constants.
        tcp = np.stack(TCPs, axis=1) * 1000
        widths = np.stack([obs_q[:, 6], V1w, MJw, cmd[:, 6]], axis=1) * 1000
        dtcp = tcp - tcp[:1]
        dwidth = widths - widths[:1]
        masks = [np.minimum(widths[:, 0], widths[:, 3]) < cut for cut in [75, 78, 70]]
        elapsed = tt >= max(at[0], 0.0)
        for mask in masks:
            mask &= elapsed
        turn = (
            (widths[:, 0] < 75)
            & (np.abs(np.gradient(widths[:, 0], tt)) <= 10)
            & elapsed
        )
        a = masks[0]
        for vi, ver in enumerate(["V1", "MuJoCo", "command"], 1):
            error = abs(dwidth[:, vi] - dwidth[:, 0])
            vec = np.linalg.norm(dtcp[:, vi] - dtcp[:, 0], axis=1)
            assert np.isfinite(error).all() and np.isfinite(vec).all()

            def avg(x, mask):
                return float(np.mean(x[mask])) if mask.any() else None

            arm.append(
                dict(
                    task=t,
                    case=c,
                    real_success=int(row["real_success"]),
                    version=ver,
                    arm=side,
                    valid_samples=int(elapsed.sum()),
                    active_samples=int(a.sum()),
                    quiet_samples=int(turn.sum()),
                    width_mm=avg(error, a),
                    tcp_mm=avg(vec, a),
                    width_quiet_mm=avg(error, turn),
                    width_full_mm=avg(error, elapsed),
                    tcp_full_mm=avg(vec, elapsed),
                    width_cut78_mm=avg(error, masks[1]),
                    width_cut70_mm=avg(error, masks[2]),
                    tcp_cut78_mm=avg(vec, masks[1]),
                    tcp_cut70_mm=avg(vec, masks[2]),
                    width_active_bias_mm=avg(dwidth[:, vi] - dwidth[:, 0], a),
                    width_init_mm=widths[0, vi],
                    initial_tcp_delta_mm=np.linalg.norm(tcp[0, vi] - tcp[0, 0]),
                    act_sha=row["source_action_sha256"],
                    v1_sha=expected,
                    mj_sha=m["trajectory_sha256"],
                )
            )
        data.update(
            {
                side + "_time": tt,
                side + "_tcp": dtcp,
                side + "_width": dwidth,
                side + "_real_open": widths[:, 0],
                side + "_cmd_open": widths[:, 3],
                side + "_active": a,
                side + "_elapsed": elapsed,
            }
        )
    (O / "traces" / t).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(O / "traces" / t / (c + ".npz"), **data)
    print(
        t,
        c,
        len(arm),
        [round(z["width_mm"], 2) if z["width_mm"] is not None else None for z in arm],
        flush=True,
    )
    return arm


def aggregate(rows, group):
    out = []
    for keys in sorted(set(tuple(r[k] for k in group) for r in rows)):
        sub = [r for r in rows if all(r[k] == v for k, v in zip(group, keys))]
        a = dict(zip(group, keys))
        for field in (
            "width_mm",
            "tcp_mm",
            "width_quiet_mm",
            "width_full_mm",
            "tcp_full_mm",
            "width_cut78_mm",
            "width_cut70_mm",
            "tcp_cut78_mm",
            "tcp_cut70_mm",
            "width_active_bias_mm",
        ):
            val = [r[field] for r in sub if r[field] is not None]
            a[field] = float(np.mean(val)) if val else None
        a["n"] = len(sub)
        a["scored"] = sum(r["width_mm"] is not None for r in sub)
        out.append(a)
    return out


if __name__ == "__main__":
    cases = [
        r
        for r in j(S / "POLICY_ROLLOUT_V1_MERGED_FIT_VAL_20261212.json")["cases"]
        if r["task"] in ("shiguan", "grind_solid", "align")
        and r["role"] == "validation"
    ]
    if len(sys.argv) > 1:
        cases = [r for r in cases if r["case"] in sys.argv[1:]]
    with ThreadPoolExecutor(6) as p:
        arms = sum(p.map(process, cases), [])
    eps = aggregate(arms, ["task", "version", "case", "real_success"])
    summ = aggregate(eps, ["task", "version"])
    write("phys_arms.csv", arms)
    write("phys_cases.csv", eps)
    write("phys_summary.csv", summ)
    write("phys_split.csv", aggregate(eps, ["task", "version", "real_success"]))
    for r in summ:
        print(r)

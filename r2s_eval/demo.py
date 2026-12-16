"""Generate deterministic artificial observations for exercising the paired scorer.

No captures, model inference, or benchmark scores are used. In particular the
image statistics below are invented inputs, not the output of a renderer.
"""

import csv
import gzip
import hashlib
import io
from pathlib import Path

import numpy as np

from . import inputs, visual

TIMES = np.arange(12) * 200  # ms at 5 Hz, with four stationary anchor frames
STEP = np.maximum(np.arange(len(TIMES)) - 3, 0)
# Prompt, initial pixel coordinates for each candidate, in simulation slot order.
SCENES = {
    "shiguan": [("test tube", 465, 225), ("test tube", 245, 225), ("test tube", 315, 225)],
    "grind_solid": [("white bowl", 320, 240), ("white pestle", 295, 230), ("tray", 460, 275)],
    "align": [("left block", 265, 369), ("right block", 386, 369)],
}


def _definitions():
    """An example registration shared by both simulations and the real annotator."""
    tasks = {
        "shiguan": [
            ("pick_up", "操作管离开初始架", "首次闭爪至倾倒前"),
            ("pour", "接收比例达到 80%", "倾倒开始至倒液结束"),
            ("return", "操作管回到指定架且松爪后留稳", "最后一次松爪至结束"),
            ("outcome", "接收比例达到 80% 且操作管稳定入架", "回放结束时"),
        ],
        "grind_solid": [
            ("grind", "有效研磨至少 0.15 秒且路径至少 35 mm", "首次接触至离开研钵"),
            ("transfer", "至少 50% 物料进入托盘", "转移结束时"),
            ("outcome", "达到有效研磨和物料转移两项要求", "整段回放及终态"),
        ],
        "align": [
            ("left_seat", "左件进入指定孔并在松爪后留稳", "左爪松开至结束"),
            ("right_seat", "右件进入指定孔并在松爪后留稳", "右爪松开至结束"),
            ("outcome", "两件均正确入位且松爪后留稳", "两爪松开后至结束"),
        ],
    }
    return {
        task: {
            name: dict(
                rule="features" if name == "outcome" else ("insert" if task == "align" else "label"),
                condition=condition,
                window=window,
                insufficient="无法确认对象或缺少时窗内的关键证据",
            )
            for name, condition, window in defs
        }
        for task, defs in tasks.items()
    }


def _events(task, passed):
    features = {
        "shiguan": dict(received_fraction=0.9, seated=passed),
        "grind_solid": dict(grind_s=0.2, grind_m=0.05, tray_fraction=0.75 if passed else 0.25),
        "align": dict(seat_count=2 if passed else 1),
    }
    stages = {
        "shiguan": {"pick_up": True, "pour": True, "return": passed},
        "grind_solid": dict(grind=True, transfer=passed),
        "align": dict(left_seat=True, right_seat=passed),
    }
    events = {
        name: dict(success=label, evidence=f"synthetic/{name}") for name, label in stages[task].items()
    }
    if task == "align":
        for event in events.values():
            event["features"] = dict(entered_target=event.pop("success"), stable_after_release=True)
    events["outcome"] = dict(features=features[task], evidence="synthetic/final")
    return events


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def _streams(root, task, case, action, errors):
    for view, cam in enumerate(visual.VIEWS):
        folder = root / "streams" / task / case / cam
        folder.mkdir(parents=True)
        key = dict(task=task, case=case, cam=cam)
        n, count = len(TIMES), len(SCENES[task])
        sim, hashes = {}, {}
        for engine, bias in errors.items():
            sim[engine] = dict(
                **key,
                version=engine,
                frames=n,
                sim_time_error_ms=[0] * n,
                provenance={"action_sha256": action},
            )
            buf = io.StringIO()
            out = csv.writer(buf)
            out.writerow(visual.STREAM_COLUMNS)
            for i, t in enumerate(TIMES):
                noise = bias + view + i / n
                out.writerow(
                    [
                        i,
                        t,
                        0,
                        30 - noise,
                        1 - noise / 10,
                        noise / 10,
                        count,
                        count,
                        count - int(noise >= 3),
                    ]
                )
            path = folder / f"{engine}.csv.gz"
            path.write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
            hashes[path.name] = inputs.digest(path)
        inputs.save_json(
            folder / "verified.json",
            dict(**key, n=n, first_ms=0, last_ms=int(TIMES[-1]), sim=sim, result_sha256=hashes),
        )


def _motion(obs, task, case, action, errors, tcp_rows):
    # The four robot channels are reference, two simulations, and command.
    t = TIMES / 1000
    active = STEP > 0
    tcp = np.zeros((len(t), 4, 3))
    tcp[:, :, 0] = STEP[:, None] * np.array([5, *(5 + x for x in errors.values()), 5])
    width = active[:, None] * np.array([-40.0, *(-40 - x for x in errors.values()), -40.0])
    traces = {}
    for side in ("left", "right"):
        for name, arr in dict(
            time=t,
            elapsed=active,
            tcp=tcp,
            width=width,
            real_open=80 + width[:, 0],
            cmd_open=80 + width[:, 3],
        ).items():
            traces[f"{side}_{name}"] = arr
    path = obs / "phys_extra/traces" / task / f"{case}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **traces)

    # One pixel per mm on a plane at Z=0.5 m. Spare tubes and the tray stay still.
    candidates = SCENES[task]
    tracks = []
    for bias in (0, *errors.values()):
        for j, (prompt, u0, v) in enumerate(candidates):
            moving = j == 0 or (task != "shiguan" and j == 1)
            u = u0 + (5 + bias) * STEP * moving
            f = np.tile([600.0, 0, v, 0, (v - 240) / 1000, 0.5, 0.001, 180, 160, 140, 580], (len(t), 1))
            f[:, 1], f[:, 3] = u, (u - 320) / 1000
            tracks.append(f)
            if task == "align" and bias == 0:
                for i in np.flatnonzero(active):
                    tcp_rows.append(
                        dict(
                            case=case,
                            object=prompt.split()[0],
                            i=i,
                            Z=0.5,
                            proj_u=u[i],
                            proj_v=v,
                            width_mm=40,
                        )
                    )
    path = obs / "samples" / task / f"{case}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ts=TIMES,
        active=np.column_stack([active, active]),
        prompts=[p for p, _, _ in candidates],
        ids=np.arange(1, len(candidates) + 1),
        feat=np.stack(tracks, axis=1),
        action=action,
    )


def generate(root: Path) -> None:
    """Create two toy episodes per task in a fresh directory. Never overwrite input."""
    root.mkdir(parents=True, exist_ok=False)
    (root / "SYNTHETIC").write_text("Generated example only.\n", encoding="utf-8")
    obs = root / "observations"
    surfaces, inventory, bodies, events, tcp_rows = [], [], [], [], []
    for task in SCENES:
        for case, success in (("demo-a", True), ("demo-b", False)):
            action = hashlib.sha256(f"synthetic/{task}/{case}".encode()).hexdigest()
            errors = {"v1": 1 if success else 2, "mujoco": 2 if success else 1}
            _streams(root, task, case, action, errors)
            _motion(obs, task, case, action, errors, tcp_rows)
            simulated = {}
            events.append(
                dict(
                    task=task,
                    case=case,
                    group="demo",
                    action_sha256=action,
                    real=dict(source=f"synthetic/{task}/{case}", events=_events(task, success)),
                    sim=simulated,
                )
            )
            for engine, bias in errors.items():
                key = dict(task=task, case=case, engine=engine)
                names = [f"part-{i}" for i in range(len(SCENES[task]))]
                parts = "|".join(names)
                inventory.append(
                    dict(**key, expected=parts, inventory=parts, rendered=parts, action_sha256=action)
                )
                for name in names:
                    bodies.append(
                        dict(
                            **key,
                            object=name,
                            displacement_mm=bias,
                            functional_angle_deg=2.5 * bias,
                            initial_penetration_mm=0.1,
                        )
                    )
                surfaces.append(
                    dict(
                        **key,
                        support="ids",
                        roi_pixels=600,
                        ref_points=500,
                        sim_points=500,
                        ssim=1 - bias / 10,
                        rgb_mae=5 * bias,
                        p10=1 - bias / 10,
                        r10=1 - bias / 10,
                    )
                )
                label = success if bias == 1 else not success
                observations = _events(task, label)
                if task == "shiguan" and success and engine == "mujoco":
                    observations["pick_up"] = dict(reason="虚构示例缺少夹取时的状态")
                simulated[visual.VERSIONS[engine]] = dict(
                    action_sha256=action, events=observations, physics_pass=True
                )
    _csv(obs / "gate/inventory.csv", inventory)
    _csv(obs / "gate/gate_objects.csv", bodies)
    _csv(obs / "surfaces.csv", surfaces)
    (obs / "semantics").mkdir()
    inputs.save_json(
        obs / "semantics/semantic_inputs.json",
        {"synthetic": True, "definitions": _definitions(), "cases": events},
    )
    _csv(root / "tracking/align/tcp.csv", tcp_rows)
    # There are no occlusions in the toy data, so no supplementary wrist detections.
    for side in ("wrist", "wrist_left"):
        folder = root / "tracking" / side
        folder.mkdir()
        (folder / "raw.csv").write_text(
            "case,i,delta_ms,id,area,valid_frac,mad,dist_mm,r,g,b,x,y,z\n", encoding="utf-8"
        )

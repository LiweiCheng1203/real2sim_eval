"""Re-film selected wrist views using the real, encoder-derived camera poses."""

import sys
import cv2
import numpy as np
from protocol import CAMS, CASES, J, M, O, intr, mjpath, point, sha, video, wr
from metrics import calibration
from render_mj import geometry
import mujoco as mj
from scipy.spatial.transform import Rotation
from eval_sink import loc


def lens_map(cam):
    fx, cx, fy, cy = intr(cam)
    return (calibration(cam)[0] * [fx, fy] + [cx, cy]).astype("f4")


def run(t, c):
    paths = {cam: O / "logged" / "mujoco" / t / c / (cam + ".npz") for cam in CAMS[1:]}
    if all(p.exists() for p in paths.values()):
        return
    path = mjpath(t, c)
    if t == "shiguan":
        sys.path.insert(0, str(M / "shiguan/refinement_03/src"))
        from draw import Painter

        painter = Painter(c, "rack_pegs")
        model, d, render = painter.m, painter.d, painter.r
    else:
        model = mj.MjModel.from_xml_path(str(path / "scene.xml"))
        d = mj.MjData(model)
        render = mj.Renderer(model, 480, 640, max_geom=2000)
    tr = np.load(path / "trajectory.npz")
    tm = tr["wall_ns"]
    q = tr["qpos"]
    assert (
        sha(path / "trajectory.npz")
        == J(loc("mujoco", t, c, "base_0") / "meta.json")["provenance"][
            "trajectory_sha256"
        ]
    )
    gt = np.ones(model.ngeom, "u2")
    try:
        for i, cam in enumerate(CAMS[1:], 1):
            v = np.load(video(t, c, cam))
            ref = np.load(point(t, c, cam))
            assert np.array_equal(v["ns"], ref["ns"])
            maps = lens_map(cam)
            pos, rot = model.camera(cam).pos.copy(), model.camera(cam).quat.copy()

            def draw(j):
                if t == "shiguan":
                    rgb = painter.frame(j, i)[:, :, ::-1].copy()
                    render.update_scene(d, camera=cam)
                else:
                    d.qpos[:] = q[j]
                    mj.mj_forward(model, d)
                    render.update_scene(d, camera=cam)
                    rgb = cv2.remap(render.render(), maps, None, cv2.INTER_LINEAR)
                z, _ = geometry(model, render, gt, False)
                z = cv2.remap(z, maps, None, cv2.INTER_NEAREST)
                return rgb[::2, ::2].copy(), z[::2, ::2].copy()

            rgbs = []
            zs = []
            delta = []
            for idx, (ts, p) in enumerate(zip(v["ns"], ref["poses"])):
                j = int(np.argmin(abs(tm - ts)))
                assert abs(tm[j] - ts) <= 521000
                model.camera(cam).pos[:] = pos
                model.camera(cam).quat[:] = rot
                rgb, z = draw(j)
                delta.append(
                    [
                        np.mean(np.abs(rgb.astype(float) - v["mujoco_rgb"][idx])),
                        np.mean(abs(z - v["mujoco_z"][idx])),
                    ]
                )
                assert max(delta[-1]) < 0.001, (t, c, cam, j, delta[-1])
                parent = model.camera(cam).bodyid[0]
                R = d.xmat[parent].reshape(3, 3)
                model.camera(cam).pos[:] = R.T @ (p[:3, 3] - d.xpos[parent])
                model.camera(cam).quat[:] = Rotation.from_matrix(
                    R.T @ p[:3, :3] @ np.diag([1, -1, -1])
                ).as_quat()[[3, 0, 1, 2]]
                rgb, z = draw(j)
                assert (
                    np.max(abs(d.camera(cam).xpos - p[:3, 3])) < 1e-7
                    and np.max(
                        abs(
                            d.camera(cam).xmat.reshape(3, 3) @ np.diag([1, -1, -1])
                            - p[:3, :3]
                        )
                    )
                    < 1e-7
                )
                rgbs.append(rgb)
                zs.append(z)
            wr(
                paths[cam],
                dict(
                    rgb=rgbs,
                    z=zs,
                    ix=v["ix"],
                    ns=v["ns"],
                    poses=ref["poses"],
                    control=delta,
                ),
            )
            print(
                t,
                c,
                cam,
                "control",
                np.max(delta, 0),
                "changed RGB MAE",
                round(float(abs(np.asarray(rgbs, float) - v["mujoco_rgb"]).mean()), 3),
                flush=True,
            )
    finally:
        render.close()


if __name__ == "__main__":
    for r in CASES:
        t, c = r["task"], r["case"]
        if (len(sys.argv) == 1 or c in sys.argv[1:]) and all(
            point(t, c, cam).exists() for cam in CAMS
        ):
            run(t, c)

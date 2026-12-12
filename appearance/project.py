"""Scene-free projection of both recorded ARX arms, one common camera offset per real stream."""

import sys
import cv2
import numpy as np
from protocol import (
    ARM,
    CAMS,
    CASES,
    DATA,
    K,
    intr,
    mjpath,
    point,
    video,
    view_shift,
    wr,
)
import mujoco as mj
import pickle
from scipy.ndimage import binary_dilation
from metrics import calibration
from replay import targets


def lens_map(cam):
    fx, cx, fy, cy = intr(cam)
    return (calibration(cam)[0] * [fx, fy] + [cx, cy]).astype("f4")


def pose(d, cam):
    p = np.eye(4)
    p[:3, 3] = d.camera(cam).xpos
    p[:3, :3] = d.camera(cam).xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    return p


def project(t, c):
    if all(point(t, c, cam).exists() for cam in CAMS):
        return
    m = mj.MjModel.from_xml_path(str(mjpath(t, c) / "scene.xml"))
    d = mj.MjData(m)
    # Only the two arms' ARX visual meshes. No table, target, background, liquids or contact primitives.
    keep = np.array(
        [
            m.body(m.geom_bodyid[i]).name.startswith(("left_", "right_"))
            and m.geom_group[i] == 1
            for i in range(m.ngeom)
        ]
    )
    assert np.sum(keep) == 20
    m.geom_group[:] = np.where(keep, 1, 5)
    opt = mj.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    opt.sitegroup[:] = 0
    state = pickle.load(
        open(DATA / "raw" / t / "val" / c / "robot_state_dict.pkl", "rb")
    )
    with mj.Renderer(m, 480, 640, max_geom=2000) as renderer:
        renderer.enable_segmentation_rendering()
        for cam in CAMS:
            z = np.load(video(t, c, cam))
            ts = z["ns"]
            raw = []
            for side in ARM:
                s = state[side]
                tm = np.array(s["timestamps"], np.int64) * 1000000
                raw.extend(
                    [
                        np.interp((ts - tm[0]) / 1.0e9, (tm - tm[0]) / 1.0e9, a)
                        for a in np.asarray(s["joint"]).T
                    ]
                )
            qs = targets(np.array(raw).T)
            poses = []
            masks = []
            for q in qs:
                d.qpos[:16] = q
                mj.mj_forward(m, d)
                p = pose(d, cam)
                if cam == "base_0":
                    assert np.allclose(
                        p, K["cameras"]["head"]["T_common_camera"], atol=1e-7
                    )
                poses.append(p)
                renderer.update_scene(d, camera=cam, scene_option=opt)
                g = renderer.render()
                sel = g[:, :, 1] == mj.mjtObj.mjOBJ_GEOM
                assert keep[g[:, :, 0][sel]].all()
                mask = cv2.remap(
                    sel.astype("u1"), lens_map(cam), None, cv2.INTER_NEAREST
                )[::2, ::2]
                masks.append(binary_dilation(mask, iterations=3))
            masks = np.stack(masks)
            shift = view_shift(masks, z["real"], mounted=cam != CAMS[0])
            wr(
                point(t, c, cam),
                dict(ix=z["ix"], ns=ts, masks=masks, poses=poses, shift=shift, qs=qs),
            )
            print(t, c, cam, shift, masks.sum((1, 2)).tolist(), flush=True)


if __name__ == "__main__":
    for r in CASES:
        t, c = r["task"], r["case"]
        if (len(sys.argv) == 1 or c in sys.argv[1:]) and all(
            video(t, c, cam).exists() for cam in CAMS
        ):
            project(t, c)

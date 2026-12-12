"""Read-only V1 re-filming and original-camera control measurements."""

import os
from pathlib import Path
import numpy as np
from copy import copy

E = Path("/mnt/data/clw/project/real2sim_eval")
O = Path(os.environ.get("O", E / "results/robosimready_check_20261212/appearance"))
CAMS = ["base_0", "left_wrist_0", "right_wrist_0"]


class Wrist:
    def __init__(self, t, c, k):
        self.cam = CAMS[k]
        self.file = O / "logged/v1" / t / c / (self.cam + ".npz")
        self.file.parent.mkdir(parents=True, exist_ok=True)
        z = np.load(O / "data" / t / c / (self.cam + ".npz"))
        p = np.load(O / "projection" / t / c / (self.cam + ".npz"))
        assert np.array_equal(p["ns"], z["ns"])
        self.ix, self.ns, self.poses = z["ix"], z["ns"], p["poses"]
        self.native_rgb = z["v1_rgb"]
        self.native_z = z["v1_z"]
        self.rgb = []
        self.z = []
        self.control = []
        self.k = k
        self.t = t

    def test(self, i, rgb, z):
        ae = np.abs(rgb[::2, ::2].astype(float) - self.native_rgb[i])
        dez = np.abs(z[::2, ::2] - self.native_z[i])
        self.control.append([float(ae.mean()), float(dez.mean())])
        if ae.mean() > 0.5 or dez.mean() > 0.0005:
            raise ValueError((self.cam, self.ix[i], self.control))

    def add(self, i, rgb, z):
        assert i == len(self.rgb) and np.isfinite(z).all() and np.any(z > 0)
        self.rgb.append(rgb[::2, ::2].copy())
        self.z.append(z[::2, ::2].copy())

    def save(self):
        assert len(self.rgb) == len(self.ix) == len(self.control) == 4
        print(
            "Wrote",
            self.file,
            "control",
            np.max(self.control, 0),
            "change",
            abs(np.stack(self.rgb).astype(float) - self.native_rgb).mean(),
            flush=True,
        )
        with self.file.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                rgb=self.rgb,
                z=self.z,
                poses=self.poses,
                ns=self.ns,
                ix=self.ix,
                control=self.control,
            )
        self.file.with_suffix(".tmp").replace(self.file)


def lens_at(lens, pose):
    # Preserve camera-specific native intrinsic tables and distortion.
    new = copy(lens)
    object.__setattr__(new, "T_camera_base", np.linalg.inv(pose))
    if hasattr(lens, "T_base_camera"):
        try:
            object.__setattr__(new, "T_base_camera", pose)
        except AttributeError:
            pass
    assert np.allclose(new.T_camera_base @ pose, np.eye(4))
    return new

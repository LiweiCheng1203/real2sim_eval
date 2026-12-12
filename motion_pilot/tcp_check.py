"""Real-only TCP check as a warning, never used to substitute a position."""

from baseline import load, save, base, here
import sys

sys.path.insert(0, str(base / "phys_extra"))
import numpy as np
from response import fk
from inputs import CAL, episode


def run():
    rows = []
    H = np.linalg.inv(CAL["cameras"]["head"]["T_common_camera"])
    K = CAL["cameras"]["head"]["intrinsics"]
    for f in sorted((base / "samples" / "align").glob("*.npz")):
        c = f.stem
        z = load("align", c)
        ct, _, obs, _, _ = episode(c)
        t = ct["base_0"][z["ix"]]
        assert np.array_equal(t, z["ts"] * 1000000)
        qs = np.array([obs(ti) for ti in t])
        for q, side in enumerate(["left", "right"]):
            x = fk(
                qs[:, 7 * q : 7 * q + 6]
                + np.array(CAL["joint_total_offsets_rad"])[q * 6 : q * 6 + 6],
                side,
            )
            p = x @ H[:3, :3].T + H[:3, 3]
            for i in np.flatnonzero(z["active"][:, q]):
                u, v, d = p[i]
                rows.append(
                    dict(
                        case=c,
                        object=side,
                        i=int(i),
                        width_mm=round(qs[i, q * 7 + 6] * 1000, 2),
                        X=u,
                        Y=v,
                        Z=d,
                        proj_u=round(K["cx"] + u / d * K["fx"], 1),
                        proj_v=round(K["cy"] + v / d * K["fy"], 1),
                    )
                )
    save(here / "align/tcp.csv", rows)


if __name__ == "__main__":
    run()

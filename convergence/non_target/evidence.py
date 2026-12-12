"""Illustrate apparent motion on a fixed rack and genuine motion of a cup."""

from pathlib import Path
import sys
import cv2, numpy as np
from analyze import ROOT, PAIRS, valid, norm

E = Path("/mnt/data/clw/project/real2sim_eval")
sys.path[:0] = [str(E / "results/framework_20261212"), str(E)]
from measure import J, CAM, loc, sim

rows = []
for t, c, o, j in [
    ("grind_solid", "G183", "rack", 0),
    ("shiguan", "P086", "yellow_rack", 1),
    ("shiguan", "P052", "cup", 1),
]:
    z = np.load(ROOT / "samples" / t / (c + ".npz"))
    st = np.load(ROOT / "states" / t / (c + ".npz"))
    version = ("v1", "mujoco")[j]
    meta = J(E / "results/streams" / t / c / CAM / "verified.json")["sim"][version]
    k = [r[0] for r in PAIRS[t]].index(o)
    name = z["v1" if j == 0 else "mj"][k]
    obj = {v: int(u) for u, v in meta["ids"].items()}[name]
    di = k + j * len(z["v1"])
    f = z["feat"][:, len(z["ids"]) + di].astype(float)
    m = norm(f[:, 3:6] - f[0, 3:6]) * 1000
    true = st["motion"][:, di, 0]
    peak = np.where(valid(f, 0.15), m, -1).argmax()
    pick = [0, peak]
    sel = z["ix"][pick]
    frames = []
    for i, (_, im, _, ins) in zip(
        pick, sim(loc(version, t, c, CAM), sel, meta), strict=True
    ):
        pic = im[:, :, ::-1].copy()
        mask = (ins == obj).astype("uint8")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(pic, contours, -1, (25, 250, 255), 2, cv2.LINE_AA)
        pic = cv2.copyMakeBorder(
            pic, 52, 0, 0, 0, cv2.BORDER_CONSTANT, value=(38, 30, 22)
        )
        for y, s in [
            (20, f"{c}   {version}    {name}   frame {int(z['ix'][i])}"),
            (
                44,
                f"Body shift {true[i]:.1f} mm      Surface shift {m[i]:.1f} mm    {int(mask.sum())} pixels",
            ),
        ]:
            cv2.putText(
                pic,
                s,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (247, 247, 244),
                1,
                cv2.LINE_AA,
            )
        frames.append(pic)
    rows.append(np.hstack(frames))
cv2.imwrite(str(ROOT / "evidence.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 91])

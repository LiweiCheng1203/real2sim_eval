from measure import *
import csv

cv2.setNumThreads(1)
from pathlib import Path

CS = ["P012", "P040", "P046", "P090", "P063"]


def one(c):
    t = "shiguan"
    z = dict(np.load(F / f"samples/{t}/{c}.npz"))
    active = np.where(z["active"].any(1))[0]
    i_active = active[0]
    ix = z["ix"]
    info = J(E / "results/streams" / t / c / CAM / "verified.json")
    sel_ix = np.unique(
        np.r_[
            0,
            np.linspace(0, i_active - 1, 5).astype(int),
            np.linspace(i_active, active[-1], 24).astype(int),
        ]
    )
    if c == "P063":
        sel_ix = np.unique(
            np.r_[
                sel_ix,
                [27, 32, 37, 47, 57, 67, 77, 87, 97, 107, 117, 127, 137, 147, 157],
            ]
        )
    n = info["n"]
    p = Path(t) / "val" / c
    raw = DATA / "raw" / p
    files = [
        (raw / "base_0_rgb.mp4", "rgb24"),
        (DATA / "masks" / p / "base_0_masks.mkv", "gray"),
        (DATA / "depth" / p / "base_0_depth.mkv", "gray16le"),
    ]
    for path, fmt in files:
        assert sha(path) == info["source_sha256"][str(path)]
    sources = [source(path, set(ix[sel_ix]), n, fmt) for path, fmt in files]
    tiles = []
    stats = []
    for j, (a, b, d) in zip(sel_ix, zip(*sources, strict=True), strict=True):
        assert a[0] == b[0] == d[0] == ix[j]
        rgb = a[1][:, :, ::-1].copy()
        m = b[1]
        dep = registered(CAM, d[1])
        ids = z["ids"]
        if j < i_active:
            k = ids[
                (z["feat"][0, : len(ids), 0] > 400)
                & (z["feat"][0, : len(ids), 1] > 425)
            ].item()
            valid = (m == k) & (dep > 0)
            y, x = np.nonzero(valid)
            v = dep[valid] * 1000
            if len(v) > 15:
                u = np.stack([x, y], 1).astype(float)
                u -= u.mean(axis=0)
                proj = u @ np.linalg.eigh(u.T @ u)[1][:, 1]
                slope, intercept = np.polyfit(proj, v, 1)
                e = v - slope * proj - intercept
                mad = lambda x: np.median(abs(x - np.median(x)))
                stats.append(
                    [
                        c,
                        int(j),
                        len(v),
                        mad(v),
                        mad(e),
                        abs(np.corrcoef(v, proj)[0, 1]),
                        *np.percentile(v, [10, 50, 90]),
                    ]
                )
        for k in ids:
            mask = (m == k).astype("u1")
            y, x = np.nonzero(mask)
            if len(x) < 80:
                continue
            col = (40, 200, 255) if len(x) < 2000 else (20, 60, 255)
            cv2.drawContours(
                rgb,
                cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                -1,
                col,
                1,
            )
            cv2.putText(
                rgb,
                str(k),
                (int(x.mean()) - 8, int(y.mean()) - 13),
                0,
                0.53,
                (10, 10, 10),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                rgb,
                str(k),
                (int(x.mean()) - 8, int(y.mean()) - 13),
                0,
                0.53,
                col,
                1,
                cv2.LINE_AA,
            )
        cv2.putText(rgb, c + f" i={j}", (18, 28), 0, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.resize(rgb, (352, 264), interpolation=cv2.INTER_AREA))
    for i in range(0, len(tiles), 16):
        q = tiles[i : i + 16]
        q += [np.zeros_like(q[0])] * ((-len(q)) % 4)
        cv2.imwrite(
            c + "_" + str(i) + ".jpg",
            np.vstack([np.hstack(q[l : l + 4]) for l in range(0, len(q), 4)]),
        )
    return stats


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as s:
        with open("initial_depth.csv", "w") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "case",
                    "i",
                    "valid",
                    "mad_mm",
                    "axis_fit_resid_mad_mm",
                    "abs_corr",
                    "z10",
                    "z50",
                    "z90",
                ]
            )
            for rs in s.map(one, CS):
                w.writerows(rs)
                print(rs[0], flush=True)

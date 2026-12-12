"""Extract independent observations from the real wrist. No simulation or task outcomes."""

from baseline import base, here, load, save, Path, os, np
from inputs import episode, mount, origin, CAL, J
from measure import source, sha, DATA, E, J as read_meta, registered, calibration
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor
import cv2

side = os.getenv("ARM", "right")
cam = side + "_wrist_0"
assert side in ["left", "right"]
qi = int(side == "right")
k = CAL["cameras"]["head"]["intrinsics"]
W = np.array(CAL["cameras"][side + "_wrist"]["T_terminal_camera"])
A = np.linalg.inv(CAL["cameras"]["head"]["T_common_camera"])
local_tcp = (np.linalg.inv(W) @ origin(J[side + "_gripper_fixed_joint"]))[:3, 3]
out = here / ("wrist" if qi else "wrist_left")


def warp(q):
    H = mount(side)
    for i, x in enumerate(
        q[qi * 7 : qi * 7 + 6]
        + np.array(CAL["joint_total_offsets_rad"])[qi * 6 : qi * 6 + 6]
    ):
        joint = J[side + "_joint" + str(i + 1)]
        H = H @ origin(joint)
        v = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        H[:3, :3] = H[:3, :3] @ Rotation.from_rotvec(v * x).as_matrix()
    return A @ H @ W


def proc(c):
    t = "align"
    z = load(t, c)
    dirs = Path(t) / "val" / c
    info = read_meta(E / "results/streams" / t / c / cam / "verified.json")
    keys = [
        int(i)
        for i, s in info["sam_labels"].items()
        if s in ["toy brick", "wooden block"]
    ]
    ct, _, obs, _, _ = episode(c)
    ts = ct[cam]
    bs = ct["base_0"][z["ix"]]
    assert np.array_equal(bs, z["ts"] * 1000000)
    on = np.where(z["active"][:, qi])[0]
    if not len(on):
        return []
    fr = {int(np.argmin(abs(ts - bs[i]))): i for i in on}
    assert len(fr) == len(on)
    sources = []
    for path, fmt in [
        (DATA / "masks" / dirs / (cam + "_masks.mkv"), "gray"),
        (DATA / "raw" / dirs / (cam + "_rgb.mp4"), "rgb24"),
        (DATA / "depth" / dirs / (cam + "_depth.mkv"), "gray16le"),
    ]:
        assert sha(path) == info["source_sha256"][str(path)]
        sources.append(source(path, set(fr), info["n"], fmt))
    xy = calibration(cam)[0]
    values = []
    imgs = {}
    for (ix, mask), (iy, rgb), (iz, d) in zip(*sources, strict=True):
        assert ix == iy == iz
        i = fr[ix]
        dep = registered(cam, d)
        q = obs(ts[ix])
        H = warp(q)
        im = rgb[:, :, ::-1].copy()
        for sid in set(np.unique(mask)) & set(keys):
            y, x = np.where(mask == sid)
            Z = dep[y, x]
            good = (Z > 0) & (Z < 1.0)
            if len(y) < 60 or good.sum() < 20:
                continue
            points = np.c_[xy[y[good], x[good]] * Z[good, None], Z[good]]
            center = np.median(points, axis=0)
            dist = np.linalg.norm(center - local_tcp)
            if dist > 0.09:
                continue
            P = H[:3, :3] @ center + H[:3, 3]
            u, v = (
                round(P[0] / P[2] * k["fx"] + k["cx"]),
                round(P[1] / P[2] * k["fy"] + k["cy"]),
            )
            col = np.median(rgb[y, x], axis=0)
            spread = np.median(np.abs(points[:, 2] - center[2])) * 1000
            values.append(
                dict(
                    case=c,
                    i=i,
                    frame=ix,
                    delta_ms=round((ts[ix] - bs[i]) / 1.0e6, 2),
                    id=sid,
                    area=len(y),
                    valid_frac=good.mean(),
                    mad=spread,
                    dist_mm=dist * 1000,
                    width=q[qi * 7 + 6] * 1e3,
                    r=col[0],
                    g=col[1],
                    b=col[2],
                    x=P[0],
                    y=P[1],
                    z=P[2],
                    u=u,
                    v=v,
                    U=round(x.mean()),
                    V=round(y.mean()),
                )
            )
            if dist < 0.05 and len(y) >= 600:
                cv2.drawContours(
                    im,
                    cv2.findContours(
                        (mask == sid).astype("u1"),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )[0],
                    -1,
                    (0, 255, 50),
                    1,
                )
                cv2.putText(
                    im,
                    str(sid),
                    (round(x.mean()), round(y.mean())),
                    0,
                    0.55,
                    (0, 0, 255),
                    2,
                )
        imgs[i] = cv2.resize(im, (272, 204), interpolation=cv2.INTER_AREA)
        cv2.putText(
            imgs[i],
            f"{i}  {round(q[qi * 7 + 6] * 1000)}mm",
            (5, 18),
            0,
            0.49,
            (255, 255, 255),
            1,
        )
    grid = [imgs[i] for i in on[np.linspace(0, len(on) - 1, 12).round().astype(int)]]
    cv2.imwrite(
        str(out / (c + ".jpg")),
        np.vstack([np.hstack(grid[i : i + 4]) for i in range(0, 12, 4)]),
    )
    return values


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    print(local_tcp)
    with ProcessPoolExecutor(8) as pool:
        vals = sum(
            pool.map(
                proc, sorted(p.stem for p in (base / "samples/align").glob("*.npz"))
            ),
            [],
        )
    save(out / "raw.csv", vals)

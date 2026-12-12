"""Verify selected exposures from the paired, published render cache and from each real recording."""

import hashlib
import sys
import os
import json
import cv2
import numpy as np
from PIL import Image
from protocol import (
    CAMS,
    CASES,
    DATA,
    E,
    EP,
    J,
    LABEL,
    META,
    VERS,
    intr,
    plan,
    sha,
    stereo_depth,
    video,
    wr,
)
import pickle, time, struct
from concurrent.futures import ProcessPoolExecutor, as_completed
from eval_sink import loc, L, H, W
from metrics import registered, calibration

try:
    import av
except ImportError:
    sys.path.append("/dev/shm/sam3_env/.venv/lib/python3.11/site-packages")
    import av


def choose(p, want, fmt, n, check=None):
    with av.open(str(p)) as file:
        s = file.streams.video[0]
        s.thread_count = 2
        sel = {}
        for i, frame in enumerate(file.decode(s)):
            if i in want:
                if fmt == "rgb":
                    a = frame.to_ndarray(format="rgb24")
                else:
                    assert frame.format.name == fmt
                    a = frame.to_ndarray()
                assert a.shape[:2] == (480, 640)
                sel[i] = a
    assert i + 1 == n and len(sel) == len(want), (i, n, len(sel), want)
    if check:
        assert sha(p) == check
    return [sel[i] for i in want]


def half(a):
    return np.asarray(Image.fromarray(a).resize((320, 240)))


def cache(p, m, want):
    # Scan and re-hash the complete stream, decompress only RGB and Z of selected frames.
    h = hashlib.sha256()
    out = []
    with (p / "frames.lz4").open("rb", buffering=8 << 20) as f:
        for i in range(m["frames"]):
            for j in range(3):
                hd = f.read(4)
                (size,) = struct.unpack("<I", hd)
                assert 0 < size <= L.LZ4_compressBound(4 * H * W)
                block = f.read(size)
                assert len(block) == size
                h.update(hd)
                h.update(block)
                if j > 1 or i not in want:
                    continue
                a = np.empty((4, H * W) if j else (H, W, 3), "u1")
                assert (
                    L.LZ4_decompress_safe(block, a.ctypes.data, size, a.nbytes)
                    == a.nbytes
                )
                if j == 0:
                    rgb = a[::2, ::2].copy()
                else:
                    z = a.T.copy().view("<f4").reshape(H, W)[::2, ::2]
                    assert np.isfinite(z).all() and (z > 0).any()
                    out.append((rgb, z.copy()))
        assert not f.read(1) and h.hexdigest() == m["sha256"], p
    return np.stack([x[0] for x in out]), np.stack([x[1] for x in out])


def run(r, cam):
    t, c = r["task"], r["case"]
    a = video(t, c, cam)
    if a.exists():
        return str(a) + " cached"
    raw = DATA / "raw" / t / "val" / c
    clocks = pickle.load(open(raw / "image_timestamps.pkl", "rb"))
    rows = plan(t, c, clocks)[cam]
    want = sorted(set(x["index"] for x in rows))
    vid = J(E / "results/streams" / t / c / cam / "verified.json")
    n = len(clocks[cam + "_rgb"])
    assert vid["n"] == n and sha(raw / "action_traces.pkl") == r["action_sha256"]
    data = {
        "ix": np.array(want),
        "ns": np.array(clocks[cam + "_rgb"], np.int64)[want] * 1000000,
        "rows": json.dumps(rows),
        "action": r["action_sha256"],
    }
    for v in VERS:
        p = loc(v, t, c, cam)
        m = J(p / "meta.json")
        prov = m["provenance"]
        e = EP[t, c, LABEL[v]]
        assert m == vid["sim"][v] and m["frames"] == n
        assert (
            prov.get("action_sha256", prov.get("recorded_actions_sha256"))
            == e["action_sha256"]
            == r["action_sha256"]
        )
        if v == "mujoco":
            assert prov["xml_sha256"] == e["scene_sha256"]
        elif t == "shiguan":
            assert prov["sealed_inputs"]["trajectory"]["sha256"] == r["trace_sha256"]
        else:
            assert prov["trajectory_sha256"] == r["trace_sha256"]
        data[v + "_rgb"], data[v + "_z"] = cache(p, m, want)
        data[v + "_err"] = np.array(m["sim_time_error_ms"])[want]
        data[v + "_hash"] = m["sha256"]
    f = raw / (cam + "_rgb.mp4")
    data["real"] = np.stack(
        [half(a) for a in choose(f, want, "rgb", n, vid["source_sha256"][str(f)])]
    )
    f = DATA / "depth" / t / "val" / c / (cam + "_depth.mkv")
    zs = np.stack(
        [
            registered(cam, a)[::2, ::2]
            for a in choose(f, want, "gray16le", n, vid["source_sha256"][str(f)])
        ]
    )
    data["fs"] = np.where(zs > 0, zs, np.inf)
    # D405's registered RGB and rectified IR cameras differ. Use known paired IR, on its own pixel grid.
    meta = META[cam]
    Hinv = np.linalg.inv(np.array(meta["H_ir_rect_to_rgb_undist"]))
    fx, cx, fy, cy = intr(cam)
    xy, _, scale = calibration(cam)
    grid = cv2.perspectiveTransform(xy[::2, ::2] * [fx, fy] + [cx, cy], Hinv)
    # downsizing the IR by two combines pixel centres at 0 and 1
    uv = ((grid - 0.5) / 2).astype("f4")
    ir = []
    for eye in ("left", "right"):
        p = raw / (cam + "_ir_" + eye + ".mkv")
        ir.append(
            [
                np.repeat(half(a)[:, :, None], 3, axis=2)
                for a in choose(p, want, "gray", n)
            ]
        )
        data[eye + "_sha"] = sha(p)

    def sad(l, r):
        d = stereo_depth(l, r, meta["fx_used_for_depth"] / 2, meta["baseline_m"])
        z = cv2.remap(d, uv, None, cv2.INTER_NEAREST, borderValue=float("inf"))
        return (z * (scale[::2, ::2] * 1.0e4)).astype("f4")

    data["sad"] = np.stack([sad(*pair) for pair in zip(*ir)])
    wr(a, data)
    return (t, c, cam, len(want), max(abs(x["dt_ms"]) for x in rows))


if __name__ == "__main__":
    t0 = time.time()
    cases = (
        CASES if len(sys.argv) == 1 else [x for x in CASES if x["case"] in sys.argv[1:]]
    )
    with ProcessPoolExecutor(int(os.getenv("NPROC", "7"))) as pool:
        jobs = [pool.submit(run, r, cam) for r in cases for cam in CAMS]
        for i, f in enumerate(as_completed(jobs)):
            print(i + 1, round(time.time() - t0, 1), f.result(), flush=True)

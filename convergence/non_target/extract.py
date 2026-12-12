"""Re-extract selected non-target observations from sealed master streams on pro5000."""

from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

E = Path("/mnt/data/clw/project/real2sim_eval")
F = E / "results/framework_20261212"
O = Path(__file__).resolve().parent / "samples"
sys.path[:0] = [str(F), str(E)]
from measure import (
    CAM,
    DATA,
    J,
    VERS,
    source,
    sim,
    loc,
    calibration,
    registered,
    moments,
    sha,
)

GROUPS = {
    "shiguan": (
        ["white holder", "yellow test tube rack", "plastic cup", "test tube"],
        ["white_rack", "yellow_rack", "cup", "tube_1", "tube_2"],
        ["white_rack", "yellow_rack", "beaker", "tube0", "tube1"],
    ),
    "grind_solid": (
        ["white bowl", "white square tray", "yellow test tube rack"],
        ["small_bowl", "tray", "detail_rack"],
        ["rest", "tray", "rack"],
    ),
    "align": (
        ["wooden shape sorting board", "paper cup"],
        ["board", "cup"],
        ["sorting_board", "paper_cup"],
    ),
}


def process(p):
    t, c = p.parent.name, p.stem
    dest = O / t / p.name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        return str(dest)
    d = J(E / "results/streams" / t / c / CAM / "verified.json")
    lab = d["sam_labels"]
    with np.load(p) as z:
        ix, ts, active = z["ix"], z["ts"], z["active"]
    sel = set(ix.tolist())
    ids = [int(k) for k, l in lab.items() if l in GROUPS[t][0]]
    keys = [{s: int(k) for k, s in d["sim"][v]["ids"].items()} for v in VERS]
    paths = [
        DATA / f / t / "val" / c / (CAM + b)
        for f, b in (("depth", "_depth.mkv"), ("masks", "_masks.mkv"))
    ]
    for path in paths:
        assert sha(path) == d["source_sha256"][str(path)]
    sources = [
        source(path, sel, d["n"], fmt) for path, fmt in zip(paths, ("gray16le", "gray"))
    ]
    sims = [sim(loc(v, t, c, CAM), sel, d["sim"][v]) for v in VERS]
    xy = calibration(CAM)[0]
    blank = np.zeros((480, 640, 3), "u1")
    features = []
    for (i, dep), (j, mask), u, w in zip(*sources, *sims, strict=True):
        assert i == j == u[0] == w[0] == ix[len(features)]
        z = registered(CAM, dep)
        f = [moments(blank, z, mask == k, xy) for k in ids]
        for q, (_, rgb, zs, ins) in enumerate((u, w)):
            f.extend(
                moments(blank, zs, ins == keys[q].get(name, 65534), xy)
                for name in GROUPS[t][q + 1]
            )
        features.append(f)
    yy = np.array(features, dtype=np.float32)
    assert len(yy) == len(ix)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as h:
        np.savez_compressed(
            h,
            ix=ix,
            ts=ts,
            active=active,
            ids=ids,
            prompts=[lab[str(k)] for k in ids],
            v1=GROUPS[t][1],
            mj=GROUPS[t][2],
            feat=yy[:, :, [0, 1, 2, 3, 4, 5, 6, 10]],
        )
    tmp.replace(dest)
    return str(dest)


if __name__ == "__main__":
    import time

    start = time.time()
    with ProcessPoolExecutor(12) as pool:
        files = sorted(
            (F / "samples").glob("*/*.npz"), key=lambda p: (p.stem, p.parent.name)
        )
        for i, a in enumerate(pool.map(process, files)):
            print(i + 1, a, round(time.time() - start, 2), flush=True)

"""Standalone recheck and S4 export. Only the Python standard library is needed."""

from pathlib import Path
from statistics import mean, median
from math import isfinite
import csv, sys
from collections import Counter, defaultdict

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")


def read(name):
    return list(csv.DictReader((root / (name + ".csv")).open()))


def write(name, rows):
    with (root / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def eq(a, b):
    assert (a is None and not b) or (
        a is not None and abs(float(a) - float(b)) < 1e-9
    ), (a, b)


def avg(x, mid=False):
    vals = [float(v) for v in x if v != ""]
    assert all(isfinite(z) for z in vals)
    return (median(vals) if mid else mean(vals)) if vals else None


f, e, s, a, h = [
    read(n) for n in ("frames", "episodes", "summary", "audit", "depth_coverage")
]
assert (len(f), len(e), len(s), len(a), len(h)) == (3840, 180, 24, 180, 1340)
tasks = ["shiguan", "grind_solid", "align"]
comps = ["wrist", "scene", "moved", "target"]
fields = ["psnr_db", "ssim", "sad_absrel", "fs_absrel"]
ids = defaultdict(list)
for r in a:
    ids[r["task"], r["case"]].append(r)
    assert abs(int(r["dx"])) <= 12 and abs(int(r["dy"])) <= 12
assert Counter(x[0] for x in ids) == {k: 10 for k in tasks}
for g in ids.values():
    assert len(g) == 6 and len(set(r["action_sha256"] for r in g)) == 1
    for cam in set(r["cam"] for r in g):
        pair = [r for r in g if r["cam"] == cam]
        assert (
            len(pair) == 2
            and len(
                set(
                    (p["ir_left_sha256"], p["ir_right_sha256"], p["dy"], p["dx"])
                    for p in pair
                )
            )
            == 1
        )
co = defaultdict(list)
for r in f:
    co[
        tuple(
            r[z] for z in ("task", "case", "mode", "cam", "component", "phase", "arm")
        )
    ].append(r)
    assert bool(int(r["pixels"])) == bool(r["ssim"]) == bool(r["psnr_db"])
    for d in ("fs", "sad"):
        assert bool(r[d + "_absrel"]) == (int(r[d + "_pixels"]) >= 16)
for pair in co.values():
    assert len(pair) == 2 and {r["version"] for r in pair} == {"V1", "MuJoCo"}
    for key in (
        "ns",
        "index",
        "step",
        "region_px",
        "pixels",
        "sad_pixels",
        "fs_pixels",
        "dy",
        "dx",
    ):
        assert pair[0][key] == pair[1][key]
for row in e:
    t, c, v, md = (row[k] for k in ("task", "case", "version", "mode"))
    group = [x for x in f if (x["task"], x["case"], x["version"]) == (t, c, v)]
    for k in comps:
        m = "logged" if k != "wrist" and md == "native_wrist" else md
        rr = [x for x in group if x["component"] == k and x["mode"] == m]
        assert (
            len(rr)
            == int(row[k + "_requests"])
            == (4 if t == "shiguan" and k != "wrist" else 8)
        )
        assert sum(bool(x["ssim"]) for x in rr) == int(row[k + "_frames"]) > 0
        for j in fields:
            eq(avg([x[j] for x in rr]), row[k + "_" + j])
    eq(25 * sum(float(row[k + "_ssim"]) for k in comps), row["appearance"])
table = []
for row in s:
    t, v, m = (row[k] for k in ("task", "version", "mode"))
    g = [
        x
        for x in e
        if (t == "all" or x["task"] == t) and x["mode"] == m and x["version"] == v
    ]
    assert len(g) == int(row["n"]) == (30 if t == "all" else 10)
    for k in comps:
        for j in fields:
            eq(avg([x[k + "_" + j] for x in g], j.endswith("absrel")), row[k + "_" + j])
        for j in ["frames", "fs_frames", "sad_frames", "requests"]:
            eq(sum(int(x[k + "_" + j]) for x in g), row[k + "_" + j])
    eq(avg([x["appearance"] for x in g]), row["appearance"])
    if m != "logged":
        continue
    r = {
        k: row[k]
        for k in (
            "task",
            "version",
            "n",
            "appearance",
            "wrist_psnr_db",
            "wrist_ssim",
            "wrist_sad_absrel",
            "scene_psnr_db",
            "scene_ssim",
            "moved_psnr_db",
            "moved_ssim",
            "target_psnr_db",
            "target_ssim",
            "wrist_fs_absrel",
            "wrist_frames",
            "wrist_requests",
            "wrist_sad_frames",
            "wrist_fs_frames",
        )
    }
    for d in ["sad", "fs"]:
        u = [
            x
            for x in h
            if (x["task"] == t or t == "all")
            and x["version"] == v
            and x["component"] == "wrist"
        ]
        assert len(u) == int(row["wrist_frames"])
        r["wrist_" + d + "_missing_fraction"] = sum(
            int(x[d + "_missing"]) for x in u
        ) / sum(int(x[d + "_valid"]) for x in u)
    table.append(r)
pairs = []
for t, c in sorted(ids):
    d = {
        x["version"]: x
        for x in e
        if x["task"] == t and x["case"] == c and x["mode"] == "logged"
    }
    r = dict(
        task=t,
        case=c,
        V1=float(d["V1"]["appearance"]),
        MuJoCo=float(d["MuJoCo"]["appearance"]),
    )
    r["V1_minus_MuJoCo"] = r["V1"] - r["MuJoCo"]
    for k in comps:
        r[k + "_ssim_diff"] = float(d["V1"][k + "_ssim"]) - float(
            d["MuJoCo"][k + "_ssim"]
        )
    pairs.append(r)
write("table_s4", table)
write("paired", pairs)
print(
    "OK",
    len(ids),
    "paired episodes,",
    len(co),
    "paired region checks across protocols,",
    sum(int(x["unique_frames"]) for x in a) // 2,
    "unique triplets",
)
for t in tasks:
    delta = [z["V1_minus_MuJoCo"] for z in pairs if z["task"] == t]
    print(
        t,
        "mean V1 minus MuJoCo",
        round(mean(delta), 4),
        "V1 higher",
        sum(x > 0 for x in delta),
    )

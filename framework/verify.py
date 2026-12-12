"""Independent checks of exports, without NumPy, images or network dependencies."""

import csv
import os
from collections import Counter
from math import comb, isclose
from pathlib import Path
from statistics import mean

if not __debug__:
    raise RuntimeError("Run without -O so data validation stays enabled")

BASE = Path(os.environ.get("F", Path(__file__).resolve().parent))


def read(f):
    with (BASE / (f + ".csv")).open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def close(x, y):
    assert isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-9), (x, y)


def check():
    cases = read("cases")
    summary = read("summary")
    objects = read("gate/gate_objects")
    windows = read("object_windows")
    geo = read("surfaces")
    sem = read("semantics/semantic_summary")
    assert (
        len(cases) == 120
        and len(summary) == 6
        and len(windows) == 100
        and len(geo) == 360
    )
    assert (
        len(objects) == 739
        and len(set((r["task"], r["case"], r["version"]) for r in cases)) == 120
    )
    assert sum(int(r["frames"]) for r in cases) == 2 * 11081
    assert sum(int(w["n_active"]) > 0 for w in windows) == 91
    for w in windows:
        n = int(w["n_active"])
        k = int(w["n_ref"])
        assert 0 <= int(w["common_frames"]) <= k <= n
        assert int(w["use50"]) == int(k >= 5 and 2 * k >= n)
        for v in ["V1", "MuJoCo", "static", "V1_lag1s", "MuJoCo_lag1s"]:
            if k:
                xs = [float(w[v + "_hit" + str(tau)]) for tau in [20, 50, 100]] + [
                    float(w[v + "_visible"])
                ]
                assert 0 <= xs[0] <= xs[1] <= xs[2] <= xs[3] <= 1
                for x in xs:
                    close(x * k, round(x * k))
    for r in geo:
        prev = 0
        for tau in ["5", "10", "20", "50"]:
            p, q, f = [float(r[k + tau]) for k in "prf"]
            close(f, 2 * p * q / (p + q) if p + q else 0)
            assert prev <= f <= 1
            prev = f
        if r["support"] == "ids":
            close(round(float(r["swap_ssim"]), 4), 1)
    for r in cases:
        t, c, v = r["task"], r["case"], r["version"]
        (geo_row,) = [
            x
            for x in geo
            if (x["task"], x["case"], x["engine"], x["support"])
            == (t, c, v.lower(), "ids")
        ]
        for k in ("ssim", "rgb_mae", "f10"):
            close(r["ids_" + k], geo_row[k])
        obs = [
            o
            for o in objects
            if (o["task"], o["case"], o["engine"]) == (t, c, v.lower())
        ]
        ok = all(
            float(o["displacement_mm"]) < 10
            and float(o["functional_angle_deg"]) < 5
            and float(o["initial_penetration_mm"]) <= 1
            for o in obs
        )
        assert obs and int(r["physical_gate"]) == ok
        assert int(r["gate"]) == (ok and (t, c, v) != ("shiguan", "P090", "V1"))
        expected = [
            float(w[v + "_hit50"])
            for w in windows
            if (w["task"], w["case"], w["use50"]) == (t, c, "1")
        ]
        assert len(expected) == int(r["obj_n"])
        if expected:
            close(mean(expected), r["obj_hit50"])
        else:
            assert r["obj_hit50"] == ""
        if int(r["paired"]):
            assert int(r["same"]) == (r["sim"] == r["truth"])
        else:
            assert (t, c) == ("shiguan", "P090") and r["same"] == ""
    for r in summary:
        t, v = r["task"], r["version"]
        ss = [x for x in cases if (x["task"], x["version"]) == (t, v)]
        assert len(ss) == 20 and sum(int(x["truth"]) for x in ss) == 10
        for k in (
            "gate",
            "ids_ssim",
            "ids_rgb_mae",
            "ids_f10",
            "ssim",
            "z20",
            "obj_hit50",
            "obj_ade_mm",
            "tcp_mm",
            "same",
        ):
            close(r[k], mean(float(x[k]) for x in ss if x[k] != ""))
        assert float(r["obj_hit50"]) > float(r["obj_static"]) and float(
            r["obj_hit50"]
        ) > float(r["obj_lag"])
        (agree,) = [
            s
            for s in sem
            if (s["task"], s["version"], s["scope"], s["rule"])
            == (t, v, "paired", "core")
        ]
        close(r["same"], agree["agreement"])
        assert int(agree["n"]) == sum(int(x["paired"]) for x in ss)
    pairs = {}
    for r in cases:
        pairs.setdefault((r["task"], r["case"]), {})[r["version"]] = r
    assert all(
        len(p) == 2
        and p["V1"]["truth"] == p["MuJoCo"]["truth"]
        and p["V1"]["obj_n"] == p["MuJoCo"]["obj_n"]
        for p in pairs.values()
    )
    c = Counter((p["V1"]["same"], p["MuJoCo"]["same"]) for p in pairs.values())
    assert c == {
        ("1", "1"): 36,
        ("1", "0"): 10,
        ("0", "1"): 5,
        ("0", "0"): 8,
        ("", ""): 1,
    }
    close(2 * sum(comb(15, i) for i in range(6)) / 2**15, 0.3017578125)
    assert (
        sum(int(w["use50"]) for w in windows) == 59
        and sum(int(p["V1"]["obj_n"]) > 0 for p in pairs.values()) == 46
    )
    if (BASE / "preview").exists():
        for t, c in pairs:
            for k in range(3):
                for v in ("real", "v1", "mujoco"):
                    a = (BASE / "preview" / t / c / f"{k}_{v}.jpg").read_bytes()
                    assert a[:2] == b"\xff\xd8" and a[-2:] == b"\xff\xd9"
    print(
        "PASS 60 pairs, 739 bodies, 360 cloud comparisons, 100 object slots, 59 scored windows, 59 semantic pairs."
    )


if __name__ == "__main__":
    check()

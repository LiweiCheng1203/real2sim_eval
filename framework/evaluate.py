"""Score the archived clips and join independent checks. Offline, Python 3.10+ and NumPy."""

import csv
import math
import os
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O so data validation stays enabled")

BASE = Path(os.environ.get("F", Path(__file__).resolve().parent))
T = ("shiguan", "grind_solid", "align")
V = ("V1", "MuJoCo")
O = {T[0]: ("tube",), T[1]: ("mortar", "pestle"), T[2]: ("left", "right")}


def read(n):
    with (BASE / (n + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(n, rs):
    with (BASE / (n + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rs[0])
        w.writeheader()
        for r in rs:
            w.writerow(
                {
                    k: (
                        ""
                        if v is None or isinstance(v, float) and not math.isfinite(v)
                        else v
                    )
                    for k, v in r.items()
                }
            )


def avg(x):
    y = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(y)) if y else None


def idx(rs, v="version"):
    return {(r["task"], r["case"], r[v].lower()): r for r in rs}


def track(t, q, z, strict=False):
    # Real-only association. No reference track is chosen using a simulation.
    k = len(z["ids"])
    f = z["feat"][:, :k]
    n = len(f)
    if t == T[0]:
        # Rightmost tube is the working tube. Bridge a SAM ID break only if unique.
        left = f[0, (f[0, :, 0] > 400) & (f[0, :, 1] < 425), 1:3]
        assert len(left) == 2
        a, x, y = f[:, :, :3].transpose(2, 0, 1)
        cand = (a > 100) & (a < 6000) & (x > 100) & (x < 560) & (y > 20) & (y < 405)
        for u, v in left:
            cand &= np.hypot(x - u, y - v) > 20
        # Two initial background tubes cannot represent the workpiece.
        if not strict:
            cand[:, (f[0, :, 0] > 400) & (f[0, :, 1] < 425)] = False
        work = np.flatnonzero((f[0, :, 0] > 400) & (f[0, :, 1] > 425)).item()
        keep = cand[:, work].copy()
        if not strict:
            cand[keep] = False
            cand[keep, work] = True
        r = f[np.arange(n), cand.argmax(1)].copy()
        r[cand.sum(1) != 1] = np.nan
        return r
    u, v = ((320, 240), (295, 230))[q] if t == T[1] else ((265, 369), (386, 369))[q]
    d = np.linalg.norm(f[0, :, 1:3] - [u, v], axis=1)
    ok = (
        ((z["prompts"] == ("white bowl", "white pestle")[q]) & (d <= 65))
        if t == T[1]
        else ((d < 30) & (f[0, :, 0] >= 150) & (f[0, :, 0] < 1400))
    )
    if not ok.any():
        return np.full_like(f[:, 0], np.nan)
    return f[:, np.where(ok, d, np.inf).argmin()]


def good(x, mad=0.04):
    return (
        (x[:, 0] >= max(35, 0.15 * x[0, 0]))
        & (x[:, 0] < 6 * x[0, 0])
        & (x[:, 10] >= 0.4 * x[:, 0])
        & (x[:, 5] > 0.15)
        & (x[:, 5] < 0.9)
        & (x[:, 6] < mad)
        & np.isfinite(x[:, 1:6]).all(1)
    )


def windows(t, c, z, mad=0.04, strict=False):
    k = len(z["ids"])
    L = (z["feat"].shape[1] - k) // 2
    act = z["active"]
    assert L == (2 if t == "align" else 3)
    for q, name in enumerate(O[t]):
        on = act.any(1) if t == T[0] else act[:, 1 - q if t == T[1] else q]
        r = track(t, q, z, strict)
        ok = good(r, mad)
        ref = on & ok & ok[0]
        dt = r - r[0]
        row = dict(
            task=t,
            case=c,
            object=name,
            n_active=int(on.sum()),
            n_ref=int(ref.sum()),
            ref_cov=ref.sum() / max(1, on.sum()),
        )
        for rate in (30, 50, 70):
            row["use" + str(rate)] = int(
                ref.sum() >= 5 and row["ref_cov"] >= rate / 100
            )
        both = ref.copy()
        errors = {}
        for j, v in enumerate((*V, "static")):
            x = z["feat"][:, k + j * L + q] if j < 2 else np.broadcast_to(r[0], r.shape)
            valid = good(x, mad) & good(x, mad)[0]
            both &= valid
            for shift in [0, 5] if j < 2 else [0]:
                u = v + ("_lag1s" if shift else "")
                ind = np.maximum(0, np.arange(len(r)) - shift)
                dev = (x[ind] - x[0]) - dt
                e = np.linalg.norm(dev[:, 3:6], axis=1) * 1000
                e2 = np.linalg.norm(dev[:, 1:3], axis=1)
                e[~valid[ind]] = np.inf
                errors[u] = (e, e2)
                row[u + "_visible"] = avg(valid[ind][ref])
                for tau in (20, 50, 100):
                    row[u + "_hit" + str(tau)] = avg(e[ref] <= tau)
        row["common_frames"] = int(both.sum())
        for v in (*V, "static"):
            e, e2 = errors[v]
            row[v + "_ade_mm"] = avg(e[both])
            row[v + "_ade_px"] = avg(e2[both])
        yield row


def run():
    g = idx(read("gate/gate_cases"), "engine")
    p = idx(read("phys_extra/phys_cases"))
    s = idx([r for r in read("semantics/semantic_cases") if r["rule"] == "core"])
    d = idx(read("prior/d1"), "engine")
    assert len(g) == len(s) == len(d) == 120 and len(p) == 180
    surfaces = read("surfaces")
    geo = {
        k: idx([r for r in surfaces if r["support"] == k], "engine")
        for k in ("ids", "rays", "raw")
    }
    assert all(len(d) == 120 for d in geo.values())
    rows = []
    objects = []
    for t in T:
        files = sorted((BASE / "samples" / t).glob("*.npz"))
        assert len(files) == 20
        for file in files:
            c = file.stem
            with np.load(file, allow_pickle=False) as data:
                z = dict(data)
            win = list(windows(t, c, z))
            objects += win
            alt = {
                "loose": list(windows(t, c, z, mad=0.06)),
                "strict": list(windows(t, c, z, strict=True)),
            }
            a = z["stat"]
            n = len(a)
            assert a.shape == (n, 2, 4, 8) and np.all(
                a[:, 0, :, :3:2] == a[:, 1, :, :3:2]
            )
            for j, v in enumerate(V):
                key = t, c, v.lower()
                sem = s[key]
                gate = g[key]
                phy = p[key]
                old = d[key]
                assert (
                    str(z["action"]) == sem["action_sha256"]
                    and phy["real_success"] == sem["real_success"]
                )
                row = dict(
                    task=t,
                    case=c,
                    version=v,
                    frames=n,
                    truth=int(sem["real_success"]),
                    sim=sem["sim_success"],
                    paired=int(sem["paired"]),
                    same=int(sem["matched"]) if sem["paired"] == "1" else None,
                    gate=int(gate["gate_pass"]),
                    physical_gate=int(gate["physical_pass"]),
                    problem=gate["failures"] or gate["extra"] or gate["missing"],
                    drift_mm=float(gate["position_mm_max"]),
                    rotation_deg=float(gate["functional_angle_deg_max"]),
                    overlap_mm=float(gate["penetration_mm_max"]),
                )
                for method in geo:
                    info = geo[method][key]
                    for name in (
                        "ssim",
                        "rgb_mae",
                        "p10",
                        "r10",
                        "f5",
                        "f10",
                        "f20",
                        "f50",
                    ):
                        row[method + "_" + name] = float(info[name])
                for h, prefix in enumerate(["", "part_", "support_", "uncorrected_"]):
                    m = a[:, j, h]
                    vis = m[:, 0] > 0
                    dep = m[:, 2] > 0
                    row[prefix + "vis_frames"] = int(vis.sum())
                    row[prefix + "dep_frames"] = int(dep.sum())
                    row[prefix + "ssim"] = avg(m[vis, 1])
                    row[prefix + "depth_coverage"] = avg(m[vis, 2] / m[vis, 0])
                    for i, mm in enumerate([10, 20, 50]):
                        row[prefix + "z" + str(mm)] = avg(m[dep, 3 + i] / m[dep, 2])
                for name in (
                    "ssim",
                    "lpips_alex",
                    "object_f1",
                    "surface_f1_1cm",
                    "depth_quality",
                    "position_quality",
                ):
                    row["full_" + name] = float(old[name])
                row["tcp_mm"] = float(phy["tcp_mm"])
                row["command_tcp_mm"] = float(p[t, c, "command"]["tcp_mm"])
                for rate in (50, 30, 70):
                    sel = [w for w in win if w["use" + str(rate)]]
                    col = "obj_" if rate == 50 else "cov" + str(rate) + "_"
                    row[col + "n"] = len(sel)
                    for m in (
                        "hit20",
                        "hit50",
                        "hit100",
                        "ade_mm",
                        "ade_px",
                        "visible",
                    ):
                        row[col + m] = avg(w[v + "_" + m] for w in sel)
                    for b, k in (("static", "static"), ("lag", v + "_lag1s")):
                        row[col + b] = avg(w[k + "_hit50"] for w in sel)
                for kind, ws in alt.items():
                    row[kind + "_n"] = sum(w["use50"] for w in ws)
                    row[kind + "_hit50"] = avg(
                        w[v + "_hit50"] for w in ws if w["use50"]
                    )
                rows.append(row)
    assert len(rows) == 120 and len(objects) == 100
    save("object_windows", objects)
    save("cases", rows)
    scores = []
    ci = []
    rng = np.random.default_rng(901)
    fields = [
        k
        for k in rows[0]
        if k
        not in (
            "task",
            "case",
            "version",
            "problem",
            "sim",
            "truth",
            "frames",
            "paired",
        )
    ]
    for t in T:
        oo = [w for w in objects if w["task"] == t]
        pair = []
        for v in V:
            rr = [r for r in rows if r["task"] == t and r["version"] == v]
            pair.append(rr)
            scores.append(
                dict(
                    task=t,
                    version=v,
                    cases=len(rr),
                    frames=sum(r["frames"] for r in rr),
                    semantic_n=sum(r["paired"] for r in rr),
                    active_windows=sum(w["n_active"] > 0 for w in oo),
                    observed_windows=sum(w["use50"] for w in oo),
                    observed_episodes=sum(r["obj_n"] > 0 for r in rr),
                    **{k: avg(r[k] for r in rr) for k in fields},
                )
            )
        assert [r["case"] for r in pair[0]] == [r["case"] for r in pair[1]]
        for k in (
            "ids_ssim",
            "ids_rgb_mae",
            "ids_f5",
            "ids_f10",
            "ids_f20",
            "ssim",
            "z10",
            "z20",
            "z50",
            "full_ssim",
            "full_lpips_alex",
            "full_object_f1",
            "full_surface_f1_1cm",
            "tcp_mm",
            "obj_hit20",
            "obj_hit50",
            "obj_hit100",
            "obj_ade_mm",
            "obj_ade_px",
            "obj_visible",
            "same",
        ):
            x = np.array(
                [
                    r[k] - q[k]
                    for r, q in zip(*pair)
                    if r[k] is not None and q[k] is not None
                ]
            )
            if not len(x):
                continue
            l, h = np.quantile(
                rng.choice(x, size=(20000, len(x))).mean(1), [0.025, 0.975]
            )
            ci.append(
                dict(task=t, metric=k, n=len(x), mean_v1_minus_mj=x.mean(), lo=l, hi=h)
            )
    save("summary", scores)
    shared = {
        (r["task"], r["version"]): r
        for r in read("semantics/semantic_summary")
        if r["rule"] == "core" and r["scope"] == "paired"
    }
    table = []
    for r in scores:
        q = shared[r["task"], r["version"]]
        assert (
            int(q["n"]) == r["semantic_n"]
            and abs(float(q["agreement"]) - r["same"]) < 1e-8
        )
        table.append(
            dict(
                task=r["task"],
                version=r["version"],
                n=r["cases"],
                gate_pass=round(r["gate"] * r["cases"]),
                roi_ssim=round(r["ids_ssim"], 5),
                rgb_mae=round(r["ids_rgb_mae"], 3),
                surface_f1_10mm=round(r["ids_f10"], 5),
                object_hit50=round(r["obj_hit50"], 5),
                object_episodes=r["observed_episodes"],
                scored_windows=r["observed_windows"],
                active_windows=r["active_windows"],
                tcp_mm=round(r["tcp_mm"], 3),
                matched=q["matches"],
                paired=q["n"],
                agreement=round(r["same"], 5),
                tp=q["tp"],
                fn=q["fn"],
                tn=q["tn"],
                fp=q["fp"],
            )
        )
    save("scorecard", table)
    save("paired_ci", ci)
    checks = []
    for t in T:
        for v in V:
            rr = [r for r in rows if r["task"] == t and r["version"] == v]
            for kind, key, cut in [
                ("primary", "obj_", 50),
                ("low_coverage", "cov30_", 30),
                ("high_coverage", "cov70_", 70),
                ("mad60mm", "loose_", 50),
                ("unique_tube", "strict_", 50),
            ]:
                for split in ("all", "success", "failure"):
                    chosen = [
                        r
                        for r in rr
                        if split == "all" or r["truth"] == int(split == "success")
                    ]
                    subset = [r for r in chosen if r[key + "n"]]
                    checks.append(
                        dict(
                            task=t,
                            version=v,
                            mode=kind,
                            coverage=cut,
                            real=split,
                            n=len(chosen),
                            scored=len(subset),
                            windows=sum(r[key + "n"] for r in subset),
                            hit50=avg(r[key + "hit50"] for r in subset),
                        )
                    )
    save("object_sensitivity", checks)
    for w in scores:
        print(
            w["task"],
            w["version"],
            *(
                f"{k}={w[k]:.4g}" if w[k] is not None else "-"
                for k in "frames observed_windows active_windows observed_episodes ssim z10 z20 z50 full_surface_f1_1cm obj_hit50 obj_static obj_lag obj_ade_mm obj_visible cov30_hit50 cov70_hit50".split()
            ),
        )


if __name__ == "__main__":
    run()

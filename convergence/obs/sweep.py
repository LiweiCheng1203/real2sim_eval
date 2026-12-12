"""Alignment task only. Recompute real selections, then score both paired replays."""

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
out = Path(__file__).resolve().parent
parent = (
    Path(sys.argv[1]).resolve()
    if __name__ == "__main__" and len(sys.argv) > 1
    else out.parents[1]
)
framework, pilot = parent / "framework_20261212", parent / "motion_pilot_20261212"
os.environ.update(B=str(framework), PILOT=str(pilot), F=str(framework))
sys.path.insert(0, str(pilot))
from baseline import load, active, qualifies, good, table
from compare import use_wrist
from align_relink import PILOT, estimate

RADII = (35, 45, 55)
LIMITS = (20, 30, 40, 50, 65, 80, 1000)
BASE = "w45_d50"
ENG = ("V1", "MJ")


def save(name, data):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, data[0])
        w.writeheader()
        for r in data:
            w.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, float) else v
                    for k, v in r.items()
                }
            )


def norm(x):
    return np.linalg.norm(x, axis=-1)


def center_residual(t, p):
    # Only for auditing continuity. Never fill an unobserved reference.
    e = np.full(len(p), np.nan)
    dt = t[2:] - t[:-2]
    a = (t[1:-1] - t[:-2]) / dt
    e[1:-1] = norm(p[1:-1] - (p[:-2] + (p[2:] - p[:-2]) * a[:, None]))
    return e


def prep():
    raw = defaultdict(list)
    for folder, side in (("wrist", "right"), ("wrist_left", "left")):
        for r in table(pilot / folder / "raw.csv"):
            raw[r["case"], side].append(
                {k: float(v) for k, v in r.items() if k != "case"}
            )
    flags = {
        (r["case"], r["object"], int(r["i"])): r for r in table(pilot / "crossview.csv")
    }
    tcp = {
        (r["case"], r["object"], int(r["i"])): r for r in table(pilot / "align/tcp.csv")
    }
    labels = {
        r["case"]: int(r["truth"])
        for r in table(framework / "cases.csv")
        if r["task"] == "align"
    }
    streams = []
    for c, truth in sorted(labels.items()):
        z = load("align", c)
        for q, o in enumerate(("left", "right")):
            on = active("align", q, z)
            if not on.any():
                continue
            ix = np.where(on)[0]
            h = estimate(z, q)
            anchor = h["seed"]
            seed = h["r"][anchor]
            x0 = seed[3:6] * 1000
            # Nominal head-only estimate and same real-only TCP depth guard as in the pilot.
            head = h["r"][:, 3:6].astype(float) * 1000
            valid = h["ok"] & on
            head[~valid] = np.nan
            guard = valid.copy()
            hand = np.full_like(head, np.nan)
            for i in ix:
                f = flags[c, o, i]
                assert int(f["head"]) == valid[i]
                guard[i] &= not int(f["head_flag"])
                hand[i] = [float(tcp[c, o, i][k]) * 1000 for k in "XYZ"]
            phase = np.zeros(len(on), int)
            for j, group in enumerate(np.array_split(ix, 3), 1):
                phase[group] = j
            variants = {
                "head": (valid, head),
                "guard": (guard, head),
            }
            for rad in RADII:
                w = np.full_like(head, np.nan)
                idx, xyz, _ = use_wrist(raw[c, o], seed, z["ts"], on, rad)
                w[idx] = xyz * 1000
                assert on[idx].all()
                wok = np.isfinite(w[:, 0])
                dual = valid & wok
                sep = norm(head - w)
                if rad == 45:
                    wrist = w
                    for i in ix:
                        f = flags[c, o, i]
                        assert int(f["wrist"]) == wok[i]
                        if dual[i]:
                            assert abs(float(f["both_mm"]) - sep[i]) < 0.001
                fused = np.where(wok[:, None], w, head)
                variants[f"wrist{rad}"] = (wok, w)
                for threshold in LIMITS:
                    ok = (guard | wok) & ~(dual & (sep > threshold))
                    variants[f"w{rad}_d{threshold}"] = (ok, fused)
            # Use exactly the retained support above, with a different choice where both views agree.
            ok, fused = variants[BASE]
            variants["head_priority"] = (ok, np.where(guard[:, None], head, fused))
            k = len(z["ids"])
            stride = (z["feat"].shape[1] - k) // 2
            sim = {}
            for j, e in enumerate(ENG):
                x = z["feat"][:, k + j * stride + q]
                a = (x[:, 3:6] - x[anchor, 3:6]) * 1000
                a[~(good(x) & good(x)[anchor])] = np.nan
                sim[e] = a
            views = {
                k: np.where(mask[:, None], p, np.nan)
                for k, (mask, p) in variants.items()
            }
            streams.append(
                dict(
                    case=c,
                    side=o,
                    truth=truth,
                    views=views,
                    head=head,
                    wrist=wrist,
                    x0=x0,
                    on=on,
                    hand=hand,
                    t=z["ts"],
                    phase=phase,
                    sim=sim,
                )
            )
    assert len(streams) == 39
    return streams


def qtile(y, q):
    x = np.asarray(y, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if len(x) else None


def project(d, opt):
    p = d["views"][opt]
    sel = np.isfinite(p[:, 0])
    on = d["on"]
    assert on[sel].all()
    eligible = qualifies(int(sel.sum()), int(on.sum()))
    scored = sel & eligible
    return sel, scored


def metrics(d, opt):
    on = d["on"]
    phase = d["phase"]
    p = d["views"][opt]
    sel, scored = project(d, opt)
    _, paired = project(d, BASE)
    late = phase == 3
    hand_far = norm(d["hand"] - d["x0"]) > 50
    assert on[hand_far].all()
    delta = p - d["x0"]
    e = {k: norm(x - delta) for k, x in d["sim"].items()}
    common = scored & np.isfinite(e["V1"]) & np.isfinite(e["MJ"])
    same = paired & common
    move = norm(delta) > 50
    out = dict(
        mode=opt,
        case=d["case"],
        object=d["side"],
        truth=d["truth"],
        n=int(on.sum()),
        eligible=int(scored.any()),
        ref=int(sel.sum()),
        scored=int(scored.sum()),
        late_n=int(late.sum()),
        late=int((late & sel).sum()),
        late_pass=int(scored.any() and (sel & late).sum() * 2 >= late.sum()),
        hand_far_n=int(hand_far.sum()),
        hand_far=int((hand_far & sel).sum()),
        hand_near_n=int((on & ~hand_far).sum()),
        hand_near=int((~hand_far & sel).sum()),
        moved=int((move & scored).sum()),
        common=int(common.sum()),
        matched=int(same.sum()),
    )
    for k in ENG:
        out[k + "_mm"] = float(e[k][common].mean()) if common.any() else None
        out[k + "_hit20"] = float((e[k][scored] <= 20).mean()) if scored.any() else None
        out[k + "_hit50"] = float((e[k][scored] <= 50).mean()) if scored.any() else None
        out[k + "_matched"] = float(e[k][same].mean()) if same.any() else None
    return out


def avg(rows, field):
    d = defaultdict(list)
    for r in rows:
        if r[field] is not None:
            d[r["case"]].append(r[field])
    return float(np.mean([np.mean(o) for o in d.values()])) if d else None


def summarize(rows):
    x = []
    for opt in dict.fromkeys(r["mode"] for r in rows):
        sub = [r for r in rows if r["mode"] == opt]
        for grp, values in (
            ("all", sub),
            ("success", [r for r in sub if r["truth"]]),
            ("failure", [r for r in sub if not r["truth"]]),
            ("pilot", [r for r in sub if r["case"] in PILOT]),
            ("other", [r for r in sub if r["case"] not in PILOT]),
            ("left", [r for r in sub if r["object"] == "left"]),
            ("right", [r for r in sub if r["object"] == "right"]),
        ):
            a = dict(
                mode=opt,
                group=grp,
                objects=len(values),
                episodes=len({r["case"] for r in values if r["eligible"]}),
            )
            for k in "eligible n ref scored common late_pass late_n late hand_far_n hand_far hand_near_n hand_near moved matched".split():
                a[k] = sum(r[k] for r in values)
            for k in ENG:
                for field in ("_mm", "_hit20", "_hit50", "_matched"):
                    a[k + field] = avg(values, k + field)
            x.append(a)
    return x


def detail(streams):
    diag = []
    for d in streams:
        h, w = d["head"], d["wrist"]
        dist = norm(h - w)
        hr, wr = center_residual(d["t"], h), center_residual(d["t"], w)
        speed_h, speed_w = (
            norm(np.diff(h - d["hand"], axis=0)),
            norm(np.diff(w - d["hand"], axis=0)),
        )
        for i in np.where(np.isfinite(dist))[0]:
            row = dict(
                case=d["case"],
                object=d["side"],
                i=i,
                phase=d["phase"][i],
                truth=d["truth"],
                sep=dist[i],
                head_minus_wrist_z=h[i, 2] - w[i, 2],
                head_curve=hr[i],
                wrist_curve=wr[i],
                head_vs_hand=speed_h[i - 1],
                wrist_vs_hand=speed_w[i - 1],
                guard_censored=int(not np.isfinite(d["views"]["guard"][i, 0])),
            )
            diag.append(
                {
                    k: (v if isinstance(v, str) or np.isfinite(v) else None)
                    for k, v in row.items()
                }
            )
    table = []
    for side in ("both", "left", "right"):
        source = [r for r in diag if (side == "both" or r["object"] == side)]
        for lo, hi in [
            (0, 20),
            (20, 30),
            (30, 40),
            (40, 50),
            (50, 65),
            (65, 80),
            (80, 1000),
            (0, 50),
            (50, 1000),
            (0, 1000),
        ]:
            band = [
                r for r in source if lo <= r["sep"] <= hi and (lo == 0 or r["sep"] > lo)
            ]
            if not band:
                continue
            item = dict(
                side=side,
                lo=lo,
                hi=hi,
                n=len(band),
                cases=len(set(r["case"] for r in band)),
                censored=sum(r["guard_censored"] for r in band),
                late=sum(r["phase"] == 3 for r in band),
                z_gt30=sum(r["head_minus_wrist_z"] > 30 for r in band),
                z_med=qtile([r["head_minus_wrist_z"] for r in band], 0.5),
                sep_med=qtile([r["sep"] for r in band], 0.5),
            )
            for col in ("curve", "vs_hand"):
                a, b = ("head_" + col, "wrist_" + col)
                paired = [r for r in band if r[a] is not None and r[b] is not None]
                item[col + "_n"] = len(paired)
                for field in (a, b):
                    item[field + "_med"] = qtile([r[field] for r in paired], 0.5)
                    item[field + "_p90"] = qtile([r[field] for r in paired], 0.9)
            table.append(item)
    save("obs_overlap", diag)
    save("obs_conflict", table)


def robust_grid(streams, rows):
    """Keep support fixed in a second analysis. Resample entire episodes together across settings."""
    report, fixed, intervals = [], [], []
    rng = np.random.default_rng(20261213)
    for minimum in (20, 30):
        grid = [
            f"w{rad}_d{lim}" for rad in RADII for lim in LIMITS if minimum <= lim <= 80
        ]
        constant = []
        for d in streams:
            masks = [project(d, k)[1] for k in grid]
            common = np.logical_and.reduce(masks)
            same = (
                common
                & np.isfinite(d["sim"]["V1"][:, 0])
                & np.isfinite(d["sim"]["MJ"][:, 0])
            )
            positions = np.stack([d["views"][k][common] for k in grid], axis=1)
            dist = np.max(norm(positions - d["views"][BASE][common, None]), axis=1)
            report.append(
                dict(
                    minimum=minimum,
                    case=d["case"],
                    object=d["side"],
                    support=int(common.sum()),
                    all_sim=int(same.sum()),
                    changed=int((dist > 1e-6).sum()),
                    max_dev=dist.max() if len(dist) else None,
                )
            )
            if same.any():
                for k in grid:
                    delta = d["views"][k][same] - d["x0"]
                    constant.append(
                        dict(
                            case=d["case"],
                            object=d["side"],
                            mode=k,
                            common=same.sum(),
                            **{
                                e + "_mm": norm(d["sim"][e][same] - delta).mean()
                                for e in ENG
                            },
                        )
                    )
        for group in ("all", "other"):
            mask = [
                r
                for r in rows
                if r["mode"] in grid and (group == "all" or r["case"] not in PILOT)
            ]
            cases = sorted(set(r["case"] for r in mask))
            draws = rng.integers(0, len(cases), (20000, len(cases)))
            projected = []
            for k in grid:
                v = [r for r in mask if r["mode"] == k]
                w = [r for r in constant if r["mode"] == k and r["case"] in cases]
                item = dict(
                    minimum=minimum,
                    group=group,
                    mode=k,
                    episodes=len(cases),
                    fixed_frames=int(sum(r["common"] for r in w)),
                    fixed_objects=len(w),
                )
                x = np.array(
                    [
                        [avg([r for r in v if r["case"] == c], e + "_mm") for e in ENG]
                        for c in cases
                    ]
                )
                assert np.isfinite(x).all()
                y = x[:, 0] - x[:, 1]
                delta = y[draws].mean(1)
                projected.append(delta)
                for j, e in enumerate(ENG):
                    item[e + "_mm"] = x[:, j].mean()
                    item[e + "_fixed_mm"] = avg(w, e + "_mm")
                item.update(
                    delta_mm=y.mean(),
                    ci_low=qtile(delta, 0.025),
                    ci_high=qtile(delta, 0.975),
                    max_leave_one_out=(y.sum() - y.min()) / (len(y) - 1),
                )
                fixed.append(item)
            top = np.max(projected, axis=0)
            intervals.append(
                dict(
                    minimum=minimum,
                    group=group,
                    episodes=len(cases),
                    settings=len(grid),
                    max_delta_low=qtile(top, 0.025),
                    max_delta_high=qtile(top, 0.975),
                    prob_all_v1_lower=(top < 0).mean(),
                )
            )
    save("obs_common", report)
    save("obs_fixed", fixed)
    save("obs_grid_bootstrap", intervals)


if __name__ == "__main__":
    streams = prep()
    windows = [metrics(d, opt) for d in streams for opt in d["views"]]
    totals = summarize(windows)
    old = {
        (r["mode"], r["case"], r["object"]): r
        for r in table(pilot / "windows.csv")
        if r["task"] == "align"
    }
    for r in windows:
        legacy = {
            BASE: "strict",
            "head": "head",
            "guard": "guard",
            "w45_d1000": "wrist_first",
        }.get(r["mode"])
        if legacy:
            v = old[legacy, r["case"], r["object"]]
            for k in ("ref", "scored", "late", "common"):
                assert r[k] == int(v[k]) * (r["eligible"] if k == "common" else 1), (
                    k,
                    r,
                    v,
                )
            if r["eligible"]:
                for k in ENG:
                    for field, check in [
                        ("_mm", "_common_mm"),
                        ("_hit20", "_hit20"),
                        ("_hit50", "_hit50"),
                    ]:
                        assert abs(r[k + field] - float(v[k + check])) < 1e-4, (
                            k,
                            field,
                            r,
                            v,
                        )
    save("obs_windows", windows)
    save("obs_sweep", totals)
    detail(streams)
    robust_grid(streams, windows)
    print("OK", len(windows), len(totals))

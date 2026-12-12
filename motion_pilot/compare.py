"""Recompute the original paired evaluator, candidate changes and ablations on one cohort."""

from baseline import base, here, load, T, O, good, track, active, qualifies, table, save
import numpy as np
from collections import defaultdict
from statistics import mean
from tube.trial import first_anchor, continuity
from grind.recover import recover


def color(x):
    return x / np.sum(x)


def use_wrist(rows, anchor, ts, on, maxdist=45):
    # Require seeing this particular initial block with the same SAM ID in >=3 exposures.
    byid = defaultdict(list)
    first = np.flatnonzero(on)[0]
    for r in rows:
        if (
            abs(r["delta_ms"]) <= 20
            and 3000 <= r["area"] <= 18000
            and r["dist_mm"] < maxdist
            and r["valid_frac"] > 0.70
            and r["mad"] < 10
            and np.linalg.norm(
                color(anchor[7:10]) - color(np.array([r[k] for k in "rgb"]))
            )
            < 0.09
        ):
            byid[int(r["id"])].append(r)
    candidates = []
    for j, seq in byid.items():
        ix = np.array([int(a["i"]) for a in seq])
        xyz = np.array([[r[k] for k in "xyz"] for r in seq])
        near = (np.linalg.norm(xyz - anchor[3:6], axis=1) < 0.020) & (ix <= first + 12)
        if np.sum(near) < 3:
            continue
        # Three observations in four sampled times and no extrapolation through a dropout.
        ids = np.where(near)[0]
        starts = [i for i, k in zip(ids, ids[2:]) if ix[k] - ix[i] <= 3]
        if not starts:
            continue
        start = starts[0]
        mask = np.arange(len(ix)) >= start
        # Reject discontinuities and forbid reattaching after a gap longer than 1 second.
        last = start
        for i in range(start + 1, len(ix)):
            dt = (ts[ix[i]] - ts[ix[last]]) / 1000
            if dt > 1.05:
                mask[i:] = False
                break
            if np.linalg.norm(xyz[i] - xyz[last]) > 0.025 + 0.55 * dt:
                mask[i] = False
            else:
                last = i
        candidates.append((ix[mask], xyz[mask], j))
    # Two individually anchored, consecutive masks may relabel the same stationary block.
    if len(candidates) == 2:
        (ia, xa, ja), (ib, xb, jb) = sorted(candidates, key=lambda item: item[0][0])
        if (
            ib[0] == ia[-1] + 1
            and np.linalg.norm(xb[0] - xa[-1]) < 0.010
            and np.linalg.norm(xa[-1] - anchor[3:6]) < 0.020
        ):
            return (
                np.r_[ia, ib],
                np.vstack((xa, xb)),
                dict(zip(np.r_[ia, ib], np.repeat([ja, jb], [len(ia), len(ib)]))),
            )
    if len(candidates) == 1:
        return candidates[0]
    return np.array([], int), np.zeros((0, 3)), None


def window(t, c, o, q, z):
    ref = track(t, q, z)
    on = active(t, q, z)
    if not np.any(on):
        return [], [], [], []
    key = t, c, o
    n = on.sum()
    a = np.where(on)[0]
    parts = np.array_split(a, 3)
    to = np.arange(len(ref))
    baseline = good(ref) & good(ref)[0]
    v = baseline.copy()
    pos = ref[:, 3:6].copy()
    anchor = 0
    if key in updates:
        new = updates[key]
        assert [int(x["i"]) for x in new] == list(to)
        anchor = int(new[0].get("anchor", 0))
        assert anchor < a.min()
        v = np.array([int(x["ref_valid"]) for x in new], bool)
        pos = np.array([[float(x[k] or "nan") for k in "xyz"] for x in new])
        assert np.isfinite(pos[v]).all() and v[anchor]
    # Apply each real-only rule to the full cohort, including initially passing controls.
    if t == "grind_solid" and o == "mortar":
        new, valid, _ = recover(dict(z))
        if key in updates:
            assert np.array_equal(v, valid) and np.allclose(pos[v], new[v, 3:6])
        pos = new[:, 3:6]
        v = valid
    if t == "shiguan":
        new, _, _ = continuity(z, ref)
        valid = good(new)
        if not valid[0]:
            center, _ = first_anchor(ref, on, z["ts"])
            if center is not None:
                new[0, 3:6] = center
                valid[0] = True
        valid &= valid[0]
        if key in updates:
            assert np.array_equal(v, valid) and np.allclose(pos[v], new[v, 3:6])
        pos = new[:, 3:6]
        v = valid
    assert not on[anchor]
    w = np.zeros(len(ref), bool)
    pw = np.full_like(pos, np.nan)
    conflict = np.zeros(len(ref), bool)
    check = []
    trial = []
    j = None
    if t == "align":
        for lim in (35, 45, 55):
            raw = z["feat"][anchor, : len(z["ids"])]
            index = np.nanargmin(np.linalg.norm(raw[:, 3:6] - pos[anchor], axis=1))
            seed = raw[index]
            assert np.allclose(seed[3:6], pos[anchor])
            ids, xyz, sid = use_wrist(wrist[c, o], seed, z["ts"], on, lim)
            if lim == 45:
                j = sid
                w[ids] = True
                pw[ids] = xyz
                assert not (w & ~on).any()
            trial.append(
                dict(
                    case=c,
                    object=o,
                    max_dist_mm=lim,
                    active=n,
                    wrist_obs=len(ids),
                    eligible_wrist=int(qualifies(len(ids), n)),
                    id=(
                        "/".join(map(str, sorted(set(sid.values()))))
                        if isinstance(sid, dict)
                        else sid
                    ),
                )
            )
        for i in a:
            tcp_row = tcp[c, o, i]
            proj = np.array([tcp_row["proj_u"], tcp_row["proj_v"]])
            xyz = np.array([tcp_row[k] for k in "XYZ"])
            # Flag near-projected, closed fingers with incompatible optical depth.
            # This is not a rule that the object must move with the hand.
            if v[i]:
                f = z["feat"][i, : len(z["ids"])]
                jj = np.nanargmin(np.linalg.norm(f[:, 3:6] - pos[i], axis=1))
                assert np.allclose(f[jj, 3:6], pos[i])
                conflict[i] = (
                    tcp_row["width_mm"] <= 40
                    and np.linalg.norm(proj - f[jj, 1:3]) < 25
                    and abs(xyz[2] - pos[i, 2]) > 0.065
                )

            def mm(x, y):
                return round(1000 * np.linalg.norm(x - y), 3)

            check.append(
                dict(
                    case=c,
                    object=o,
                    i=i,
                    frame=int(z["ix"][i]),
                    old=int(baseline[i]),
                    head=int(v[i]),
                    wrist=int(w[i]),
                    wrist_id=(j[i] if isinstance(j, dict) else j) if w[i] else None,
                    head_flag=int(conflict[i]),
                    both_mm=mm(pos[i], pw[i]) if v[i] and w[i] else None,
                    head_to_tcp_mm=mm(pos[i], xyz) if v[i] else None,
                    wrist_to_tcp_mm=mm(pw[i], xyz) if w[i] else None,
                )
            )
    # Strict requires corroboration if head available. Fused prioritizes measured wrist coordinates.
    dist = np.linalg.norm(pos - pw, axis=1)
    agree = dist <= 0.05
    guard = v & ~conflict
    modes = {
        "old": (baseline, ref[:, 3:6], 0),
        "head": (v, pos, anchor),
        "guard": (guard, pos, anchor),
        "fill": (guard | w, np.where(guard[:, None], pos, pw), anchor),
        "wrist_first": (guard | w, np.where(w[:, None], pw, pos), anchor),
        "strict": (
            (guard | w) & ~(v & w & ~agree),
            np.where(w[:, None], pw, pos),
            anchor,
        ),
    }
    k = len(z["ids"])
    L = (z["feat"].shape[1] - k) // 2
    out = []
    trace = []
    for mode, (ok, r, h) in modes.items():
        use = on & ok
        cnt = int(use.sum())
        eligible = qualifies(cnt, n)
        row = dict(
            task=t,
            case=c,
            object=o,
            truth=labels[t, c],
            mode=mode,
            n=n,
            ref=cnt,
            eligible=int(eligible),
            scored=cnt if eligible else 0,
            anchor=h,
            first=int(ok[parts[0]].sum()),
            start_n=len(parts[0]),
            late=int(ok[parts[2]].sum()),
            late_n=len(parts[2]),
            wrist_frames=int((use & w).sum())
            if mode in ("strict", "wrist_first")
            else None,
        )
        real = r - r[h]
        amplitude = np.linalg.norm(real, axis=1) * 1000
        both = use.copy()
        scores = {}
        for b, engine in enumerate(["V1", "MJ"]):
            x = z["feat"][:, k + b * L + q]
            vis = good(x) & good(x)[h]
            both &= vis
            delta = (x[:, 3:6] - x[h, 3:6]) - real
            err = np.linalg.norm(delta, axis=1) * 1000
            err[~vis] = np.inf
            scores[engine] = err

        def ratio(y):
            return y[use].mean() if cnt else None

        row["common"] = int(both.sum())
        row["frozen"] = ratio(amplitude <= 50)
        row["moving"] = int((use & (amplitude > 50)).sum())
        for engine, e in scores.items():
            row[engine + "_hit20"] = ratio(e <= 20)
            row[engine + "_hit50"] = ratio(e <= 50)
            row[engine + "_common_mm"] = e[both].mean() if both.any() else None
            row[engine + "_common_hit50"] = (
                (e[both] <= 50).mean() if both.any() else None
            )
            row[engine + "_visible"] = ratio(np.isfinite(e))
        if mode == "old":
            w0 = prior[key]
            assert cnt == int(w0["n_ref"]) and int(w0["use50"]) == eligible
            if cnt:
                assert (
                    abs(row["V1_hit50"] - float(w0["V1_hit50"])) < 1.0e-12
                    and abs(row["MJ_hit50"] - float(w0["MuJoCo_hit50"])) < 1.0e-12
                )
        if mode in ("wrist_first", "strict"):
            for i in a:
                xyz = r[i].tolist() if ok[i] else [None] * 3
                trace.append(
                    dict(
                        task=t,
                        case=c,
                        object=o,
                        mode=mode,
                        i=i,
                        frame=int(z["ix"][i]),
                        elapsed_s=round((z["ts"][i] - z["ts"][0]) / 1000, 3),
                        old_valid=int(baseline[i]),
                        head_valid=int(v[i]),
                        source=("wrist" if w[i] else "head") if ok[i] else "missing",
                        x_m=xyz[0],
                        y_m=xyz[1],
                        z_m=xyz[2],
                        eligible=int(eligible),
                        real_mm=amplitude[i] if ok[i] else None,
                        V1_mm=scores["V1"][i]
                        if ok[i] and np.isfinite(scores["V1"][i])
                        else None,
                        MJ_mm=scores["MJ"][i]
                        if ok[i] and np.isfinite(scores["MJ"][i])
                        else None,
                    )
                )
        out.append(row)
    return out, trace, check, trial


def summarize(rows):
    totals = []
    for mode in ["old", "head", "guard", "fill", "wrist_first", "strict"]:
        for t in (*T, "all"):
            subset = [
                r for r in rows if (t == "all" or r["task"] == t) and r["mode"] == mode
            ]
            passed = [r for r in subset if r["eligible"]]
            bycase = defaultdict(list)
            for r in passed:
                bycase[r["task"], r["case"]].append(r)
            row = dict(
                task=t,
                mode=mode,
                episodes=len(bycase),
                success_cases=sum(k[0]["truth"] for k in bycase.values()),
                windows=len(passed),
                active=len(subset),
                **{
                    k: sum(r[k] for r in subset)
                    for k in "n ref scored first start_n late late_n".split()
                },
                common_scored=sum(r["common"] for r in passed),
            )
            for k in ["frozen"] + [
                e + "_" + s
                for e in ("V1", "MJ")
                for s in ("hit20", "hit50", "visible", "common_mm", "common_hit50")
            ]:
                vals = [
                    [float(r[k]) for r in a if r[k] is not None]
                    for a in bycase.values()
                ]
                row[k] = (
                    round(mean(mean(aa) for aa in vals if aa), 6)
                    if t != "all"
                    else None
                )
            totals.append(row)
    save(here / "summary.csv", totals)


if __name__ == "__main__":
    updates = defaultdict(list)
    wrist = defaultdict(list)
    for d in ("grind", "tube", "align"):
        for r in table(here / d / "updates.csv"):
            updates[r["task"], r["case"], r["object"]].append(r)
    prior = {
        (r["task"], r["case"], r["object"]): r
        for r in table(base / "object_windows.csv")
    }
    labels = {
        (r["task"], r["case"]): int(r["truth"]) for r in table(base / "cases.csv")
    }
    tcp = {
        (r["case"], r["object"], int(r["i"])): {
            k: float(r[k]) for k in ["proj_u", "proj_v", "width_mm", "X", "Y", "Z"]
        }
        for r in table(here / "align/tcp.csv")
    }
    for d, side in [("wrist", "right"), ("wrist_left", "left")]:
        for r in table(here / d / "raw.csv"):
            wrist[r["case"], side].append(
                {k: float(v) for k, v in r.items() if k != "case"}
            )
    results = []
    traces = []
    checks = []
    trials = []
    for t, c in labels:
        z = load(t, c)
        for q, o in enumerate(O[t]):
            a, b, d, e = window(t, c, o, q, z)
            results += a
            traces += b
            checks += d
            trials += e
    save(here / "windows.csv", results)
    save(here / "trajectories.csv", traces)
    save(here / "crossview.csv", checks)
    save(here / "wrist_sensitivity.csv", trials)
    summarize(results)

"""Predefined counterexamples on REAL-only FIT; locked paired checks on VAL."""

import numpy as np
from motion import (
    B,
    P,
    D,
    ENG,
    T,
    qualifies,
    table,
    save,
    dist,
    windows,
    summary,
    mean_by_case,
    get_observations,
    measure_sim,
)


def calibration(fit, val):
    errors = []
    for g in fit + val:
        ok = g["valid"]
        if not qualifies(ok.sum(), len(g["ix"])):
            continue
        d = g["delta"]
        ix = np.flatnonzero(ok)
        a = dist(d[ix])
        base = dict(
            split=g["split"], task=g["task"], case=g["case"], object=g["object"]
        )

        def ctrl(label, value):
            if len(value) < 5:
                return
            errors.append(
                dict(
                    **base,
                    trial=label,
                    frames=len(value),
                    ade=np.mean(value),
                    **{
                        "hit" + str(k): np.mean(value <= k)
                        for k in (5, 10, 20, 30, 40, 50, 75, 100)
                    },
                )
            )

        for label, fraction in [
            ("exact", 0),
            ("scale75", 0.25),
            ("half", 0.5),
            ("frozen", 1),
            ("reverse", 2),
        ]:
            ctrl(label, a * fraction)
        for shift in [1, 2, 5]:
            # Compare only actually measured pairs on the 5Hz exposure grid.
            i = ix[(ix >= shift) & ok[ix - shift]]
            ctrl("lag_" + str(shift), dist(d[i] - d[i - shift]))
            ctrl("frozen_lag_" + str(shift), dist(d[i]))
    fields = list(errors[0])[6:]
    save(D / "controls.csv", summary(errors, ["split", "task", "trial"], fields))
    save(D / "controls_per_object.csv", errors)
    # A near-zero motion trajectory cannot expose a broken dynamics model.
    bins = []
    for k, rs in windows(
        ["split", "task"], [r for r in errors if r["trial"] == "frozen"]
    ).items():
        bins.append(
            dict(
                split=k[0],
                task=k[1],
                windows=len(rs),
                **{
                    "frozen_ade_below_" + str(u): sum(x["ade"] < u for x in rs)
                    for u in (10, 20, 50)
                },
            )
        )
    save(D / "control_extent.csv", bins)


def audit_physics(val):
    metrics = []
    counter = []
    support = []
    frame = []
    for g in val:
        ok = g["valid"]
        cm = g["common"]
        ix = g["ix"]
        if not qualifies(ok.sum(), len(ix)):
            continue
        b = dict(task=g["task"], case=g["case"], object=g["object"])
        assert cm.any()
        for j in ix:
            frame.append(
                dict(
                    **b,
                    i=j,
                    frame=g["z"]["ix"][j],
                    real_valid=int(ok[j]),
                    common=int(cm[j]),
                )
            )
        for e in ENG:
            a = g[e]
            error = a["err"][cm]
            p = a["proxy"][cm]
            x = dict(
                **b,
                engine=e,
                frames=len(error),
                ade=error.mean(),
                frozen=dist(g["delta"][cm]).mean(),
                body_common=a["body_err"][cm].mean(),
                body_full=a["body_err"][ok].mean(),
                proxy=p.mean(),
                real_ref=ok.sum(),
                sim_visible=np.mean(a["visible"][ok]),
            )
            for m in (10, 15, 20, 25, 30, 40, 50, 60, 75, 100):
                x["hit" + str(m)] = np.mean(a["err"][ok] <= m)
                x["common" + str(m)] = np.mean(error <= m)
            metrics.append(x)
            for j, y in zip(ix, frame[-len(ix) :]):
                for f in ["err", "body_err", "proxy", "origin", "turn"]:
                    y[e + "_" + f] = round(a[f][j], 6) if np.isfinite(a[f][j]) else ""
                y[e + "_valid"] = int(a["visible"][j])
            # Hide tail errors or easiest frames on purpose. A ranking must state which times were compared.
            for cut in (0, 0.1, 0.2):
                loc = np.where(cm)[0]
                n = int(np.floor(len(loc) * cut))
                for drop in ["largest", "smallest"]:
                    idx = np.argsort(error)
                    use = loc[idx[: len(loc) - n] if drop == "largest" else idx[n:]]
                    counter.append(
                        dict(
                            **b,
                            hide_by=e,
                            tail=drop,
                            rate=cut,
                            frames=len(use),
                            V1=float(np.mean(g["V1"]["err"][use])),
                            MJ=float(np.mean(g["MJ"]["err"][use])),
                        )
                    )
    save(D / "object_frames.csv", frame)
    save(D / "object_scores.csv", metrics)
    fields = [k for k in list(metrics[0])[5:] if k != "real_ref"]
    results = summary(metrics, ["task", "engine"], fields)
    save(D / "motion_scores.csv", results)
    save(
        D / "adversarial_dropout.csv",
        summary(counter, ["hide_by", "tail", "rate", "task"], ["V1", "MJ"]),
    )
    prior = {r["task"]: r for r in table(P / "summary.csv") if r["mode"] == "strict"}
    for r in results:
        orig = prior[r["task"]]
        e = r["engine"]
        assert int(orig["common_scored"]) == r["frames"]
        for k, k0 in [
            ("ade", "common_mm"),
            ("hit20", "hit20"),
            ("hit50", "hit50"),
            ("sim_visible", "visible"),
        ]:
            assert abs(r[k] - float(orig[e + "_" + k0])) < 1.1e-6
    for k, rr in windows(["task", "object"], [r for r in frame if r["common"]]).items():
        for e in ENG:
            d = np.array([r[e + "_proxy"] for r in rr])
            support.append(
                dict(
                    task=k[0],
                    object=k[1],
                    engine=e,
                    frames=len(rr),
                    median=np.median(d),
                    p90=np.quantile(d, 0.9),
                    greater20=np.mean(d > 20),
                    greater50=np.mean(d > 50),
                )
            )
    save(D / "proxy_check.csv", support)
    ranks = []
    # Within task paired differences. Separate missingness from motion.
    for task in T:
        by_engine = [None, None]
        for j, e in enumerate(ENG):
            sub = [r for r in metrics if r["task"] == task and r["engine"] == e]
            by_engine[j] = mean_by_case(sub, fields)
        diff = by_engine[0] - by_engine[1]
        for i, key in enumerate(fields):
            if not (key.startswith("hit") or key.startswith("common")):
                continue
            a, b = -diff[:, 0], diff[:, i]
            ranks.append(
                dict(
                    task=task,
                    metric=key,
                    episodes=len(a),
                    ties=int(np.sum(abs(b) < 1e-8)),
                    sign_disagreement=int(np.sum(a * b < -1e-8)),
                    correlation_improvement=np.corrcoef(a, b)[0, 1],
                    v1=by_engine[0][:, i].mean(),
                    mj=by_engine[1][:, i].mean(),
                )
            )
    save(D / "thresholds.csv", ranks)
    return metrics


def sweep(val):
    rng = np.random.default_rng(20261213)
    labels = {(r["task"], r["case"]): int(r["truth"]) for r in table(B / "cases.csv")}
    gate = {(r["task"], r["case"]) for r in table(B / "cases.csv") if r["gate"] == "0"}
    width = dict(np.load(D / "grip.npz"))
    for g in val:
        w = width[g["task"] + "_" + g["case"]]
        side = g["q"] if g["task"] == "align" else 1 - g["q"]
        g["grip"] = w.min(1) if g["task"] == "shiguan" else w[:, side]
        assert np.array_equal(np.flatnonzero(g["grip"] < 0.075), g["ix"])
    scans = []
    cases = []

    def run(t, mode, grip=75, minimum=5, rate=50, late=0, common=0, mask="all"):
        sub = []
        for g in val:
            if g["task"] != t:
                continue
            k = t, g["case"]
            if (mask == "pass" and k in gate) or (
                mask in ("0", "1") and labels[k] != int(mask)
            ):
                continue
            ix = np.flatnonzero(g["grip"] < (grip / 1000))
            if not len(ix):
                continue
            tail = np.array_split(ix, 3)[-1]
            ok = ix[g["valid"][ix]]
            if len(ok) < minimum or len(ok) * 100 < len(ix) * rate:
                continue
            if len(tail) and g["valid"][tail].sum() * 100 < len(tail) * late:
                continue
            cm = ix[g["common"][ix]]
            if not len(cm) or len(cm) * 100 < len(ix) * common:
                continue
            vals = dict(
                task=t,
                case=k[1],
                object=g["object"],
                ref=len(ok),
                frames=len(cm),
                late_ref=g["valid"][tail].sum(),
                late_n=len(tail),
            )
            for e in ENG:
                vals[e] = np.mean(g[e]["err"][cm])
            sub.append(vals)
        if not sub:
            return
        x = mean_by_case(sub, ENG)
        n = len(x)
        d = x[:, 0] - x[:, 1]
        row = dict(
            task=t,
            mode=mode,
            grip=grip,
            min_frames=minimum,
            ref_pct=rate,
            late_pct=late,
            common_pct=common,
            mask=mask,
            cases=n,
            objects=len(sub),
            ref=sum(r["ref"] for r in sub),
            frames=sum(r["frames"] for r in sub),
            V1=x[:, 0].mean(),
            MJ=x[:, 1].mean(),
            diff=d.mean(),
            lo="",
            hi="",
            omit_one_min="",
            omit_one_max="",
        )
        if mode != "grid":
            ci = np.quantile(
                d[rng.integers(n, size=(20000, n))].mean(1), [0.025, 0.975]
            )
            loo = (d.sum() - d) / (n - 1)
            row.update(
                lo=ci[0], hi=ci[1], omit_one_min=loo.min(), omit_one_max=loo.max()
            )
        if mode == "main":
            cases.extend(sub)
        scans.append(row)

    for t in T:
        run(t, "main")
        for coverage in (30, 40, 50, 60, 70, 80):
            for min_obs in (3, 5, 10):
                for g in (50, 60, 65, 70, 75):
                    for min_late in (0, 50):
                        run(t, "grid", g, min_obs, coverage, min_late)
        for g in (50, 60, 65, 70):
            run(t, "gripper", grip=g)
        for late in (25, 50, 75):
            run(t, "late", late=late)
        for com in (30, 50, 70):
            run(t, "common", common=com)
        for m in ["0", "1", "pass"]:
            run(t, "subgroup", mask=m)
    save(D / "sensitivity.csv", scans)
    save(D / "paired_primary.csv", cases)
    save(D / "sensitivity_main.csv", [r for r in scans if r["mode"] != "grid"])
    bounds = []
    for t in T:
        for tag in ["all", "retain90"]:
            g = [
                r
                for r in scans
                if r["task"] == t
                and r["mode"] == "grid"
                and (tag == "all" or r["cases"] >= 18)
            ]
            bounds.append(
                dict(
                    task=t,
                    scope=tag,
                    n=len(g),
                    min_diff=min(r["diff"] for r in g),
                    max_diff=max(r["diff"] for r in g),
                    min_cases=min(r["cases"] for r in g),
                    min_objects=min(r["objects"] for r in g),
                    min_frames=min(r["frames"] for r in g),
                    positive=sum(r["diff"] > 0 for r in g),
                )
            )
    save(D / "grid_range.csv", bounds)


def run():
    fit, val = get_observations()
    for g in val:
        measure_sim(g)
    calibration(fit, val)
    audit_physics(val)
    sweep(val)
    print("Reconciled 60 paired replays and 90 FIT controls")


if __name__ == "__main__":
    run()

"""Stress the frozen 5 Hz ARX2 visible-surface motion evaluator. Read-only on v1."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from statistics import mean
import sys

import numpy as np

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
SRC = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else OUT.parents[1] / "framework_20261212"
)
spec = importlib.util.spec_from_file_location("v1evaluate", SRC / "evaluate.py")
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
V = v1.V
TAU = 50


def read(name):
    with (SRC / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def macro(rows, key):
    # Equal object weights within a rollout, then equal rollout weights within task
    subset = [r for r in rows if r[key] is not None]
    return (
        mean(
            mean(r[key] for r in subset if r["case"] == c)
            for c in sorted(set(r["case"] for r in subset))
        )
        if subset
        else None
    )


def avg(x):
    return float(x.mean()) if len(x) else None


def cardinality(s):
    return len(set(x["case"] for x in s))


def collect():
    labels = {(r["task"], r["case"]): int(r["truth"]) for r in read("cases")}
    source = {(w["task"], w["case"], w["object"]): w for w in read("object_windows")}
    outputs = []
    support = []
    cuts = []
    phases = []
    for task in v1.T:
        for p in sorted((SRC / "samples" / task).glob("*.npz")):
            with np.load(p, allow_pickle=False) as f:
                z = dict(f)
            k = len(z["ids"])
            L = (z["feat"].shape[1] - k) // 2
            c = p.stem
            for q, obj in enumerate(v1.O[task]):
                prior = source[task, c, obj]
                info = dict(task=task, case=c, object=obj, success=labels[task, c])
                a = z["active"]
                active = (
                    a.any(axis=1)
                    if task == "shiguan"
                    else a[:, 1 - q if task == "grind_solid" else q]
                )
                r = v1.track(task, q, z)
                valid = v1.good(r)
                reference = active & valid & valid[0]
                n = int(active.sum())
                u = int(reference.sum())
                included = u >= 5 and 2 * u >= n
                assert (n, u, int(included)) == tuple(
                    int(prior[x]) for x in ("n_active", "n_ref", "use50")
                )
                support.append(dict(**info, n_active=n, n_ref=u, n_scored=u * included))
                for k_third, ix in enumerate(np.array_split(np.flatnonzero(active), 3)):
                    if len(ix):
                        phases.append(
                            dict(
                                **info,
                                third=k_third + 1,
                                eligible=int(included),
                                active=len(ix),
                                valid=int(reference[ix].sum()),
                            )
                        )
                if not included:
                    continue
                d = (r[reference, 3:6] - r[0, 3:6]) * 1000
                scale = np.linalg.norm(d, axis=1)
                dev = {}
                shuffled = {}
                visible = {}
                for j, v in enumerate(V):
                    x = z["feat"][:, k + j * L + q]
                    pred = (x[reference, 3:6] - x[0, 3:6]) * 1000
                    ok = v1.good(x)
                    visible[v] = ok[reference] & ok[0]
                    err = np.linalg.norm(d[:, None, :] - pred[None, :, :], axis=2)
                    err[:, ~visible[v]] = np.inf
                    dev[v] = np.diag(err)
                    shuffled[v] = (err <= TAU).mean(axis=1)
                    assert np.isclose(
                        np.mean(dev[v] <= TAU), float(prior[v + "_hit50"])
                    )
                both = visible[V[0]] & visible[V[1]]
                for delta in (20, 30, 50, 75, "0-50"):

                    def score(err):
                        if delta == "0-50":
                            return avg(np.maximum(0.0, 1.0 - err / 50))
                        return avg(err <= delta)

                    cuts.append(
                        dict(
                            **info,
                            delta=delta,
                            static=score(scale),
                            half_amplitude=score(scale * 0.5),
                            **{v: score(dev[v]) for v in V},
                            **{v + "_common": score(dev[v][both]) for v in V},
                        )
                    )
                groups = {
                    "all": np.ones(len(d), bool),
                    "0-20": scale <= 20,
                    "20-50": (scale > 20) & (scale <= 50),
                    "gt50": scale > 50,
                }
                for band, mask in groups.items():
                    if band != "all" and mask.sum() < 5:
                        continue
                    row = dict(
                        **info,
                        band=band,
                        ref_count=int(mask.sum()),
                        common_count=int((mask & both).sum()),
                        static=avg(scale[mask] <= TAU),
                        half_amplitude=avg(scale[mask] * 0.5 <= TAU),
                    )
                    for v in V:
                        hit = dev[v][mask] <= TAU
                        row[v + "_hit"] = avg(hit)
                        row[v + "_visible"] = avg(visible[v][mask])
                        row[v + "_permuted"] = avg(shuffled[v][mask])
                        row[v + "_gain"] = avg(hit.astype("f8") - shuffled[v][mask])
                        row[v + "_common_hit"] = avg(dev[v][mask & both] <= TAU)
                    outputs.append(row)
    return support, outputs, cuts, phases


def main():
    support, outputs, cuts, phases = collect()
    phase_summary = []
    for task in v1.T:
        for obj in v1.O[task]:
            for third in (1, 2, 3):
                rs = [
                    r
                    for r in phases
                    if r["task"] == task and r["object"] == obj and r["third"] == third
                ]
                eligible = [r for r in rs if r["eligible"]]
                n = sum(r["active"] for r in rs)
                m = sum(r["valid"] for r in rs)
                u = sum(r["active"] for r in eligible)
                k = sum(r["valid"] for r in eligible)
                phase_summary.append(
                    dict(
                        task=task,
                        object=obj,
                        third=third,
                        active_windows=len(rs),
                        active_frames=n,
                        valid_frames=m,
                        valid_fraction=m / n,
                        scored_windows=len(eligible),
                        active_in_scored=u,
                        valid_in_scored=k,
                        valid_fraction_in_scored=k / u,
                        fraction_of_all_scored=k / n,
                    )
                )
    assert sum(r["active_frames"] for r in phase_summary) == 6254
    assert sum(r["valid_frames"] for r in phase_summary) == 4014
    assert sum(r["valid_in_scored"] for r in phase_summary) == 3735
    save("phase_coverage", phase_summary)
    save("phase_by_window", phases)
    cut_summary = []
    for task in v1.T:
        for delta in (20, 30, 50, 75, "0-50"):
            rs = [r for r in cuts if r["task"] == task and r["delta"] == delta]
            cut_summary.append(
                dict(
                    task=task,
                    delta=delta,
                    episodes=cardinality(rs),
                    windows=len(rs),
                    **{
                        k: macro(rs, k)
                        for k in (
                            "static",
                            "half_amplitude",
                            *V,
                            "V1_common",
                            "MuJoCo_common",
                        )
                    },
                )
            )
    save("thresholds", cut_summary)
    assert len(outputs) > 59 and len(support) == 100
    save("band_windows", outputs)
    cov = []
    bands = []
    vals = list(outputs[0])[7:]
    for t in (*v1.T, "all"):
        for split in ("all", "success", "failure"):
            rs = [
                r
                for r in support
                if (r["task"] == t or t == "all")
                and (split == "all" or r["success"] == (split == "success"))
            ]
            scored = [r for r in rs if r["n_scored"] > 0]
            cov.append(
                dict(
                    task=t,
                    real=split,
                    cases=len(set((r["task"], r["case"]) for r in rs)),
                    scored_cases=len(set((r["task"], r["case"]) for r in scored)),
                    slots=len(rs),
                    active=sum(r["n_active"] > 0 for r in rs),
                    scored=len(scored),
                    frames_active=sum(r["n_active"] for r in rs),
                    frames_ref=sum(r["n_ref"] for r in rs),
                    frames_scored=sum(r["n_scored"] for r in rs),
                )
            )
            if t == "all":
                continue
            for group in ("all", "0-20", "20-50", "gt50"):
                rows = [
                    r
                    for r in outputs
                    if r["task"] == t
                    and r["band"] == group
                    and (split == "all" or r["success"] == (split == "success"))
                ]
                if not rows:
                    continue
                bands.append(
                    dict(
                        task=t,
                        real=split,
                        band=group,
                        windows=len(rows),
                        episodes=cardinality(rows),
                        frames=sum(r["ref_count"] for r in rows),
                        common=sum(r["common_count"] for r in rows),
                        **{k: macro(rows, k) for k in vals},
                    )
                )
    save("eligibility", cov)
    save("bands", bands)
    scores = read("scorecard")
    for t in v1.T:
        (row,) = [
            r for r in bands if r["task"] == t and r["real"] == r["band"] == "all"
        ]
        for v in V:
            (s,) = [r for r in scores if r["task"] == t and r["version"] == v]
            assert abs(float(s["object_hit50"]) - row[v + "_hit"]) < 5.01e-6
    assert sum(r["n_scored"] for r in support) == 3735

    def pct(x):
        return " - " if x is None else f"{x * 100:5.1f}"

    print(
        "task split band n_ep n_win n_frame zero half V1 MJ V1_perm MJ_perm V1_common MJ_common"
    )
    for r in bands:
        if r["real"] == "all" or r["band"] == "all":
            print(
                r["task"],
                r["real"],
                r["band"],
                r["episodes"],
                r["windows"],
                r["frames"],
                *(
                    pct(r[k])
                    for k in (
                        "static",
                        "half_amplitude",
                        "V1_hit",
                        "MuJoCo_hit",
                        "V1_permuted",
                        "MuJoCo_permuted",
                        "V1_common_hit",
                        "MuJoCo_common_hit",
                    )
                ),
            )


if __name__ == "__main__":
    main()

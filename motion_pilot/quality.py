"""Audit changes including controls. Uses only exported tables."""

from pathlib import Path
from collections import defaultdict
from statistics import mean, median
import csv, os

root = Path(os.getenv("PILOT", Path(__file__).parent))


def read(p):
    with (root / p).open(newline="") as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with (root / p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def prepare():
    win = read("windows.csv")
    s = read("summary.csv")
    tr = read("trajectories.csv")
    assert len(win) == 6 * 91 and len(tr) == 2 * 6254
    obs = defaultdict(list)
    rows = []
    for r in tr:
        obs[r["mode"], r["task"], r["case"], r["object"]].append(r)
    scores = []
    per_task = defaultdict(list)
    for r in win:
        if r["mode"] not in ("strict", "wrist_first"):
            continue
        k = r["mode"], r["task"], r["case"], r["object"]
        a = obs[k]
        keep = [u for u in a if u["source"] != "missing"]
        assert len(a) == int(r["n"]) and len(keep) == int(r["ref"])
        assert int(r["eligible"]) == (len(keep) >= 5 and len(keep) * 2 >= len(a))
        for v in ("V1", "MJ"):
            for tol in (20, 50):
                if keep:
                    assert (
                        abs(
                            mean(float(u[v + "_mm"] or "inf") <= tol for u in keep)
                            - float(r[v + "_hit" + str(tol)])
                        )
                        < 1.0e-9
                    )
        assert all(float(u["real_mm"]) >= 0 for u in keep)
        if r["mode"] != "strict" or not int(r["eligible"]):
            continue
        for phase in ("all", "near", "far"):
            z = [
                u
                for u in keep
                if phase == "all" or ((float(u["real_mm"]) > 50) == (phase == "far"))
            ]
            if not z:
                continue
            for tol in (20, 50):
                row = dict(
                    task=k[1],
                    case=k[2],
                    obj=k[3],
                    band=phase,
                    tau=tol,
                    n=len(z),
                    frozen=mean(float(u["real_mm"]) <= tol for u in z),
                    half=mean(float(u["real_mm"]) * 0.5 <= tol for u in z),
                )
                for v in ("V1", "MJ"):
                    row[v] = mean(float(u[v + "_mm"] or "inf") <= tol for u in z)
                per_task[k[1], phase, tol].append(row)
    for (t, b, tau), entries in per_task.items():
        x = defaultdict(list)
        for r in entries:
            x[r["case"]].append(r)
        scores.append(
            dict(
                task=t,
                band=b,
                tau_mm=tau,
                episodes=len(x),
                windows=len(entries),
                frames=sum(r["n"] for r in entries),
                **{
                    k: round(mean(mean(r[k] for r in z) for z in x.values()), 6)
                    for k in ("frozen", "half", "V1", "MJ")
                },
            )
        )
    save("motion_stress.csv", scores)
    for mode in ("old", "head", "guard", "fill", "wrist_first", "strict"):
        for task in ("shiguan", "grind_solid", "align", "all"):
            group = [r for r in win if r["mode"] == mode and task in ("all", r["task"])]
            for split in ["all", "1", "0"]:
                rr = [r for r in group if split in ("all", r["truth"])]
                for threshold in (50, 60, 70):
                    qualified = [
                        r
                        for r in rr
                        if int(r["ref"]) >= 5
                        and 100 * int(r["ref"]) >= threshold * int(r["n"])
                    ]
                    vals = dict(
                        task=task,
                        mode=mode,
                        truth=split,
                        threshold=threshold,
                        windows=len(qualified),
                        active=len(rr),
                        episodes=len({(r["task"], r["case"]) for r in qualified}),
                        scored=sum(int(r["ref"]) for r in qualified),
                        frames=sum(int(r["n"]) for r in rr),
                        late=sum(int(r["late"]) for r in rr),
                        late_n=sum(int(r["late_n"]) for r in rr),
                        late_half=sum(
                            int(r["late"]) * 2 >= int(r["late_n"]) for r in qualified
                        ),
                        late_none=sum(int(r["late"]) == 0 for r in qualified),
                    )
                    rows.append(vals)
                    if split == "all" and threshold == 50:
                        (q,) = [x for x in s if (x["task"], x["mode"]) == (task, mode)]
                        for k in (
                            "windows",
                            "active",
                            "episodes",
                            "scored",
                            "late",
                            "late_n",
                        ):
                            assert vals[k] == int(q[k])
    save("coverage.csv", rows)
    co = []
    for t in ("shiguan", "grind_solid", "align"):
        for group in ["all", "common", "new", "omit_P063", "omit_P063_P090"]:
            if t != "shiguan" and group.startswith("omit"):
                continue
            filt = lambda mode: {
                (a["case"], a["object"])
                for a in win
                if a["task"] == t and a["mode"] == mode and int(a["eligible"])
            }
            for mode in ["old", "strict"]:
                K = filt(mode)
                if group == "common":
                    K = filt("old") & filt("strict")
                if group == "new":
                    K = K - filt("old")
                if group.startswith("omit"):
                    K = {k for k in K if k[0] not in group}
                if not K:
                    continue
                d = defaultdict(list)
                for r in win:
                    if (
                        r["task"] == t
                        and r["mode"] == mode
                        and (r["case"], r["object"]) in K
                    ):
                        d[r["case"]].append(r)
                metrics = {}
                for name in [
                    "frozen",
                    "V1_hit20",
                    "MJ_hit20",
                    "V1_hit50",
                    "MJ_hit50",
                    "V1_common_mm",
                    "MJ_common_mm",
                ]:
                    metrics[name] = round(
                        mean(mean(float(x[name]) for x in val) for val in d.values()), 5
                    )
                co.append(
                    dict(
                        task=t,
                        group=group,
                        mode=mode,
                        n=len(d),
                        windows=len(K),
                        **metrics,
                    )
                )
    save("paired_support.csv", co)
    # Compare each retained wrist point with simultaneous, independently segmented head measurements.
    views = read("crossview.csv")
    raw = {}
    for arm, d in [("left", "wrist_left"), ("right", "wrist")]:
        for r in read(d + "/raw.csv"):
            raw[r["case"], arm, r["i"], r["id"]] = r
    links = []
    for r in views:
        if not int(r["wrist"]):
            continue
        u = raw[r["case"], r["object"], r["i"], r["wrist_id"]]
        assert (
            abs(float(u["delta_ms"])) <= 20
            and float(u["mad"]) < 10
            and float(u["dist_mm"]) < 45
        )
        links.append((r, u))
    assert len(views) == 1702
    for rec in obs.values():
        for a in rec:
            if a["source"] != "wrist":
                continue
            u = next(
                u
                for r, u in links
                if (r["case"], r["object"], r["i"]) == (a["case"], a["object"], a["i"])
            )
            assert all(abs(float(u[k]) - float(a[k + "_m"])) < 1.0e-9 for k in "xyz")
    for arm in ("left", "right"):
        both = [
            float(r["both_mm"]) for r, u in links if r["object"] == arm and r["both_mm"]
        ]
        print(
            arm,
            "overlap",
            len(both),
            "median",
            round(median(both), 2),
            "over 50 mm",
            sum(v > 50 for v in both),
        )
    assert sum(int(x["scored"]) for x in win if x["mode"] == "strict") == 5247
    print("PASS. 91 active windows, 6254 object observations, all variants reconciled.")


if __name__ == "__main__":
    prepare()

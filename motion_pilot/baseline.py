"""Non-overlapping accounting at each stage of the original 5 Hz eligibility rules."""

import os, sys, csv
from pathlib import Path
import numpy as np
from collections import Counter

here = Path(os.getenv("PILOT", Path(__file__).parent)).resolve()
base = Path(os.getenv("B", here.parent / "framework_20261212")).resolve()
sys.path.insert(0, str(base))
from evaluate import T, O, track, good


def table(p):
    with Path(p).open(newline="") as h:
        return list(csv.DictReader(h))


def save(p, rs):
    with Path(p).open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rs[0].keys())
        w.writeheader()
        w.writerows(rs)


def load(t, c):
    with np.load(base / "samples" / t / (c + ".npz")) as f:
        return dict(f)


def active(t, q, z):
    return (
        z["active"].any(1) if t == T[0] else z["active"][:, 1 - q if t == T[1] else q]
    )


def flags(x):
    a = x[:, 0]
    conditions = [
        ~np.isfinite(a) | (a == 0),
        (a < max(35, 0.15 * a[0])) | (a >= 6 * a[0]),
        (x[:, 10] < 0.4 * a) | ~np.isfinite(x[:, 1:7]).all(1),
        (x[:, 5] <= 0.15) | (x[:, 5] >= 0.9),
        x[:, 6] >= 0.04,
    ]
    out = np.select(
        conditions, ["missing", "area", "depth", "range", "mad"], default="ok"
    )
    assert np.array_equal(out == "ok", good(x))
    return out


def qualifies(n, d):
    return bool(n >= 5 and n * 2 >= d)


def audit():
    summary = []
    old = table(base / "object_windows.csv")
    real = {(r["task"], r["case"]): int(r["truth"]) for r in table(base / "cases.csv")}
    for w in old:
        t, c, obj = w["task"], w["case"], w["object"]
        q = O[t].index(obj)
        z = load(t, c)
        x = track(t, q, z)
        on = active(t, q, z)
        a = flags(x)
        n = int(on.sum())
        n1 = Counter(a[on])
        raw = n1["ok"]
        ok = raw if a[0] == "ok" else 0
        lost_init = raw - ok
        fail = not qualifies(ok, n)
        assert (
            ok == int(w["n_ref"])
            and int(w["n_active"]) == n
            and int(w["use50"]) == 1 - fail
        )
        reason = (
            "inactive"
            if not n
            else "pass"
            if not fail
            else "initial_" + a[0]
            if a[0] != "ok"
            else max(("missing", "area", "depth", "range", "mad"), key=lambda k: n1[k])
        )
        summary.append(
            dict(
                task=t,
                case=c,
                object=obj,
                truth=real[t, c],
                active=n,
                init=a[0],
                init_mad_mm=round(x[0, 6] * 1000, 3),
                **{
                    "loss_" + k: n1[k]
                    for k in ("missing", "area", "depth", "range", "mad")
                },
                loss_init=lost_init,
                valid=ok,
                loss_window=ok if fail else 0,
                scored=0 if fail else ok,
                passed=int(not fail),
                reason=reason,
            )
        )
    save(here / "baseline.csv", summary)
    groups = []
    for t in (*T, "all"):
        rr = [r for r in summary if t in ("all", r["task"])]
        keys = "active loss_missing loss_area loss_depth loss_range loss_mad loss_init valid loss_window scored passed".split()
        d = {k: sum(r[k] for r in rr) for k in keys}
        assert d["valid"] + sum(d[k] for k in keys[1:7]) == d["active"]
        groups.append(dict(task=t, **d))
        print(t, d, Counter(r["reason"] for r in rr))
    save(here / "baseline_by_task.csv", groups)


if __name__ == "__main__":
    audit()

"""Resample whole paired episodes. Keep held outcomes separate from tracking decisions."""

from collections import defaultdict

import numpy as np

from baseline import here, save, table


def run():
    rows = table(here / "windows.csv")
    sums = {(r["task"], r["mode"]): r for r in table(here / "summary.csv")}
    rng = np.random.default_rng(20261212)
    out = []
    for t in ("shiguan", "grind_solid", "align"):
        for variant in (
            "old",
            "strict",
            "strict_late",
            "strict_common",
            "fill",
            "wrist_first",
        ):
            mode = "strict" if variant.startswith("strict_") else variant
            ref = sums[t, mode]
            for metric in ("hit20", "hit50", "common_mm", "common_hit50"):
                by_case = defaultdict(list)
                for r in rows:
                    if r["task"] != t or r["mode"] != mode or not int(r["eligible"]):
                        continue
                    if variant == "strict_late" and 2 * int(r["late"]) < int(
                        r["late_n"]
                    ):
                        continue
                    if variant == "strict_common" and not any(
                        p["mode"] == "old"
                        and p["task"] == t
                        and p["case"] == r["case"]
                        and p["object"] == r["object"]
                        and int(p["eligible"])
                        for p in rows
                    ):
                        continue
                    a, b = (r[j + "_" + metric] for j in ("V1", "MJ"))
                    if a and b:
                        by_case[r["case"]].append((float(a), float(b)))
                x = np.array([np.mean(a, axis=0) for a in by_case.values()])
                if variant == mode:
                    target = [float(ref[j + "_" + metric]) for j in ("V1", "MJ")]
                    np.testing.assert_allclose(x.mean(0), target, atol=1e-6)
                n = len(x)
                d = x[:, 0] - x[:, 1]
                samples = d[rng.integers(n, size=(20000, n))].mean(1)
                lo, hi = np.quantile(samples, [0.025, 0.975])
                out.append(
                    dict(
                        task=t,
                        mode=variant,
                        metric=metric,
                        episodes=n,
                        windows=sum(map(len, by_case.values())),
                        V1=round(x[:, 0].mean(), 6),
                        MJ=round(x[:, 1].mean(), 6),
                        V1_minus_MJ=round(d.mean(), 6),
                        low=round(lo, 6),
                        high=round(hi, 6),
                    )
                )
    save(here / "paired.csv", out)


if __name__ == "__main__":
    run()

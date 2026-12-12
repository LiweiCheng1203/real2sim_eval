"""Recompute the diagnostic tables from the three bundled CSV files, using only NumPy."""

from pathlib import Path
import csv
import itertools
import numpy as np

ROOT = Path(__file__).resolve().parent
T = ("shiguan", "grind_solid", "align")
V = ("v1", "mujoco")


def read(p):
    with (ROOT / p).open() as f:
        return list(csv.DictReader(f))


def save(p, data):
    with (ROOT / p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        for r in data:
            w.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (np.floating, float)) else v
                    for k, v in r.items()
                }
            )


def calc_gate():
    g = read("gate_cases.csv")
    assert len(g) == 120
    rows = []
    for version in V:
        q = [r for r in g if r["engine"] == version]
        x, y, z = [
            np.array([float(r[k]) for r in q])
            for k in (
                "position_mm_max",
                "functional_angle_deg_max",
                "penetration_mm_max",
            )
        ]
        ok = np.array([int(r["inventory_pass"]) for r in q], bool)
        base = np.array([int(r["gate_pass"]) for r in q], bool)
        assert np.array_equal(ok & (x < 10) & (y < 5) & (z <= 1), base)
        for d, a, p in itertools.product(
            (2, 3, 4, 5, 7.5, 10, 12.5, 15),
            (2, 3, 3.5, 4, 5, 6, 7, 8, 10, 15),
            (0.25, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 1, 1.25, 1.5),
        ):
            passed = ok & (x < d) & (y < a) & (z <= p)
            rows.append(
                dict(
                    version=version,
                    drift_lt_mm=d,
                    angle_lt_deg=a,
                    penetration_le_mm=p,
                    passed=passed.sum(),
                    changed_from_reference=(passed != base).sum(),
                    drift_fail=(x >= d).sum(),
                    angle_fail=(y >= a).sum(),
                    penetration_fail=(z > p).sum(),
                    **{
                        t: sum(s for r, s in zip(q, passed) if r["task"] == t)
                        for t in T
                    },
                )
            )
    assert len(rows) == 1920
    stable = {
        (q["drift_lt_mm"], q["angle_lt_deg"], q["penetration_le_mm"])
        for q in rows
        if q["drift_lt_mm"] >= 5
        and 4 <= q["angle_lt_deg"] <= 7
        and q["penetration_le_mm"] >= 0.95
    }
    assert len(stable) == 80
    assert all(
        r["changed_from_reference"] == 0
        for r in rows
        if (r["drift_lt_mm"], r["angle_lt_deg"], r["penetration_le_mm"]) in stable
    )
    save("gate_grid.csv", rows)
    cases = read("mj_align_3s.csv")
    times = [
        "rot_100ms_deg",
        "rot_250ms_deg",
        "rot_1250ms_deg",
        "rot_3s_deg",
        "rot_peak_deg",
    ]
    out = []
    for field, deg in itertools.product(times, [3, 4, 5, 6, 7, 8, 10]):
        failed = sorted(set(c["case"] for c in cases if float(c[field]) >= deg))
        out.append(
            dict(
                check=field,
                angle_lt_deg=deg,
                failed=len(failed),
                cases="|".join(failed),
            )
        )
    save("hold.csv", out)


def rank(a):
    return np.array(
        [np.count_nonzero(a < v) + 0.5 * np.count_nonzero(a == v) for v in a]
    )


def calc_vision():
    pr = read("probe.csv")
    assert len(pr) == 1680
    rng = np.random.default_rng(13)
    rows = []
    delta = []
    counts = []
    grid = []
    for t in (*T, "all"):
        group = [r for r in pr if t == "all" or r["task"] == t]
        x = {}
        tau = [int(k[1:]) for k in pr[0] if k.startswith("f")]
        for kind in sorted(set(r["kind"] for r in group)):
            q = sorted(
                (r for r in group if r["kind"] == kind),
                key=lambda r: (r["task"], r["case"]),
            )
            n = len(q)
            assert n == (60 if t == "all" else 20)
            assert len({(r["task"], r["case"]) for r in q}) == n
            x[kind] = {
                k: np.array([float(r[k]) for r in q]) for k in list(q[0])[3:] if q[0][k]
            }
            rows.append(
                dict(
                    task=t, kind=kind, n=n, **{k: v.mean() for k, v in x[kind].items()}
                )
            )
        for mm in tau:
            k = "f" + str(mm)
            grid.append(
                dict(
                    task=t,
                    tau_mm=mm,
                    **{j: v[k].mean() for j, v in x.items() if k in v and "_" not in j},
                    repeat_p05=np.quantile(x["repeat"][k], 0.05),
                    saturation_n_ge95=sum(np.count_nonzero(x[v][k] >= 0.95) for v in V),
                    total=2 * n,
                )
            )
        a = x["v1"]["ssim"] - x["mujoco"]["ssim"]
        b = x["mujoco"]["rgb_mae"] - x["v1"]["rgb_mae"]
        counts.append(
            dict(
                task=t,
                n=n,
                ssim_prefers_v1=(a > 0).sum(),
                color_prefers_v1=(b > 0).sum(),
                opposite=(a * b < 0).sum(),
                spearman_gain=np.corrcoef(rank(a), rank(b))[0, 1],
            )
        )
        if t == "all":
            continue
        boot = rng.integers(0, n, size=(20000, n))
        for suffix in ("", "_x-2px", "_x+2px", "_y-2px", "_y+2px", "_z-5mm", "_z+5mm"):
            for k in (
                "ssim",
                "rgb_mae",
                "f5",
                "f8",
                "f9",
                "f10",
                "f11",
                "f12",
                "f15",
                "f20",
            ):
                if k not in x["v1" + suffix]:
                    continue
                s0, s1 = [x[v + suffix][k] for v in V]
                dif = s0 - s1
                lo, hi = np.quantile(dif[boot].mean(1), [0.025, 0.975])
                delta.append(
                    dict(
                        task=t,
                        perturbation=suffix[1:] or "none",
                        metric=k,
                        V1=s0.mean(),
                        MJ=s1.mean(),
                        V1_minus_MJ=dif.mean(),
                        low=lo,
                        high=hi,
                        case_sign_changes=np.count_nonzero(
                            dif * (x["v1"][k] - x["mujoco"][k]) < 0
                        ),
                    )
                )
    save(
        "controls.csv",
        [
            {
                k: r.get(k)
                for k in (
                    "task",
                    "kind",
                    "n",
                    "delta_ms",
                    "repeat_iou",
                    "median_dz_mm",
                    "p95_dz_mm",
                    "ssim",
                    "rgb_mae",
                )
            }
            for r in rows
            if "ssim" in r
        ],
    )
    save("thresholds.csv", grid)
    save("paired.csv", delta)
    save("agreement.csv", counts)


if __name__ == "__main__":
    calc_gate()
    calc_vision()
    print("PASS. 120 scenes, 960 gate settings, 60 paired episodes, 17 F1 radii.")

"""Rescore archived terminal events, keeping common support and the published core rule fixed."""
import csv
from itertools import product
import json
from math import comb
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
V = ("V1", "MuJoCo")
TASKS = ("shiguan", "grind_solid", "align")
TUBE = (60, 65, 70, 75, 80, 85, 90, 95)
GRIND = ((0.10, 0.15, 0.30, 0.50, 1.0), (20, 30, 35, 40, 50), (40, 50, 60, 70, 80))
DEF = {"received_pct": 80, "duration_s": 0.15, "path_mm": 35, "tray_pct": 50, "require_return": 0}


def check(r, rule="core", **kw):
    if r["native"] is None or rule == "native":
        return r["native"]
    f = r["features"]
    p = {**DEF, **kw}
    if r["task"] == "shiguan":
        return f["seated"] and f["received_fraction"] >= p["received_pct"] / 100
    if r["task"] == "align":
        return f["seat_count"] == 2
    assert r["task"] == "grind_solid"
    return (
        f["grind_s"] >= p["duration_s"]
        and f["grind_m"] >= p["path_mm"] / 1000
        and f["tray_fraction"] >= p["tray_pct"] / 100
        and (not (p["require_return"] or rule == "with_return") or f["pestle_return"])
    )


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def evaluate(task, group, pairs, rule="core", **params):
    rec = dict(task=task, group=group, n=len(pairs))
    for k in DEF:
        applicable = task == "all" or task == ("shiguan" if k == "received_pct" else "grind_solid")
        rec[k] = params.get(k, "") if applicable else ""
    scores = []
    for i, ver in enumerate(V):
        seq = [p[i] for p in pairs]
        m = {(r["task"], r["case"]): check(r, rule, **params) for r in seq}
        changes = [r["case"] for r in seq if check(r) != m[r["task"], r["case"]]]
        assert all(v is not None for v in m.values())
        matches = [int(m[r["task"], r["case"]] == r["real_success"]) for r in seq]
        scores.append(matches)
        for label, key in [(True, "success"), (False, "failure")]:
            is_class = [r["real_success"] == label for r in seq]
            rec["real_" + key] = sum(is_class)
            rec[ver + "_" + key + "_matches"] = sum(x * y for x, y in zip(is_class, matches))
        rec[ver + "_matches"] = sum(matches)
        rec[ver + "_correct_fraction"] = sum(matches) / len(seq)
        rec[ver + "_flips"] = len(changes)
        rec[ver + "_changed_cases"] = " ".join(changes)
    diff = [x - y for x, y in zip(*scores)]
    a, b = diff.count(1), diff.count(-1)
    rec["v1_only_match"], rec["mj_only_match"] = a, b
    rec["delta_V1_MJ"] = (a - b) / len(pairs)
    rec["exact_mcnemar_p"] = min(1., 2 * sum(comb(a+b, i) for i in range(min(a,b)+1)) / 2**(a+b))
    return rec


def main(base):
    source = base / "framework_20261212" / "semantics"
    rows = json.loads((source / "semantic_inputs.json").read_text())["cases"]
    d = {(r["task"], r["case"], r["version"]): r for r in rows}
    assert len(rows) == len(d) == 120
    with (source / "semantic_cases.csv").open(encoding="utf-8-sig") as f:
        receipts = list(csv.DictReader(f))
    assert len(receipts) == 360
    for r in receipts:
        row = d[r["task"], r["case"], r["version"]]
        v = check(row, r["rule"])
        assert r["sim_success"] == (str(int(v)) if v is not None else "")
        assert int(r["real_success"]) == row["real_success"]
        assert r["action_sha256"] == row["action_sha256"] and r["trajectory_sha256"] == row["trajectory_sha256"]
        assert int(r["paired"]) == all(d[r["task"], r["case"], eng]["native"] is not None for eng in V)
    main_rows, sweep, detail = [], [], []
    all_pairs = []
    for t in TASKS:
        ids = sorted(c for task, c, v in d if task == t and v == V[0])
        assert len(ids) == 20
        pairs = []
        for c in ids:
            pair = [d[t, c, eng] for eng in V]
            assert pair[0]["real_success"] == pair[1]["real_success"]
            assert pair[0]["action_sha256"] == pair[1]["action_sha256"]
            if any(check(r) is None for r in pair):
                assert (t, c) == ("shiguan", "P090")
                continue
            pairs.append(pair)
            for r in pair:
                f = r["features"]
                detail.append(dict(task=t, case=c, version=r["version"], real_success=int(r["real_success"]),
                    core=int(check(r)), native=int(check(r, "native")), with_return=int(check(r, "with_return")),
                    received_pct=100*f["received_fraction"] if "received_fraction" in f else "",
                    seated=f.get("seated",""), seat_count=f.get("seat_count",""),
                    duration_s=f.get("grind_s",""), path_mm=f["grind_m"]*1000 if "grind_m" in f else "",
                    tray_pct=f["tray_fraction"]*100 if "tray_fraction" in f else "",
                    pestle_return=f.get("pestle_return","")))
        main_rows.append(evaluate(t, "core", pairs, **DEF))
        all_pairs.extend(pairs)
        if t == "shiguan":
            for p in TUBE + (97, 98, 100):
                sweep.append(evaluate(t, "tube_grid" if p in TUBE else "tube_stress", pairs, received_pct=p))
        if t == "grind_solid":
            for s, mm, p, ret in product(*GRIND, (0, 1)):
                sweep.append(evaluate(t, "grind_grid", pairs, duration_s=s, path_mm=mm, tray_pct=p, require_return=ret))
            for k, v in (("duration_s",2.5), ("path_mm",70), ("tray_pct",100)):
                sweep.append(evaluate(t, "grind_stress", pairs, **{**DEF,k:v}))
        sweep.append(evaluate(t, "native", pairs, "native"))
    assert len(all_pairs) == 59
    main_rows.append(evaluate("all", "core", all_pairs, **DEF))
    assert [(m["V1_matches"], m["MuJoCo_matches"]) for m in main_rows] == [(14,15), (18,16), (14,10), (46,41)]
    assert len(sweep) == 267 and len(detail) == 118
    for group in ("tube_grid", "grind_grid", "tube_stress", "grind_stress", "native"):
        for ret in ("", 0, 1):
            sets = [x for x in sweep if x["group"] == group and x["require_return"] == ret]
            if sets:
                print(group,ret,len(sets), sorted(set((x["V1_matches"], x["MuJoCo_matches"], x["V1_changed_cases"], x["MuJoCo_changed_cases"]) for x in sets)))
    write("core.csv", main_rows)
    write("sweep.csv", sweep)
    write("paired_events.csv", detail)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else OUT.parents[1])

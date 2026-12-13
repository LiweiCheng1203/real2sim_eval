"""Compare archived terminal labels. Standard library only. Remote collection writes stdout only."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

BASE = Path("/mnt/data/clw")
S = BASE / "scenes"
M = BASE / "scenes_mujoco4"
D = BASE / "datasets/real2sim_5tasks"
E = BASE / "project/real2sim_eval"
H = M / "shiguan/refinement_03"
G = M / "grind_solid/iteration_01"
A = M / "align_v3"
TASKS = ("shiguan", "grind_solid", "align")
SOURCE = {
    "shiguan": (
        H / "experiments/rack_pegs",
        "receipt.json",
        H / "delivery/terminal.csv",
    ),
    "grind_solid": (G / "runs", "metrics.json", G / "delivery/episodes.csv"),
    "align": (A / "runs", "score.json", A / "delivery/episodes.csv"),
}
VERSIONS = ("V1", "MuJoCo")
RULES = ("core", "native", "with_return")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def hashed(ref):
    assert sha(ref["path"]) == ref["sha256"], ref["path"]
    return read(ref["path"])


def table(rows, keys):
    d = {}
    for row in rows:
        k = tuple(row[x] for x in keys)
        assert k not in d, k
        d[k] = row
    return d


def to_bool(value):
    return {"True": True, "False": False, "success": True, "failure": False}[value]


def collect():
    ptr = S / "POLICY_ROLLOUT_CURRENT.json"
    rev = read(ptr)
    merged = S / "POLICY_ROLLOUT_V1_MERGED_FIT_VAL_20261212.json"
    v1 = read(merged)
    # The December 12 admission-rule update moved the original RELEASE
    # into archive/. Never replace a frozen release by its newer namesake.
    runtime = Path(rev["runtime"]).parent
    pinned = v1["original_four_task_release_sha256"]
    if rev["manifest_sha256"] != pinned:
        raise ValueError("Scene pointer and merged validation receipts disagree")
    candidates = [runtime / "RELEASE.json", *sorted(runtime.glob("archive/*/RELEASE.json"))]
    release = next((p for p in candidates if p.is_file() and sha(p) == pinned), None)
    if release is None:
        raise ValueError(f"Missing release {pinned} under {runtime}")
    assert rev["revision"] == "whole_scene_three_view_v1_20261211"
    truth = D / "index/real_outcomes.json"
    real = table(
        (r for r in read(truth)["labels"] if r["task"] in TASKS and r["role"] == "val"),
        ["task", "case"],
    )
    paired = table(
        (r for r in v1["cases"] if r["task"] in TASKS and r["role"] == "validation"),
        ["task", "case"],
    )
    assert set(real) == set(paired) and len(real) == 60
    source_files = [
        truth,
        ptr,
        release,
        merged,
        H / "src/terminal.py",
        G / "src/simulate.py",
        A / "src/replay.py",
    ]
    stage = Path("/mnt/data/zyc/real2sim_grind_brush_fit_20261208.aAD2GW")
    align = Path("/mnt/data/zyc/align_star_grasp_refit_20261129_gx8ta9fd")
    source_files += [
        stage / "locked_stage_scorers.py",
        stage / "candidates/grind_clamp075_wrist_midpoint/score_grind_layout.py",
        align / "code/score.py",
        align / "parent_helpers/photo_trajectory_audit_20261121/audit_trajectory.py",
        align
        / "parent_helpers/photo_transition_diagnosis_20261121/check_native_mesh_wall.py",
        H / "delivery/validation_visual.csv",
    ]
    ledger = {}
    delivery = {}
    for t in TASKS:
        ref = v1["tasks"][t]["original_case_ledger"]
        source_files += [Path(ref["path"]), SOURCE[t][2]]
        assert S / rev["tasks"][t]["fit_val_merged_receipts"]["source"] == merged
        ledger[t] = table(
            (r for r in hashed(ref)["cases"] if r["role"] == "validation"), ["case"]
        )
        with SOURCE[t][2].open(encoding="utf-8-sig") as f:
            delivery[t] = table(
                (r for r in csv.DictReader(f) if r["split"] == "val"), ["case"]
            )
        assert set(ledger[t]) == set(delivery[t]) == {(c,) for k, c in real if k == t}
        assert Counter(r["real_outcome"] for (k, c), r in real.items() if k == t) == {
            "success": 10,
            "failure": 10,
        }
    files = {str(path): sha(path) for path in source_files}

    def item(key):
        t, c = key
        gt = to_bool(real[key]["real_outcome"])
        digest = sha(D / "raw" / t / "val" / c / "action_traces.pkl")
        r = paired[key]
        b = ledger[t][(c,)]
        assert r["real_success"] == gt == b["real_success"]
        assert r["original_sim_success"] == b["sim_all_stages_success"]
        assert (
            digest
            == r["source_action_sha256"]
            == b["observations"]["original_recorded_action_sha256"]
        )
        assert r["matched"] == (r["sim_success"] == gt)
        if r["pose_changed"]:
            assert r["score_source"] == "confirmed_layout_replay"
            u = hashed(r["score_receipt"])
            assert (t, c, gt, r["sim_success"]) == (
                u["task"],
                u["case"],
                u["real"],
                u["after"],
            )
            assert digest == u["verified_replay"]["raw_action_sha256"]
            details = u["after_stages"]
            trace = u["verified_replay"]["trace_sha256"]
            trace_path = u["verified_replay"]["trace"]
            src = r["score_receipt"]
        else:
            assert (
                r["score_source"] == "frozen_v1_receipt"
                and r["sim_success"] == b["sim_all_stages_success"]
            )
            details = b["scorer_details"]
            tr = b["sealed_native_inputs"]["trajectory"]
            trace, trace_path = tr["sha256"], tr["path"]
            src = v1["tasks"][t]["original_case_ledger"]
        prefix, filename, _table_path = SOURCE[t]
        folder = prefix / c
        receipt = folder / filename
        sim = read(receipt)
        assert (
            sim["case"] == c
            and sim.get("action_sha256", sim.get("source_sha256")) == digest
        )
        d = delivery[t][(c,)]
        states = read(E / "results/streams" / t / c / "base_0" / "verified.json")["sim"]
        pv, pm = [states[k]["provenance"] for k in ("v1", "mujoco")]
        assert (
            digest
            == pv.get("action_sha256", pv.get("recorded_actions_sha256"))
            == pm["action_sha256"]
        )
        assert (
            pv["trajectory_sha256"]
            if t != "shiguan"
            else pv["sealed_inputs"]["trajectory"]["sha256"]
        ) == trace
        assert sha(trace_path) == trace
        assert (
            Path(pm["source"]) == folder
            and sha(folder / "scene.xml") == pm["xml_sha256"]
        )
        assert sha(folder / "trajectory.npz") == pm["trajectory_sha256"]

        def row(ver, native, task_data, src, receipt_hash, traj, missing=""):
            return {
                "task": t,
                "case": c,
                "version": ver,
                "real_success": gt,
                "native": native,
                "features": task_data,
                "action_sha256": digest,
                "trajectory_sha256": traj,
                "source": src,
                "source_sha256": receipt_hash,
                "undetermined_reason": missing,
                "corrected": bool(ver == "V1" and r["pose_changed"]),
            }

        v = r["sim_success"]
        missing = ""
        if t == "shiguan":
            assert (
                d["tag"] == sim["variant"] == "rack_pegs" and to_bool(d["label"]) == gt
            )
            assert (
                v
                == details["success"]
                == (details["strict_pour"] and details["slot"] is not None)
            )
            assert details["strict_pour"] == (
                details["receiver_fraction"] >= 0.7
                and not details["outside_count"]
                and not details["persistent_spill"]
            )
            vf = {
                "received_fraction": details["receiver_fraction"],
                "seated": details["slot"] is not None,
                "spill": bool(details["outside_count"] or details["persistent_spill"]),
            }
            inside = sim["fluid"]["received_ml"] / sim["fluid"]["initial_ml"]
            assert abs(inside - float(d["received_fraction"])) < 1e-9
            mf = {
                "received_fraction": inside,
                "seated": to_bool(d["stable"]),
                "spill": sim["fluid"]["spilled_ml"] > 1e-6,
            }
            has_beaker = (
                ET.parse(folder / "scene.xml").find(".//body[@name='beaker']")
                is not None
            )
            if not has_beaker:
                missing = "no_beaker"
            elif sim["peak_m"] > 0.004:
                missing = "penetration_over_4mm"
            mj = None if missing else (mf["seated"] and inside >= 0.80)
            assert (
                (d["terminal"] == "undetermined")
                if mj is None
                else to_bool(d["terminal"]) == mj
            )
        elif t == "grind_solid":
            u = (
                details.get("phase")
                if isinstance(details.get("phase"), dict)
                else details
            )
            assert (
                u["case"] == c
                and u["frozen_actions_sha256"] == digest
                and u["state_sha256"] == trace
            )
            assert v == to_bool(u["status"]) and u["physics_valid"]
            assert sim["source_grains"] > 0 and sim["grains_in_tray_initial"] == 0
            assert to_bool(d["real_outcome"]) == gt and d["action_sha256"] == digest
            vf = {
                "grind_s": u["grind_active_s"],
                "grind_m": u["grind_path_m"],
                "tray_fraction": u["powder_tray_fraction"],
                "pestle_return": u["gates"]["pestle_return"],
            }
            mf = {
                "grind_s": sim["grinding_contact_s"],
                "grind_m": sim["grinding_path_m"],
                "tray_fraction": sim["net_source_to_tray"] / sim["source_grains"],
                "pestle_return": sim["pestle_in_rest_final"],
            }
            mj = sim["success_proxy"]
            assert mj == to_bool(d["success_proxy"]) == grind(mf)
        else:
            assert len(details) == len(sim["pieces"]) == 2
            assert gt == to_bool(d["real"]) and v == all(
                x["true_sequence"] for x in details
            )
            vf = {"seat_count": sum(x["exact_seat"] for x in details)}
            mf = {"seat_count": sum(x["seated"] for x in sim["pieces"])}
            mj = sim["success"]
            assert mj == to_bool(d["v3"]) == (mf["seat_count"] == 2)
        return [
            row("V1", v, vf, src["path"], src["sha256"], trace),
            row(
                "MuJoCo",
                mj,
                mf,
                str(receipt),
                sha(receipt),
                pm["trajectory_sha256"],
                missing,
            ),
        ]

    with ThreadPoolExecutor(6) as pool:
        cases = [x for pair in pool.map(item, sorted(real)) for x in pair]
    return {"file_sha256": files, "cases": cases}


def grind(f):
    return f["grind_s"] >= 0.15 and f["grind_m"] >= 0.035 and f["tray_fraction"] >= 0.5


def outcome(x, rule):
    if rule == "native" or x["native"] is None:
        return x["native"]
    f = x["features"]
    if x["task"] == "shiguan":
        return f["seated"] and f["received_fraction"] >= 0.80
    if x["task"] == "align":
        return f["seat_count"] == 2
    return grind(f) and (rule != "with_return" or f["pestle_return"])


def summary(rows, rule, scope, task, ver):
    pairs = [
        x for x in rows if (x["task"] == task or task == "all") and x["version"] == ver
    ]
    val = [
        x
        for x in pairs
        if x["sim_success"] is not None and (scope != "paired" or x["paired"])
    ]
    n = len(val)
    assert n >= 1
    pos = sum(x["real_success"] for x in val)
    neg = n - pos
    tp, tn, fp, fn = [
        sum(x["confusion"] == z for x in val) for z in ("TP", "TN", "FP", "FN")
    ]
    assert tp + fn == pos and tn + fp == neg
    agreement = (tp + tn) / n
    chance = ((tp + fp) * pos + (tn + fn) * neg) / (n * n)
    assert 0 < pos < n and chance < 1
    return {
        "rule": rule,
        "scope": scope,
        "task": task,
        "version": ver,
        "total": len(pairs),
        "n": n,
        "unavailable": len(pairs) - n,
        "coverage": n / len(pairs),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "matches": tp + tn,
        "agreement": agreement,
        "success_recall": tp / pos,
        "failure_recall": tn / neg,
        "balanced_accuracy": (tp / pos + tn / neg) / 2,
        "kappa": (agreement - chance) / (1 - chance),
        "sim_success_rate": (tp + fp) / n,
        "real_success_rate": pos / n,
    }


def compare(rows, rule, task):
    """Paired exact McNemar test on outcome agreement, with trajectory as the unit."""
    matched = {
        (x["task"], x["case"], x["version"]): x["matched"]
        for x in rows
        if x["paired"] and (x["task"] == task or task == "all")
    }
    counts = Counter(
        (matched[t, c, "V1"], matched[t, c, "MuJoCo"])
        for t, c, v in matched
        if v == "V1"
    )
    left, right = counts[1, 0], counts[0, 1]
    n = sum(counts.values())
    discord = left + right
    tail = sum(comb(discord, i) for i in range(min(left, right) + 1))
    return {
        "rule": rule,
        "task": task,
        "n": n,
        "both_match": counts[1, 1],
        "v1_only": left,
        "mujoco_only": right,
        "both_mismatch": counts[0, 0],
        "delta_agreement_v1_minus_mujoco": (left - right) / n,
        "mcnemar_two_sided_exact_p": min(1.0, 2 * tail / 2**discord),
    }


def export(data, out):
    out.mkdir(parents=True, exist_ok=True)
    cases = data["cases"]
    raw = table(cases, ["task", "case", "version"])
    assert len(cases) == len(raw) == 120
    details = []
    stats = []
    comparisons = []
    for rule in RULES:
        rows = []
        for x in cases:
            t, c, v = x["task"], x["case"], x["version"]
            gt = x["real_success"]
            y = outcome(x, rule)
            key = [raw[t, c, m] for m in VERSIONS]
            assert (
                len({a["action_sha256"] for a in key}) == 1
                and len({a["real_success"] for a in key}) == 1
            )
            row = {
                "rule": rule,
                "task": t,
                "case": c,
                "version": v,
                "real_success": int(gt),
                "sim_success": int(y) if y is not None else None,
                "matched": int(y == gt) if y is not None else None,
                "confusion": (
                    "NA"
                    if y is None
                    else ("TP" if gt else "FP")
                    if y
                    else ("FN" if gt else "TN")
                ),
                "paired": int(all(outcome(a, rule) is not None for a in key)),
                "undetermined_reason": x["undetermined_reason"],
                "corrected": int(x["corrected"]),
                "action_sha256": x["action_sha256"],
                "trajectory_sha256": x["trajectory_sha256"],
            }
            rows.append(row)
        details.extend(rows)
        comparisons.extend(compare(rows, rule, t) for t in TASKS + ("all",))
        for scope in ("paired", "all_available"):
            for task in TASKS + ("all",):
                for ver in VERSIONS:
                    stats.append(summary(rows, rule, scope, task, ver))
    for name, vals in [
        ("semantic_cases.csv", details),
        ("semantic_summary.csv", stats),
        ("semantic_comparison.csv", comparisons),
    ]:
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(vals[0]))
            w.writeheader()
            w.writerows(vals)
    for s in stats:
        if s["scope"] == "paired" and (
            s["rule"] == "core" or s["task"] in ("grind_solid", "all")
        ):
            print(
                s["rule"],
                s["task"],
                s["version"],
                s["matches"],
                s["n"],
                *(
                    round(s[k], 5)
                    for k in ("success_recall", "failure_recall", "kappa")
                ),
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Please keep Python assertions enabled")
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--ssh", metavar="HOST")
    mode.add_argument("--remote", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument(
        "--collect", action="store_true", help="Read mounted data directly"
    )
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    if args.remote:
        print(json.dumps(collect(), allow_nan=False))
        sys.exit()
    src = args.out / "semantic_inputs.json"
    if args.ssh:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", args.ssh, "python3 -B - --remote"],
            input=Path(__file__).read_bytes(),
            stdout=subprocess.PIPE,
            check=True,
        )
        data = json.loads(result.stdout)
    elif args.collect:
        data = collect()
    else:
        data = read(src)
    export(data, args.out)
    if args.collect or args.ssh:
        src.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

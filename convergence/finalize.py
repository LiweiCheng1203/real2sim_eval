"""Freeze the primary scorecard, cross-check it against the independent sensitivity tables."""

from motion import D, B, T, ENG, table, save
import json
import numpy as np


def main():
    cfg = json.loads((D / "protocol.json").read_text())
    assert cfg["tasks"] == list(T) and cfg["motion"]["source"] == "strict"
    g = cfg["gate"]
    allg = table(D / "gate_visual/gate_grid.csv")
    assert len(allg) == 1920
    gate = table(D / "gate_visual/gate_cases.csv")
    flags = {}
    for r in gate:
        ok = (
            int(r["inventory_pass"])
            and float(r["position_mm_max"]) < g["displacement_lt_mm"]
            and float(r["functional_angle_deg_max"]) < g["functional_angle_lt_deg"]
            and float(r["penetration_mm_max"]) <= g["initial_penetration_le_mm"]
        )
        assert int(ok) == int(r["gate_pass"])
        flags[r["task"], r["case"], r["engine"]] = int(ok)
    measures = {
        (r["task"], r["case"], r["kind"]): r
        for r in table(D / "gate_visual/probe.csv")
        if r["kind"] in ("v1", "mujoco")
    }
    cases = table(B / "cases.csv")
    outcomes = {
        (r["task"], r["case"], r["version"]): r
        for r in table(B / "semantics/semantic_cases.csv")
        if r["rule"] == "core"
    }
    closed = {r["task"]: r for r in table(D / "semantic/core.csv")}
    ref = table(D / "reference.csv")
    motion = table(D / "object_scores.csv")
    aud = table(D / "object_frames.csv")
    assert len(measures) == len(outcomes) == len(flags) == len(cases) == 120
    assert (
        sum(int(r["real_valid"]) for r in aud) == 5247
        and sum(int(r["common"]) for r in aud) == 4759
    )
    grid = table(D / "sensitivity.csv")
    assert len([r for r in grid if r["mode"] == "grid"]) == 540
    assert len([r for r in ref if r["split"] == "fit" and int(r["passed"])]) == 133
    s = []
    entries = []
    masks = []
    for t in T:
        imgs = [r for r in aud if r["task"] == t]
        c = closed[t]
        act = [r for r in ref if r["task"] == t and r["split"] == "val"]
        accepted = [r for r in act if int(r["passed"])]
        late = sum(
            int(r["late"])
            >= float(cfg["motion"]["diagnostic_last_third_min_real_fraction"])
            * int(r["late_n"])
            for r in accepted
        )
        common = sum(int(r["common"]) for r in imgs)
        p = next(r for r in grid if r["task"] == t and r["mode"] == "main")
        assert all(
            int(p[k]) == v
            for k, v in [
                ("grip", cfg["motion"]["min_command_or_live_width_lt_mm"]),
                ("ref_pct", 100 * cfg["motion"]["min_real_fraction"]),
                ("min_frames", cfg["motion"]["min_valid_frames"]),
                ("objects", len(accepted)),
                ("frames", common),
            ]
        )
        assert all(
            int(x["passed"])
            == (
                int(x["ref"]) >= cfg["motion"]["min_valid_frames"]
                and int(x["ref"])
                >= float(cfg["motion"]["min_real_fraction"]) * int(x["active"])
            )
            for x in act
        )
        for e, name in zip(ENG, cfg["paired"]):
            rows = [r for r in cases if r["task"] == t and r["version"] == name]
            assert len(rows) == 20
            matches = 0
            elig = 0
            score = []
            for r in rows:
                k = t, r["case"], name.lower()
                m = measures[k]
                se = outcomes[t, r["case"], name]
                assert int(r["gate"]) == flags[k]
                vals = [
                    float(m[f])
                    for f in (
                        "ssim",
                        "rgb_mae",
                        "f" + str(cfg["visual"]["surface_lt_mm"]),
                    )
                ]
                np.testing.assert_allclose(
                    vals,
                    [float(r[f]) for f in ("ids_ssim", "ids_rgb_mae", "ids_f10")],
                    atol=1e-5,
                )
                score.append([flags[k], *vals])
                paired = int(se["paired"])
                elig += paired
                target = [
                    x
                    for x in motion
                    if x["task"] == t and x["case"] == k[1] and x["engine"] == e
                ]
                ade = np.mean([float(x["ade"]) for x in target]) if target else None
                matches += int(se["matched"]) if paired else 0
                entries.append(
                    dict(
                        task=t,
                        case=k[1],
                        version=name,
                        gate=flags[k],
                        ssim=vals[0],
                        rgb_mae=vals[1],
                        surface_f1=vals[2],
                        target_ade_mm=ade,
                        paired_objects=len(target),
                        outcome_match=se["matched"] if paired else None,
                        truth=se["real_success"],
                        sim=se["sim_success"],
                        semantic_paired=paired,
                    )
                )
            assert elig == int(c["n"]) and matches == int(c[name + "_matches"])
            a = np.mean(score, axis=0)
            vals = [*a, float(p[e]), matches / elig]
            assert (
                abs(
                    np.mean(
                        [
                            x["target_ade_mm"]
                            for x in entries
                            if x["task"] == t
                            and x["version"] == name
                            and x["paired_objects"]
                        ]
                    )
                    - vals[4]
                )
                < 1e-6
            )
            s.append(
                dict(
                    task=t,
                    version=name,
                    **dict(zip(cfg["primary"], np.round(vals, 7))),
                    gate_pass_n=round(a[0] * 20),
                    case_n=20,
                    active_objects=len(act),
                    eligible_objects=len(accepted),
                    late_half_objects=late,
                    active_frames=sum(int(r["active"]) for r in act),
                    admitted_real_frames=sum(int(r["real_valid"]) for r in imgs),
                    paired_frames=common,
                    sim_observed_n=sum(
                        int(r[e + "_valid"]) for r in imgs if int(r["real_valid"])
                    ),
                    motion_cases=p["cases"],
                    semantic_match_n=matches,
                    semantic_n=elig,
                    semantic_unscored=20 - elig,
                    success_match_n=c[name + "_success_matches"],
                    real_success_n=c["real_success"],
                    failure_match_n=c[name + "_failure_matches"],
                    real_failure_n=c["real_failure"],
                )
            )
        for y in imgs:
            masks.append(
                {
                    k: y[k]
                    for k in [
                        "task",
                        "case",
                        "object",
                        "i",
                        "frame",
                        "real_valid",
                        "V1_valid",
                        "MJ_valid",
                        "common",
                    ]
                }
            )
    save(D / "scorecard.csv", s)
    save(D / "cases.csv", entries)
    save(D / "paired_mask.csv", masks)
    print(
        "Checked 120 episode reports, 88 paired target windows, 4759 common frames, 59 semantic pairs."
    )


if __name__ == "__main__":
    main()

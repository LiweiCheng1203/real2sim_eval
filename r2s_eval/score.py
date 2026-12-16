"""Join on episode and version, then average within task. No pooled composite score."""

from collections import defaultdict
from math import fsum, isfinite

import numpy as np

from . import agreement, gate, inputs, motion, robot, semantic, visual

# Output column -> episode value. Keep visual sampling scopes separate.
METRICS = {
    "gate_pass_rate": "gate_pass",
    "psnr_db": "psnr_db",
    "ssim": "ssim",
    "lpips_alex": "lpips_alex",
    "object_f1": "object_f1",
    "roi_ssim": "roi_ssim",
    "rgb_mae": "rgb_mae",
    "surface_f1_10mm": "surface_f1_10mm",
    "tcp_mm": "tcp_mm",
    "width_mm": "width_mm",
    "target_motion_ade_mm": "target_motion_ade_mm",
    "outcome_agreement": "outcome_agreement",
}
LOWER = {"lpips_alex", "rgb_mae", "tcp_mm", "width_mm", "target_motion_ade_mm"}


def mean(values):
    values = [x for x in values if x is not None]
    if not all(map(isfinite, values)):
        raise ValueError("Only finite scores and explicit None are supported")
    return fsum(values) / len(values) if values else None


def index(rows, keys, name):
    data = {}
    for row in rows:
        key = row["task"], row["case"], row["version"]
        if key in data:
            raise ValueError(f"Duplicate {name} result {key}")
        data[key] = row
    if keys != data.keys():
        raise ValueError(f"Unmatched {name} results: {sorted(keys ^ data.keys())[:5]}")
    return data


def motion_support(rows, version, cfg):
    active = [r for r in rows if r["n_active"]]
    admitted = [r for r in active if r["eligible"]]
    late_cutoff = cfg["diagnostic_last_third_min_real_fraction"]
    return dict(
        active_objects=len(active),
        eligible_objects=len(admitted),
        paired_objects=sum(r["n_common"] > 0 for r in admitted),
        late_half_objects=sum(
            r["n_late"] > 0 and r["n_real_late"] >= late_cutoff * r["n_late"] for r in admitted
        ),
        active_frames=sum(r["n_active"] for r in active),
        admitted_real_frames=sum(r["n_real"] for r in admitted),
        paired_frames=sum(r["n_common"] for r in admitted),
        sim_observed_n=sum(r["n_visible_" + version] for r in admitted),
    )


def join(episodes, config, components, objects):
    versions = config["versions"]
    keys = {(t, c, v) for t, c in episodes for v in versions}
    sources = [index(rows, keys, name) for name, rows in components.items()]
    targets = defaultdict(list)
    for r in objects:
        targets[r["task"], r["case"]].append(r)
        for v in versions:
            if (r[v + "_mm"] is not None) != (r["eligible"] and r["n_common"] > 0):
                raise ValueError(f"Motion support mismatch in {r['task']}/{r['case']}")
    if targets.keys() != episodes.keys():
        raise ValueError("Unexpected or missing episode in target tracks")
    result = []
    for (t, c), action in episodes.items():
        group = targets[t, c]
        if sorted(x["object"] for x in group) != sorted(config["motion"]["targets"][t]):
            raise ValueError(f"Missing or duplicate target for {t}/{c}")
        for v in versions:
            key = t, c, v
            row = dict(task=t, case=c, version=v)
            for source in sources:
                row.update(source[key])
            for section in ("visual", "gate", "semantic"):
                if row.pop(section + "_action_sha256") != action:
                    raise ValueError(f"{key}: inconsistent {section} action SHA-256")
            row["action_sha256"] = action
            row["target_motion_ade_mm"] = mean(x[v + "_mm"] for x in group)
            row.update(motion_support(group, v, config["motion"]))
            result.append(row)
    return result


def summary(task, version, rows):
    """Every episode has equal weight. Failed gates stay in all applicable comparisons."""
    out = dict(task=task, version=version)
    out.update({name: mean(r[column] for r in rows) for name, column in METRICS.items()})
    stats = agreement.summarize(
        [dict(r, agreement=r["outcome_agreement"], static_gate_failure=r["gate_failures"]) for r in rows]
    )
    out.update(
        case_n=len(rows),
        gate_pass_n=sum(r["gate_pass"] for r in rows),
        robot_cases=sum(r["tcp_mm"] is not None for r in rows),
        motion_cases=sum(r["target_motion_ade_mm"] is not None for r in rows),
        semantic_match_n=stats["tp"] + stats["tn"],
        semantic_n=stats["decidable_n"],
        semantic_unscored=len(rows) - stats["decidable_n"],
        semantic_coverage=stats["coverage"],
        success_match_n=stats["tp"],
        success_agreement=stats["success_recall"],
        failure_match_n=stats["tn"],
        failure_agreement=stats["failure_recall"],
        acceptance_pending_n=sum(r["acceptance_pending"] for r in rows),
    )
    for k in (
        "tp",
        "tn",
        "fp",
        "fn",
        "real_success_n",
        "real_failure_n",
        "real_unknown_n",
        "sim_unknown_n",
        "common_n",
        "common_agreement",
        "unresolved_n",
        "physics_unknown_n",
        "physics_failed_n",
        "static_gate_failed_n",
    ):
        out[k] = stats[k]
    for k in (
        "frames",
        "object_frames",
        "active_arms",
        "active_samples",
        "active_objects",
        "eligible_objects",
        "paired_objects",
        "late_half_objects",
        "active_frames",
        "admitted_real_frames",
        "paired_frames",
        "sim_observed_n",
    ):
        out[k] = sum(r[k] for r in rows)
    return out


def differences(task, left, right, bootstrap):
    """A paired resample never splits the two versions or the cameras of an episode."""
    if [r["case"] for r in left] != [r["case"] for r in right]:
        raise ValueError(f"{task}: mismatched paired cases")
    rng = np.random.default_rng(bootstrap["seed"])
    samples = {}
    for name, field in METRICS.items():
        delta = []
        for a, b in zip(left, right, strict=True):
            # An available verdict still counts in its own method's scorecard.
            # Bootstrap differences only on cases decidable by both methods.
            if field == "outcome_agreement" and (a[field] is None or b[field] is None):
                continue
            if (a[field] is None) != (b[field] is None):
                raise ValueError(f"{task}/{a['case']}: inconsistent support for {field}")
            if a[field] is not None:
                delta.append(float(a[field]) - float(b[field]))
        n = len(delta)
        low = high = None
        if n:
            if n not in samples:
                samples[n] = rng.integers(n, size=(bootstrap["replicates"], n))
            draws = np.asarray(delta)[samples[n]].mean(axis=1)
            low, high = np.quantile(draws, [0.025, 0.975]).tolist()
        yield dict(
            task=task,
            metric=name,
            better="lower" if name in LOWER else "higher",
            n=n,
            v1_minus_mujoco=mean(delta),
            ci_low=low,
            ci_high=high,
        )


def calculate(root, protocol, lock):
    if (
        protocol["versions"] != ["V1", "MuJoCo"]
        or protocol["gate"]["seconds"] != 1.25
        or protocol["robot"]["active_width_mm"] != protocol["motion"]["min_command_or_live_width_lt_mm"]
    ):
        raise ValueError("Protocol incompatible with input versions, hold time or active windows")
    episodes = inputs.actions(root, lock["cases"])
    images, views = visual.evaluate(root, protocol["visual"])
    objects = motion.evaluate(root, protocol["motion"])
    gates = gate.evaluate(root, protocol["gate"])
    decisions = semantic.read(root, protocol["semantic"], gates)
    components = {
        "gate": gates,
        "visual": images,
        "robot": robot.evaluate(root, protocol["robot"]),
        "semantic": semantic.terminal(decisions["events"]),
    }
    cases = join(episodes, protocol, components, objects)
    scores, ci = [], []
    for task in lock["cases"]:
        groups = []
        for version in protocol["versions"]:
            rows = [r for r in cases if r["task"] == task and r["version"] == version]
            scores.append(summary(task, version, rows))
            groups.append(rows)
        ci.extend(differences(task, *groups, protocol["bootstrap"]))
    return dict(scorecard=scores, cases=cases, views=views, objects=objects, paired_ci=ci, **decisions)

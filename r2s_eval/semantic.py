"""Replay-level outcome agreement on common support, using archived event features."""

import json
import math
from pathlib import Path

_VERSIONS = ("V1", "MuJoCo")


def _number(value, upper=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"Invalid event value or threshold: {value!r}")
    return value


def success(task: str, features: dict, cfg: dict) -> bool:
    """Core predicates. Sensor-specific extraction is in framework/semantics/semantic.py."""
    if task == "shiguan":
        received = _number(features["received_fraction"], 1)
        if type(features["seated"]) is not bool:
            raise ValueError("seated must be boolean")
        return features["seated"] and received >= _number(cfg["received_pct"], 100) / 100
    if task == "grind_solid":
        # Returning the pestle is not required for the common task outcome.
        duration = _number(features["grind_s"])
        path = _number(features["grind_m"])
        fraction = _number(features["tray_fraction"], 1)
        return (
            duration >= _number(cfg["duration_s"])
            and path >= _number(cfg["path_mm"]) / 1000
            and fraction >= _number(cfg["tray_pct"], 100) / 100
        )
    if task == "align":
        seats, expected = features["seat_count"], cfg["seat_count"]
        if (
            type(seats) is not int
            or type(expected) is not int
            or not 0 <= seats <= 2
            or not 1 <= expected <= 2
        ):
            raise ValueError("Invalid seat count")
        return seats == expected
    raise ValueError(f"Unsupported task: {task}")


def evaluate(root: Path, cfg: dict) -> list[dict]:
    """Retain known single-version outcomes but score only jointly decidable pairs."""
    path = root / "framework_20261212/semantics/semantic_inputs.json"
    records = json.loads(path.read_text(encoding="utf-8"))["cases"]
    if not records:
        raise ValueError(f"{path}: missing semantic records")
    pairs = {}
    for row in records:
        key, version = (row["task"], row["case"]), row["version"]
        pair = pairs.setdefault(key, {})
        if version not in _VERSIONS or version in pair:
            raise ValueError(f"{key}: invalid or duplicate semantic version {version!r}")
        if type(row["real_success"]) is not bool:
            raise ValueError(f"{key}: expected a boolean ground-truth outcome")
        pair[version] = row

    output = []
    for (task, case), pair in sorted(pairs.items()):
        if pair.keys() != set(_VERSIONS):
            raise ValueError(f"{task}/{case}: missing paired semantic input")
        actual = pair["V1"]["real_success"]
        action = pair["V1"]["action_sha256"]
        if (
            actual != pair["MuJoCo"]["real_success"]
            or not action
            or action != pair["MuJoCo"]["action_sha256"]
        ):
            raise ValueError(f"{task}/{case}: different real label or action between versions")

        labels, reasons = {}, []
        for version in _VERSIONS:
            row = pair[version]
            reason = row["undetermined_reason"]
            # Never reuse the engine's own success verdict for a scored case.
            if not isinstance(reason, str) or (row["native"] is None) != bool(reason):
                raise ValueError(f"{task}/{case}/{version}: inconsistent availability")
            if reason:
                labels[version] = None
                reasons.append(f"{version}/{reason}")
            else:
                labels[version] = success(task, row["features"], cfg)

        for version, label in labels.items():
            output.append(
                dict(
                    task=task,
                    case=case,
                    version=version,
                    real_success=actual,
                    sim_success=label,
                    outcome_agreement=None if reasons else label == actual,
                    semantic_reason="|".join(reasons),
                    semantic_action_sha256=action,
                )
            )
    return output

"""Key-component inventory and static initialization checks on all free bodies.

The task names below encode the 60 reviewed ARX2 validation cases. Translate the
human inventory into each engine's IDs before comparing it with scene instances.
An align post counts as one assembly. A newly annotated dataset requires its own
inventory, including exceptions (the recorded shiguan/P090 has no beaker).
"""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

_VERSIONS = {"v1": "V1", "mujoco": "MuJoCo"}
_COMPONENTS = {
    ("shiguan", "v1"): "white_rack yellow_rack platform tube_1 tube_2 tube_5 cup",
    ("shiguan", "mujoco"): "white_rack yellow_rack platform tube0 tube1 tube5 beaker",
    ("grind_solid", "v1"): "mortar pestle tray small_bowl platform",
    ("grind_solid", "mujoco"): "mortar pestle tray rest platform",
    ("align", "v1"): "board piece_left piece_right base_0 base_1 base_2 base_3",
    ("align", "mujoco"): "sorting_board block0 block1 layer_0_0 layer_1_0 layer_2_0 layer_3_0",
}


def inventory_failures(row: dict) -> list[str]:
    task, case, engine = row["task"], row["case"], row["engine"]
    expected = Counter(_COMPONENTS[task, engine].split())
    scope = set(expected)
    if (task, case) == ("shiguan", "P090"):
        del expected["cup" if engine == "v1" else "beaker"]
    declared = Counter(o for o in row["inventory"].split("|") if o in scope)
    visible = Counter(o for o in row["rendered"].split("|") if o in scope)
    if declared != visible:
        raise ValueError(f"{task}/{case}/{engine}: inconsistent declared and rendered components")
    missing = [f"missing:{o}" for o in sorted((expected - visible).elements())]
    extra = [f"extra:{o}" for o in sorted((visible - expected).elements())]
    return missing + extra


def static_checks(bodies: dict, cfg: dict) -> dict:
    """Independent maxima across bodies. Initial penetration has an inclusive limit."""
    cols = (
        ("displacement_mm", "position_mm_max", "translation_mm", "displacement"),
        ("functional_angle_deg", "functional_angle_deg_max", "rotation_deg", "rotation"),
        ("initial_penetration_mm", "penetration_mm_max", "penetration_mm", "penetration"),
    )
    if not bodies:
        raise ValueError("No free-body observations")
    results, failures = {}, []
    for source, output, key, label in cols:
        limit = cfg[key]
        if not math.isfinite(limit) or limit < 0:
            raise ValueError(f"Invalid gate limit {key}")
        values = {name: float(body[source]) for name, body in bodies.items()}
        for name, value in values.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {source} for {name}")
            passed = value <= limit if source == "initial_penetration_mm" else value < limit
            if not passed:
                failures.append(f"{name}:{label}")
        results[output] = max(values.values())
    return dict(**results, failures=failures)


def _records(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield (row["task"], row["case"], row["engine"]), row


def evaluate(root: Path, cfg: dict) -> list[dict]:
    source = root / "framework_20261212/gate"
    inventory, objects = {}, defaultdict(dict)
    for key, row in _records(source / "inventory.csv"):
        if key in inventory or (key[0], key[2]) not in _COMPONENTS:
            raise ValueError(f"{key}: duplicate or unsupported inventory entry")
        inventory[key] = row
    for key, row in _records(source / "gate_objects.csv"):
        name = row["object"]
        if not name or name in objects[key]:
            raise ValueError(f"{key}: missing or duplicate free-body name {name!r}")
        objects[key][name] = row
    if not inventory or objects.keys() != inventory.keys():
        raise ValueError("Missing or inconsistent static observations and inventory")

    rows = []
    for (task, case, engine), row in sorted(inventory.items()):
        action = row["action_sha256"]
        if not action or any(
            inventory.get((task, case, e), {}).get("action_sha256") != action for e in _VERSIONS
        ):
            raise ValueError(f"{task}/{case}: incomplete gate pair or inconsistent actions")
        missing_or_extra = inventory_failures(row)
        checks = static_checks(objects[task, case, engine], cfg)
        failures = checks.pop("failures") + missing_or_extra
        rows.append(
            dict(
                task=task,
                case=case,
                version=_VERSIONS[engine],
                gate_pass=not failures,
                inventory_pass=not missing_or_extra,
                gate_failures="|".join(failures),
                gate_action_sha256=action,
                **checks,
            )
        )
    return rows

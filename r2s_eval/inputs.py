"""Only consume primitive observations and measured image statistics."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent
PROTOCOL = PACKAGE / "protocol.json"
LOCK = PACKAGE / "arx2_val.json"
FRAMEWORK = Path("framework_20261212")
PILOT = Path("motion_pilot_20261212")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root: Path, protocol: dict) -> dict:
    """Build the exact input list. Never read previously aggregated reports."""
    tasks = protocol["tasks"]
    items = [
        FRAMEWORK / name
        for name in (
            "gate/gate_objects.csv",
            "gate/inventory.csv",
            "surfaces.csv",
            "semantics/semantic_inputs.json",
        )
    ]
    items += [PILOT / name for name in ("align/tcp.csv", "wrist/raw.csv", "wrist_left/raw.csv")]
    cohort = {}
    for task in tasks:
        sample_dir = FRAMEWORK / "samples" / task
        cohort[task] = sorted(p.stem for p in (root / sample_dir).glob("*.npz"))
        if not cohort[task]:
            raise FileNotFoundError(f"Missing samples in {root / sample_dir}")
        for case in cohort[task]:
            items.extend(
                [sample_dir / f"{case}.npz", FRAMEWORK / "phys_extra/traces" / task / f"{case}.npz"]
            )
            for view in protocol["visual"]["views"]:
                d = Path("streams") / task / case / view
                items.extend(d / f for f in ["verified.json", "v1.csv.gz", "mujoco.csv.gz"])
    # Open a few independent files concurrently on CPFS. Preserve stable ordering.
    paths = sorted(items)
    with ThreadPoolExecutor(max_workers=8) as pool:
        checksums = dict(
            zip((p.as_posix() for p in paths), pool.map(digest, (root / p for p in paths)), strict=True)
        )
    return {
        "protocol": protocol["id"],
        "protocol_sha256": digest(PROTOCOL),
        "cases": cohort,
        "sha256": checksums,
    }


def verify(root, protocol, lock_path=LOCK):
    expected = read_json(lock_path)
    actual = snapshot(root, protocol)
    if expected != actual:
        for key in ("protocol", "protocol_sha256", "cases"):
            if actual[key] != expected[key]:
                raise ValueError(f"Input lock mismatch for {key} in {lock_path}")
        a, b = actual["sha256"], expected["sha256"]
        bad = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        raise ValueError(f"{len(bad)} files differ from {lock_path}, first entries: {bad[:5]}")
    return actual


def actions(root, cohort):
    """Expose the same action ID as the feature extractor for independent joins."""
    out = {}
    for task, cases in cohort.items():
        for case in cases:
            path = root / FRAMEWORK / "samples" / task / f"{case}.npz"
            with np.load(path, allow_pickle=False) as data:
                out[task, case] = str(data["action"].item())
    return out

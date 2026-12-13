"""Only consume primitive observations and measured image statistics."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parent
PROTOCOL = PACKAGE / "protocol.json"
OBSERVATIONS = Path("observations")
TRACKING = Path("tracking")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def required_files(cohort, protocol):
    """Enumerate the scoring inputs for the supplied task/case mapping."""
    items = [
        OBSERVATIONS / name
        for name in (
            "gate/gate_objects.csv",
            "gate/inventory.csv",
            "surfaces.csv",
            "semantics/semantic_inputs.json",
        )
    ]
    if "align" in cohort:
        items += [TRACKING / name for name in ("align/tcp.csv", "wrist/raw.csv", "wrist_left/raw.csv")]
    for task in cohort:
        sample_dir = OBSERVATIONS / "samples" / task
        for case in cohort[task]:
            items.extend(
                [sample_dir / f"{case}.npz", OBSERVATIONS / "phys_extra/traces" / task / f"{case}.npz"]
            )
            for view in protocol["visual"]["views"]:
                d = Path("streams") / task / case / view
                items.extend(d / f for f in ["verified.json", "v1.csv.gz", "mujoco.csv.gz"])
    return sorted(items)


def snapshot(root: Path, protocol: dict) -> dict:
    """Discover task directories and hash only files used for scoring."""
    base = root / OBSERVATIONS / "samples"
    cohort = {}
    for task in protocol["tasks"]:
        folder = base / task
        if folder.is_dir():
            cohort[task] = sorted(p.stem for p in folder.glob("*.npz"))
            if not cohort[task]:
                raise FileNotFoundError(f"Missing samples in {folder}")
    if not cohort:
        raise FileNotFoundError(f"No task inputs in {base}. Try python -m r2s_eval demo")
    # Hash independent inputs concurrently, preserving stable order.
    paths = required_files(cohort, protocol)
    with ThreadPoolExecutor(max_workers=8) as pool:
        checksums = dict(
            zip((p.as_posix() for p in paths), pool.map(digest, (root / p for p in paths)), strict=True)
        )
    return {
        "synthetic": (root / "SYNTHETIC").is_file(),
        "protocol": protocol["id"],
        "protocol_sha256": digest(PROTOCOL),
        "cases": cohort,
        "sha256": checksums,
    }


def verify(root, protocol, lock_path):
    expected = read_json(lock_path)
    actual = snapshot(root, protocol)
    if expected != actual:
        for key in ("protocol", "protocol_sha256", "cases", "synthetic"):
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
            path = root / OBSERVATIONS / "samples" / task / f"{case}.npz"
            with np.load(path, allow_pickle=False) as data:
                out[task, case] = str(data["action"].item())
    return out

"""Independent standard-library regression check. No scorer imports or aggregate inputs during scoring."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

REFERENCE = Path(__file__).resolve().parents[1] / "benchmarks/arx2-v1"
PRIMARY = [
    "gate_pass",
    "psnr_db",
    "ssim",
    "lpips_alex",
    "object_f1",
    "roi_ssim",
    "rgb_mae",
    "surface_f1_10mm",
    "tcp_mm",
    "width_mm",
    "target_motion_ade_mm",
    "outcome_agreement",
]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def matches(observed, expected, desc):
    if observed in ("", None) or expected in ("", None):
        ok = observed in ("", None) and expected in ("", None)
    else:
        ok = math.isclose(float(observed), float(expected), abs_tol=1e-7, rel_tol=0)
    require(ok, f"{desc}: observed {observed!r}, expected {expected!r}")


def compare(path, table, keys):
    ref = rows(REFERENCE / f"expected_{table}.csv")
    got = rows(path / ("cases.csv" if table == "cases" else "scorecard.csv"))
    data = {tuple(r[k] for k in keys): r for r in got}
    require(len(data) == len(got) == len(ref), f"Wrong record count for {table}")
    for row in ref:
        key = tuple(row[k] for k in keys)
        result = data.pop(key)
        for k, expected in row.items():
            if k not in keys:
                matches(result[k], expected, f"{key} {k}")
    return ref


def check(path):
    manifest = json.loads((path / "manifest.json").read_bytes())
    for name, sha in manifest["sha256"].items():
        require(Path(name).name == name, f"Unexpected artifact path {name}")
        require(hashlib.sha256((path / name).read_bytes()).hexdigest() == sha, f"Changed output {name}")
    expected = {"scorecard": 6, "cases": 120, "objects": 100, "views": 360, "paired_ci": 36}
    for table, n in expected.items():
        require(len(rows(path / f"{table}.csv")) == n, f"Wrong row count for {table}")
    cases = compare(path, "cases", ["task", "case", "version"])
    compare(path, "support", ["task", "version"])
    summary = json.loads((path / "scorecard.json").read_bytes())
    require(len(summary) == 6, "Wrong scorecard size")
    for row in rows(path / "scorecard.csv"):
        task, v = row["task"], row["version"]
        group = [r for r in cases if (r["task"], r["version"]) == (task, v)]
        (record,) = [r for r in summary if (r["task"], r["version"]) == (task, v)]
        require(len(group) == 20, f"Expected 20 cases in {task} {v}")
        for key in PRIMARY:
            val = fmean(float(r[key]) for r in group if r[key])
            output_key = "gate_pass_rate" if key == "gate_pass" else key
            matches(row[output_key], val, f"{task} {v} CSV {output_key}")
            matches(record[output_key], val, f"{task} {v} JSON {output_key}")
    require(sum(int(r["frames"]) for r in rows(path / "views.csv")) == 328116, "Frame count")
    require(sum(r["active_arms"] for r in summary if r["version"] == "V1") == 110, "Arm count")
    print("PASS: 120 episodes with version, 6 groups x 12 metrics, support counts and artifact hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    check(parser.parse_args().run)

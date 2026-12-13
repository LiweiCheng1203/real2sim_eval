"""Re-extract selected frozen ARX2 features on pro5000 into a new input directory.

Use the scenes_mujoco4 Python environment. The full-frame GPU ledgers and
unselected features are copied verbatim. This never renders or reruns an action.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "results"
FRAMEWORK = "framework_20261212"
PILOT = "motion_pilot_20261212"
LEDGERS = {f"streams/*/*/*/{name}": 180 for name in ("verified.json", "v1.csv.gz", "mujoco.csv.gz")}
FEATURES = {
    "gate": {f"{FRAMEWORK}/gate/gate_objects.csv": 1, f"{FRAMEWORK}/gate/inventory.csv": 1},
    "robot": {f"{FRAMEWORK}/phys_extra/traces/*/*.npz": 60},
    "semantic": {f"{FRAMEWORK}/semantics/semantic_inputs.json": 1},
    "motion": {
        f"{FRAMEWORK}/samples/*/*.npz": 60,
        f"{PILOT}/align/tcp.csv": 1,
        f"{PILOT}/wrist/raw.csv": 1,
        f"{PILOT}/wrist_left/raw.csv": 1,
    },
    "roi": {f"{FRAMEWORK}/surfaces.csv": 1},
}


def copy_inputs(src, dst, patterns):
    """Copy only required files, never link writable outputs to the archive."""
    for pattern, expected in patterns.items():
        files = sorted(src.glob(pattern))
        if len(files) != expected:
            raise ValueError(f"{src}/{pattern}: expected {expected} files, found {len(files)}")
        for p in files:
            if not p.is_file() or not p.stat().st_size:
                raise ValueError(f"Missing or empty input {p}")
            dest = dst / p.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)


def extract(parts, work):
    """Run legacy extractors in a private directory, retaining their assertions."""
    f, pilot = work / FRAMEWORK, work / PILOT
    scripts = REPO / "framework"
    paths = [scripts, scripts / "phys_extra", REPO, Path("/mnt/data/clw/scenes_mujoco4/align_v3/src")]
    env = dict(os.environ)
    env.pop("PYTHONOPTIMIZE", None)
    env.update(
        PYTHONPATH=os.pathsep.join(
            [str(p) for p in paths] + env.get("PYTHONPATH", "").split(os.pathsep)
        ),
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        F=str(f),
        B=str(f),
        PILOT=str(pilot),
        RESPONSE_OUT=str(f / "phys_extra"),
    )

    def run(*args, cwd=work, stdout=None, **extra):
        print("Running", *args, extra or "", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", *args], cwd=cwd, env={**env, **extra}, stdout=stdout, check=True
        )

    if "semantic" in parts:
        out = f / "semantics/semantic_inputs.json"
        out.parent.mkdir(parents=True)
        # --remote emits only validated feature JSON to stdout, without any SSH.
        with out.open("xb") as stream:
            run(scripts / "semantics/semantic.py", "--remote", stdout=stream)
        # Match the archival --collect serialization for byte-level verification.
        features = json.loads(out.read_bytes())
        out.write_text(json.dumps(features, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if "gate" in parts:
        # Both legacy helpers place files beside __file__. Isolate their copies.
        gate = f / "gate"
        gate.mkdir(parents=True)
        for name in ("probe_axis.py", "gate.py"):
            shutil.copyfile(scripts / "gate" / name, gate / name)
        run(gate / "probe_axis.py", cwd=gate)
        run("-c", "import gate, sys; gate.build_inputs(gate.Path(sys.argv[1]), None)", SOURCE, cwd=gate)
    if "robot" in parts:
        run(scripts / "phys_extra/response.py")
    if "motion" in parts:
        run(scripts / "measure.py")
        (pilot / "align").mkdir(parents=True)
        run(REPO / "motion_pilot/tcp_check.py")
        for side in ("left", "right"):
            run(REPO / "motion_pilot/wrist.py", ARM=side)
    if "roi" in parts:
        if "motion" not in parts:
            # surface.py cross-checks its raw ROI against the first sample.
            copy_inputs(SOURCE, work, {f"{FRAMEWORK}/samples/*/*.npz": 60})
        run(scripts / "surface.py")


def refresh(output, parts, ledgers=SOURCE):
    if os.path.lexists(output):
        raise FileExistsError(f"Choose a new --output directory: {output}")
    output = output.resolve()
    if output.is_relative_to(SOURCE.resolve()) or output.is_relative_to(REPO / ".git"):
        raise ValueError("Choose --output outside the existing results/ and .git/ directories")
    if REPO != Path("/mnt/data/clw/project/real2sim_eval").resolve():
        raise RuntimeError("Run from the mounted pro5000 project, whose extractors use absolute paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete inputs. Historical extractors also emit debug images
    # and exploratory tables; none of them become part of the scoring inputs.
    with tempfile.TemporaryDirectory(prefix=".refresh-", dir=output.parent) as tmp:
        work, inputs = Path(tmp) / "work", Path(tmp) / "inputs"
        work.mkdir()
        copy_inputs(ledgers, inputs, LEDGERS)
        # Feature extractors consume the original verified metadata. An alternate
        # image pass must refer to exactly the same streams and exposures.
        if ledgers.resolve() != SOURCE.resolve():
            for p in (inputs / "streams").glob("*/*/*/verified.json"):
                old = json.loads((SOURCE / p.relative_to(inputs)).read_bytes())
                new = json.loads(p.read_bytes())
                old.pop("result_sha256")
                new.pop("result_sha256")
                if old != new:
                    raise ValueError(f"Image inputs changed: {p}")
        for key in FEATURES.keys() - parts:
            copy_inputs(SOURCE, inputs, FEATURES[key])
        extract(parts, work)
        for key in parts:
            copy_inputs(work, inputs, FEATURES[key])
        output.mkdir()
        inputs.replace(output)
    print(f"Rebuilt {', '.join(sorted(parts))}. Scoring inputs: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory outside results/")
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["all"],
        help="all (default), or a comma/space-separated subset of " + ", ".join(FEATURES),
    )
    parser.add_argument(
        "--ledgers", type=Path, default=SOURCE, help="Root containing streams/ for a new image pass"
    )
    args = parser.parse_args()
    parts = {part.strip() for item in args.parts for part in item.split(",")}
    if parts == {"all"}:
        parts = set(FEATURES)
    elif not parts <= FEATURES.keys():
        parser.error(f"Unknown or mixed --parts: {sorted(parts)}")
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11+ without -O to keep all provenance checks enabled")
    refresh(args.output.expanduser(), parts, args.ledgers.expanduser())


if __name__ == "__main__":
    main()

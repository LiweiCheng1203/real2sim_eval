"""Paired Real2Sim evaluation. Start with the demo or provide your observations."""

import argparse
import csv
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import agreement, inputs, report, score, semantic


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        fields = agreement.PENDING_FIELDS if path.stem == "unresolved" else list(rows[0])
        out = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: int(x) if isinstance(x, bool) else x for k, x in row.items()})


def write_run(path, data, cfg, lock):
    for name, rows in data.items():
        table(path / (name + ".csv"), rows)
    if "scorecard" in data:
        inputs.save_json(path / "scorecard.json", data["scorecard"])
    inputs.save_json(path / "agreement.json", data["agreement"])
    inputs.save_json(path / "registry.json", agreement.registration(data, lock["protocol_sha256"]))
    inputs.save_json(path / "protocol.json", cfg)
    inputs.save_json(path / "inputs.json", lock)
    (path / "index.html").write_text(
        report.render(data, cfg, synthetic=lock["synthetic"]), encoding="utf-8"
    )
    inputs.save_json(
        path / "manifest.json",
        {
            "protocol": cfg["id"],
            "synthetic": lock["synthetic"],
            "utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "input_files": len(lock["sha256"]),
            "rows": {k: len(v) for k, v in data.items()},
            "source_sha256": {p.name: inputs.digest(p) for p in sorted(inputs.PACKAGE.glob("*.py"))},
            "sha256": {p.name: inputs.digest(p) for p in sorted(path.iterdir()) if p.is_file()},
        },
    )


def execute(args):
    cfg = inputs.read_json(inputs.PROTOCOL)
    if args.command == "lock":
        result = inputs.snapshot(args.input, cfg)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(args.output)
        return
    if args.command == "check":
        result = inputs.verify(args.input, cfg, args.lock)
        print(f"Verified {len(result['sha256'])} input files and protocol SHA-256")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = args.output or Path("runs") / stamp
    if os.path.lexists(dest):
        raise FileExistsError(f"Output exists. Choose a new --output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".r2s-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        if args.command == "demo":
            from .demo import generate

            root = stage / "demo-input"
            generate(root)
            result = inputs.snapshot(root, cfg)
        elif args.command == "agreement":
            doc = inputs.read_json(args.input)
            data = semantic.assess(doc, cfg["semantic"], cfg["versions"])
            result = dict(
                protocol=cfg["id"],
                protocol_sha256=inputs.digest(inputs.PROTOCOL),
                sha256={args.input.name: inputs.digest(args.input)},
                synthetic=doc.get("synthetic", False) is True,
            )
        else:
            root = args.input
            result = inputs.verify(root, cfg, args.lock) if args.lock else inputs.snapshot(root, cfg)
        if args.command != "agreement":
            data = score.calculate(root, cfg, result)
        if getattr(args, "registry", None):
            if inputs.read_json(args.registry) != agreement.registration(
                data, result["protocol_sha256"]
            ):
                raise ValueError(
                    "Changed event rules, cohort, grouping, reference or action in registry"
                )
        write_run(stage, data, cfg, result)
        dest.mkdir()
        stage.replace(dest)
    if result["synthetic"]:
        print("合成演示数据，仅供验证计算流程。")
    for row in data.get("scorecard", []):
        print(
            f"{row['task']:12} {row['version']:7}  门控 {row['gate_pass_n']:2}/{row['case_n']}  "
            f"物体 ADE 可测 {row['motion_cases']:2}/{row['case_n']}  "
            f"终局同判 {row['semantic_match_n']:2}/{row['semantic_n']}"
        )
    print(
        f"按任务、分组、事件和版本汇总 {len(data['agreement'])} 行，待解决 {len(data['unresolved'])} 条版本记录"
    )
    print((dest / "index.html").resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate synthetic inputs and run all metrics offline")
    demo.add_argument("--output", type=Path, help="New directory (default: runs/<UTC>)")
    events = sub.add_parser(
        "agreement", help="Compare registered interactions and outcomes from one JSON file"
    )
    events.add_argument("--input", type=Path, required=True, help="Semantic input JSON")
    events.add_argument("--output", type=Path, help="New directory (default: runs/<UTC>)")
    events.add_argument(
        "--registry", type=Path, help="Verify the pre-registered real cases and event rules"
    )
    for action, help_text in (
        ("run", "Score observations and publish a new local report"),
        ("check", "Verify a dataset against a saved lock"),
        ("lock", "Create a SHA-256 lock file for your inputs"),
    ):
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument("--input", type=Path, default=Path("data"), help="Dataset root (default: data)")
        if action == "run":
            cmd.add_argument(
                "--registry", type=Path, help="Verify pre-registered real cases and event rules"
            )
        if action != "lock":
            cmd.add_argument(
                "--lock", type=Path, required=action == "check", help="Previously saved input lock"
            )
        if action != "check":
            cmd.add_argument(
                "--output",
                type=Path,
                required=action == "lock",
                help="New lock file" if action == "lock" else "New directory (default: runs/<UTC>)",
            )
    try:
        execute(parser.parse_args())
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        print(f"r2s-eval: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

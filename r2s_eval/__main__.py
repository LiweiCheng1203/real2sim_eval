"""ARX2 paired Real2Sim evaluation. Run from a source checkout or portable package."""

import argparse
import csv
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import inputs, report, score


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: int(x) if isinstance(x, bool) else x for k, x in row.items()})


def write_run(path, data, cfg, lock):
    for name, rows in data.items():
        table(path / (name + ".csv"), rows)
    inputs.save_json(path / "scorecard.json", data["scorecard"])
    inputs.save_json(path / "protocol.json", cfg)
    inputs.save_json(path / "inputs.json", lock)
    (path / "index.html").write_text(report.render(data, cfg), encoding="utf-8")
    inputs.save_json(
        path / "manifest.json",
        {
            "protocol": cfg["id"],
            "utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "input_files": len(lock["sha256"]),
            "rows": {k: len(v) for k, v in data.items()},
            "source_sha256": {p.name: inputs.digest(p) for p in sorted(inputs.PACKAGE.glob("*.py"))},
            "sha256": {p.name: inputs.digest(p) for p in sorted(path.iterdir())},
        },
    )


def execute(args):
    cfg = inputs.read_json(inputs.PROTOCOL)
    root = args.input.resolve()
    if args.command == "lock":
        result = inputs.snapshot(root, cfg)
    else:
        result = inputs.verify(root, cfg, args.lock)
    n = sum(map(len, result["cases"].values()))
    print(f"{cfg['id']}  |  {n} 条成对轨迹  |  {len(result['sha256'])} 个输入文件", flush=True)
    if args.command == "check":
        print("输入清单、协议和文件 SHA-256 校验通过")
        return
    if args.command == "lock":
        # Never replace the packaged reference, or overwrite another dataset lock.
        import json

        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(args.output)
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = args.output or Path("runs") / stamp
    if os.path.lexists(dest):
        raise FileExistsError(f"Output exists. Choose a new --output directory: {dest}")
    data = score.calculate(root, cfg, result)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".r2s-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        write_run(stage, data, cfg, result)
        dest.mkdir()
        stage.replace(dest)
    for row in data["scorecard"]:
        print(
            f"{row['task']:12} {row['version']:7}  门控 {row['gate_pass_n']:2}/{row['case_n']}  "
            f"物体 ADE 可测 {row['motion_cases']:2}/{row['case_n']}  "
            f"终局同判 {row['semantic_match_n']:2}/{row['semantic_n']}"
        )
    print((dest / "index.html").resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action, help_text in (
        ("run", "Score all four dimensions and publish a new report"),
        ("check", "Verify input SHA-256 and protocol"),
        ("lock", "Record a new input snapshot for an intentional re-extraction"),
    ):
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument(
            "--input", type=Path, default=Path("results"), help="Input root (default: results)"
        )
        if action != "lock":
            cmd.add_argument(
                "--lock", type=Path, default=inputs.LOCK, help="Default: packaged ARX2 VAL lock"
            )
        if action != "check":
            cmd.add_argument(
                "--output",
                type=Path,
                required=action == "lock",
                help="New JSON file" if action == "lock" else "New directory (default: runs/<UTC>)",
            )
    try:
        execute(parser.parse_args())
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        print(f"r2s-eval: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Exercise the public CLI without relying on any external data."""

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CliTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.sample = self.base / "sample"
        self.call("demo", "--output", self.sample)
        self.data = self.sample / "demo-input"

    def call(self, *args, ok=True):
        proc = subprocess.run([sys.executable, "-m", "r2s_eval", *args], text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0 if ok else 1, proc.stderr)
        return proc

    def test_demo_lock_and_replay(self):
        self.assertIn("合成", (self.sample / "index.html").read_text(encoding="utf-8"))
        self.call("demo", "--output", self.sample, ok=False)
        lock = self.base / "inputs.lock.json"
        self.call("lock", "--input", self.data, "--output", lock)
        self.call("check", "--input", self.data, "--lock", lock)
        out = self.base / "replay"
        self.call("run", "--input", self.data, "--lock", lock, "--output", out)
        self.assertTrue(json.loads((out / "manifest.json").read_bytes())["synthetic"])
        self.assertEqual(
            (out / "scorecard.csv").read_bytes(), (self.sample / "scorecard.csv").read_bytes()
        )
        (self.data / "observations/surfaces.csv").write_bytes(b"broken")
        failure = self.call("check", "--input", self.data, "--lock", lock, ok=False)
        self.assertIn("surfaces.csv", failure.stderr)

    def test_single_task_needs_no_other_task_inputs(self):
        target = "shiguan"
        obs = self.data / "observations"
        for folder in [self.data / "streams", obs / "samples", obs / "phys_extra/traces"]:
            for task in folder.iterdir():
                if task.name != target:
                    shutil.rmtree(task)
        shutil.rmtree(self.data / "tracking")
        for path in obs.rglob("*.csv"):
            with path.open(newline="") as f:
                records = [row for row in csv.DictReader(f) if row["task"] == target]
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
        events = obs / "semantics/semantic_inputs.json"
        rows = json.loads(events.read_bytes())["cases"]
        events.write_text(json.dumps({"cases": [r for r in rows if r["task"] == target]}))
        out = self.base / "subset"
        self.call("run", "--input", self.data, "--output", out)
        results = json.loads((out / "scorecard.json").read_bytes())
        self.assertEqual([r["task"] for r in results], [target, target])

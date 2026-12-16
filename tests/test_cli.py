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
        doc = json.loads(events.read_bytes())
        doc["cases"] = [r for r in doc["cases"] if r["task"] == target]
        events.write_text(json.dumps(doc))
        out = self.base / "subset"
        self.call("run", "--input", self.data, "--output", out)
        results = json.loads((out / "scorecard.json").read_bytes())
        self.assertEqual([r["task"] for r in results], [target, target])

    def test_standalone_with_registered_reference_and_lost_replay(self):
        source = self.data / "observations/semantics/semantic_inputs.json"
        doc = json.loads(source.read_bytes())
        pending = self.base / "before"
        completed = self.base / "after"
        pre = self.base / "pre.json"
        pre.write_text(
            json.dumps(
                dict(
                    definitions=doc["definitions"],
                    cases=[{k: v for k, v in r.items() if k != "sim"} for r in doc["cases"]],
                )
            )
        )
        self.call("agreement", "--input", pre, "--output", pending)
        self.assertTrue(
            all(r["coverage"] == 0 for r in json.loads((pending / "agreement.json").read_bytes()))
        )
        registry = pending / "registry.json"
        del doc["cases"][0]["sim"]["V1"]
        source.write_text(json.dumps(doc))
        self.call("agreement", "--input", source, "--registry", registry, "--output", completed)
        self.assertEqual(registry.read_bytes(), (completed / "registry.json").read_bytes())
        for name in (
            "event_definitions.csv",
            "events.csv",
            "agreement.csv",
            "unresolved.csv",
            "index.html",
        ):
            self.assertTrue((completed / name).is_file())
        data = json.loads((completed / "agreement.json").read_bytes())
        verdicts = {r["version"]: r for r in data if r["event"] == "outcome" and r["task"] == "shiguan"}
        self.assertEqual(verdicts["V1"]["coverage"], 0.5)
        self.assertEqual(verdicts["V1"]["success_recall"], 0.0)
        self.assertEqual(verdicts["MuJoCo"]["decidable_n"], 2)
        self.assertEqual(verdicts["MuJoCo"]["common_n"], 1)
        # Full run accepts the same registry and preserves the independent denominator.
        dest = self.base / "joint"
        self.call("run", "--input", self.data, "--registry", registry, "--output", dest)
        score = json.loads((dest / "scorecard.json").read_bytes())[0]
        self.assertEqual(
            (score["semantic_n"], score["real_success_n"], score["success_agreement"]), (1, 1, 0)
        )
        doc["definitions"]["shiguan"]["outcome"]["window"] = "changed"
        source.write_text(json.dumps(doc))
        failure = self.base / "failure"
        self.assertIn(
            "registry",
            self.call(
                "agreement", "--input", source, "--registry", registry, "--output", failure, ok=False
            ).stderr,
        )
        self.assertFalse(failure.exists())

    def test_no_pending_rows_and_html_escaping(self):
        source = self.data / "observations/semantics/semantic_inputs.json"
        doc = json.loads(source.read_bytes())
        doc["cases"] = doc["cases"][-2:]
        doc["cases"][0]["group"] = "<unsafe>"
        source.write_text(json.dumps(doc))
        out = self.base / "clean"
        self.call("agreement", "--input", source, "--output", out)
        self.assertEqual(len((out / "unresolved.csv").read_text().splitlines()), 1)
        page = (out / "index.html").read_text()
        self.assertIn("&lt;unsafe&gt;", page)
        self.assertNotIn("<unsafe>", page)

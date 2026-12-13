"""Check that demo inputs exercise the same scoring path as user inputs."""

import tempfile
import unittest
from pathlib import Path

from r2s_eval import demo, inputs, score


class DemoTest(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo"
            demo.generate(root)
            cfg = inputs.read_json(inputs.PROTOCOL)
            data = score.calculate(root, cfg, inputs.snapshot(root, cfg))
            self.assertEqual(len(data["scorecard"]), 2 * len(cfg["tasks"]))
            self.assertEqual(len(data["views"]), len(data["cases"]) * len(cfg["visual"]["views"]))
            for row in data["scorecard"]:
                self.assertEqual(row["motion_cases"], 2)
                self.assertEqual(row["semantic_n"], 2)
                for column in score.METRICS:
                    self.assertIsNotNone(row[column], column)
            for row in data["cases"]:
                # Eight active samples, with position error growing by one or two mm per step.
                bias = 1 if (row["case"] == "demo-a") == (row["version"] == "V1") else 2
                self.assertAlmostEqual(row["target_motion_ade_mm"], 4.5 * bias)
                self.assertAlmostEqual(row["tcp_mm"], 4.5 * bias)
                self.assertAlmostEqual(row["width_mm"], bias)
                self.assertEqual(row["gate_pass"], bias == 1)
                self.assertEqual(row["outcome_agreement"], bias == 1)
            with self.assertRaises(FileExistsError):
                demo.generate(root)


if __name__ == "__main__":
    unittest.main()

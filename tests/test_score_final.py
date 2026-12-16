"""Cross-dimension contracts and paired-denominator tests."""

import copy
import tempfile
import unittest
from pathlib import Path

from r2s_eval import inputs, score


class IntegrationRules(unittest.TestCase):
    def setUp(self):
        self.cfg = inputs.read_json(inputs.PROTOCOL)
        self.keys = {("shiguan", "example-a"): "abc"}
        self.rows = [
            dict(
                task="shiguan",
                case="example-a",
                version=v,
                gate_action_sha256="abc",
                visual_action_sha256="abc",
                semantic_action_sha256="abc",
            )
            for v in self.cfg["versions"]
        ]
        self.objects = [
            dict(
                task="shiguan",
                case="example-a",
                object="tube",
                eligible=False,
                n_active=4,
                n_real=4,
                n_late=1,
                n_real_late=1,
                n_common=0,
                V1_mm=None,
                MuJoCo_mm=None,
            )
        ]

    def joined(self):
        return score.join(self.keys, self.cfg, {"synthetic": self.rows}, self.objects)

    def test_reject_bad_action_and_incomplete_pair(self):
        self.rows[0]["semantic_action_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.joined()
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            self.joined()

    def test_reject_duplicates(self):
        self.rows.append(copy.copy(self.rows[0]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.joined()

    def test_missing_does_not_score_zero(self):
        for row in self.joined():
            self.assertIsNone(row["target_motion_ade_mm"])
            self.assertEqual(row["active_frames"], 4)
            self.assertEqual(row["admitted_real_frames"], 0)
        self.assertIsNone(score.mean([None, None]))
        self.assertEqual(score.mean([None, 0, 2]), 1)
        with self.assertRaises(ValueError):
            score.mean([float("nan")])

    def test_resample_whole_pairs(self):
        def observation(case, value):
            return dict(case=case, **dict.fromkeys(score.METRICS.values(), value))

        boot = self.cfg["bootstrap"]
        a, b = (
            [observation("a", 2), observation("b", None)],
            [observation("a", 3), observation("b", None)],
        )
        for r in score.differences("shiguan", a, b, boot):
            self.assertEqual((r["n"], r["v1_minus_mujoco"], r["ci_low"], r["ci_high"]), (1, -1, -1, -1))
        a[1]["outcome_agreement"] = True
        result = list(score.differences("shiguan", a, b, boot))
        self.assertEqual(result[-1]["n"], 1)
        a[1]["tcp_mm"] = 1
        with self.assertRaisesRegex(ValueError, "support"):
            list(score.differences("shiguan", a, b, boot))

    def test_locked_input_detects_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in inputs.required_files({"shiguan": ["example-a"]}, self.cfg):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")
            lock = root / "test.json"
            inputs.save_json(lock, inputs.snapshot(root, self.cfg))
            inputs.verify(root, self.cfg, lock)
            (root / inputs.OBSERVATIONS / "surfaces.csv").write_bytes(b"y")
            with self.assertRaisesRegex(ValueError, "surfaces.csv"):
                inputs.verify(root, self.cfg, lock)


if __name__ == "__main__":
    unittest.main()

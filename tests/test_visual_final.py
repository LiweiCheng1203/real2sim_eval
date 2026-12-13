"""Small, CPU-only checks of the visual reduction and its input contract."""

import csv
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from r2s_eval import visual


class VisualTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(views=list(visual.VIEWS), surface_mm=10, roi_support="ids")
        self.case = self.root / "streams/align/example-a"
        # Deliberately use a different frame count for each view.
        for i, view in enumerate(visual.VIEWS):
            directory = self.case / view
            directory.mkdir(parents=True)
            n = i + 1
            meta = dict(
                task="align",
                case="example-a",
                cam=view,
                n=n,
                first_ms=10,
                last_ms=10 * n,
                sim={},
                result_sha256={},
            )
            for engine in visual.VERSIONS:
                src = "recorded_actions_sha256" if engine == "v1" else "action_sha256"
                meta["sim"][engine] = dict(
                    task="align",
                    case="example-a",
                    cam=view,
                    frames=n,
                    version=engine,
                    sim_time_error_ms=[0] * n,
                    provenance={src: "c" * 64},
                )
                path = directory / (engine + ".csv.gz")
                with gzip.open(path, "wt", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(visual.STREAM_COLUMNS)
                    for j in range(n):
                        # One perfect match, one large miss and an empty-both frame.
                        nr, ns, tp = [(1, 1, 1), (8, 2, 0), (0, 0, 0)][j]
                        writer.writerow([j, 10 * (j + 1), 0, n * 10, 0.4, 0.3, nr, ns, tp])
                meta["result_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            (directory / "verified.json").write_text(json.dumps(meta))
        self.region = self.root / "observations/surfaces.csv"
        self.region.parent.mkdir()
        self.region.write_text(
            "task,case,engine,support,ref_points,sim_points,roi_pixels,ssim,rgb_mae,p10,r10\n"
            "align,example-a,v1,rays,4,4,4,1,0,1,1\n"
            "align,example-a,v1,ids,4,2,4,0.5,7,1,0.5\n"
            "align,example-a,mujoco,ids,4,1,4,0.3,21,0,0\n"
        )

    def test_view_and_frame_weighting(self):
        episodes, details = visual.evaluate(self.root, self.cfg)
        self.assertEqual((len(episodes), len(details)), (2, 6))
        v1, mj = episodes
        self.assertEqual(v1["version"], "V1")
        self.assertEqual(v1["visual_action_sha256"], "c" * 64)
        self.assertEqual(mj["visual_action_sha256"], "c" * 64)
        self.assertEqual(v1["frames"], 6)
        self.assertEqual(v1["object_frames"], 5)
        self.assertAlmostEqual(v1["psnr_db"], 20)
        self.assertAlmostEqual(v1["object_f1"], (1 + 0.5 + 0.5) / 3)
        self.assertAlmostEqual(v1["surface_f1_10mm"], 2 / 3)
        self.assertEqual(v1["roi_ssim"], 0.5)
        self.assertEqual(mj["surface_f1_10mm"], 0)
        self.assertEqual(mj["rgb_mae"], 21)

    def test_corrupt_ledger(self):
        (self.case / "base_0/v1.csv.gz").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            visual.evaluate(self.root, self.cfg)

    def test_wrong_action(self):
        path = self.case / "base_0/verified.json"
        meta = json.loads(path.read_text())
        meta["sim"]["v1"]["provenance"]["recorded_actions_sha256"] = "a" * 64
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "recorded action"):
            visual.evaluate(self.root, self.cfg)

    def test_mismatched_frames(self):
        path = self.case / "base_0/verified.json"
        meta = json.loads(path.read_text())
        meta["sim"]["mujoco"]["sim_time_error_ms"] = [5]
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "timestamp"):
            visual.evaluate(self.root, self.cfg)

    def test_mismatched_reference(self):
        self.region.write_text(self.region.read_text().replace("ids,4,1,4", "ids,4,1,5"))
        with self.assertRaisesRegex(ValueError, "real ROI differs"):
            visual.evaluate(self.root, self.cfg)

    def test_threshold_label_cannot_change_independently_of_measurements(self):
        self.cfg["surface_mm"] = 20
        with self.assertRaisesRegex(ValueError, "10 mm"):
            visual.evaluate(self.root, self.cfg)


if __name__ == "__main__":
    unittest.main()

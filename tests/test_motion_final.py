"""Synthetic tests for real-only target tracking and paired displacement ADE."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from r2s_eval import motion

CFG = {
    "min_valid_frames": 5,
    "min_real_fraction": 0.5,
    "wrist_distance_lt_mm": 45,
    "wrist_time_le_ms": 20,
    "max_camera_disagreement_mm": 50,
}


def track(length, u=320, v=240):
    """Observed object with valid 3D position, colour, depth and mask support."""
    return np.tile([600.0, u, v, 0, 0, 0.5, 0.001, 150, 140, 120, 580], (length, 1))


class PairedMotion(unittest.TestCase):
    def test_relative_3d_error_only_on_shared_times(self):
        on = np.arange(6) > 0
        ref = track(6)
        ref[:, 3] = np.arange(6) * 0.01
        a, b = ref.copy(), ref.copy()
        a[:, 3] += 0.3
        b[:, 3] -= 0.1
        b[1:, 4:6] += [0.003, 0.004]
        a[1] = np.nan
        b[1, 3] = 10
        b[2] = np.nan
        a[2, 3] = -10
        row = motion._score(on, (ref, np.ones(6, bool), 0), (a, b), CFG)
        self.assertTrue(row["eligible"])
        self.assertEqual(row["n_visible_V1"], 4)
        self.assertEqual(row["n_visible_MuJoCo"], 4)
        self.assertEqual(row["n_common"], 3)
        self.assertAlmostEqual(row["V1_mm"], 0.0)
        self.assertAlmostEqual(row["MuJoCo_mm"], 5.0)

    def test_real_threshold_and_missing_sim_anchor(self):
        on = np.arange(11) > 0
        ref, b = track(11), track(11)
        b[0] = np.nan
        for n, expected in ((4, False), (5, True)):
            ok = np.arange(11) <= n
            row = motion._score(on, (ref, ok, 0), (ref, b), CFG)
            self.assertEqual(row["eligible"], expected)
            self.assertEqual(row["n_real"], n)
            self.assertEqual(row["n_common"], 0)
            self.assertIsNone(row["V1_mm"])
            self.assertIsNone(row["MuJoCo_mm"])

    def test_tube_stable_initial_depth_requires_three_samples(self):
        ts = np.arange(10) * 200
        f = np.stack([track(10, 270), track(10, 320), track(10, 480)], axis=1)
        f[0, 2, 6] = 0.05
        self.assertIsNone(motion._tube(f, ts >= 600, ts))
        r, ok, h = motion._tube(f, ts >= 800, ts)
        self.assertEqual(h, 0)
        self.assertTrue(ok[h])
        self.assertEqual(r[h, 5], 0.5)

    def test_wrist_sync_and_camera_disagreement(self):
        ts = np.arange(12) * 200
        on = ts >= 800
        f = track(12, 265, 369)[:, None, :]
        tcp = {i: (0.5, 265, 369, 35) for i in range(4, 12)}
        # Same ID locks near the starting block at the inclusive 20 ms boundary.
        wrist = [
            (i, 20, 4, 3500, 1, 3, 40, 150, 140, 120, x, 0, 0.5)
            for i, x in zip(range(4, 9), [0, 0, 0, 0.060, 0.040], strict=True)
        ]
        f[8, 0] = np.nan
        r, ok, _ = motion._align(f, 0, on, ts, tcp, wrist, CFG)
        self.assertFalse(ok[7])  # 60 mm disagreement with a valid head observation.
        self.assertTrue(ok[8])  # Only the wrist sees this time.
        self.assertAlmostEqual(r[8, 3], 0.040)
        cfg = dict(CFG, wrist_time_le_ms=19)
        _, ok, _ = motion._align(f, 0, on, ts, tcp, wrist, cfg)
        self.assertTrue(ok[7])
        self.assertFalse(ok[8])

    def test_cache_slot_order_and_inactive_arm(self):
        ts = np.arange(7) * 200
        active = np.column_stack([ts > 0, ts < 0])
        bowl, pestle = track(7), track(7, 295, 230)
        # Layout: two real instances, three V1 slots, three MuJoCo slots.
        features = np.stack([bowl, pestle, bowl, pestle, bowl, bowl, pestle, bowl], axis=1)
        features[1:, 6, 3] += 0.010
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example-b.npz"
            np.savez(
                path,
                ts=ts,
                active=active,
                feat=features,
                ids=[1, 3],
                prompts=["white bowl", "white pestle"],
            )
            bowl, pestle = motion._case(path, "grind_solid", {}, {}, CFG)
        self.assertEqual(bowl["object"], "mortar")
        self.assertEqual(bowl["n_active"], 0)
        self.assertFalse(bowl["eligible"])
        self.assertEqual(pestle["object"], "pestle")
        self.assertEqual(pestle["n_common"], 6)
        self.assertAlmostEqual(pestle["V1_mm"], 0)
        self.assertAlmostEqual(pestle["MuJoCo_mm"], 10)


if __name__ == "__main__":
    unittest.main()

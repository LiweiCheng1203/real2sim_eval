"""Small synthetic checks. No pretrained weights or optional imports required."""

import unittest

import numpy as np

from r2s_eval.pixels import instance_metrics, roi_metrics, surface_metrics, visible_cloud


class PixelMeasurements(unittest.TestCase):
    def test_split_tie_counts_once_and_id_permutations_do_not_matter(self):
        a = np.array([[17, 17, 999999, 999999]])
        b = np.array([[8, 9, 20, 20]])
        self.assertEqual(instance_metrics(a, b), {"n_ref": 2, "n_sim": 3, "tp": 2, "object_f1": 0.8})
        self.assertEqual(instance_metrics(b, a)["tp"], 2)
        self.assertEqual(instance_metrics(a, 3 * a)["object_f1"], 1)

    def test_missing_or_insufficient_overlap(self):
        a = np.zeros((2, 3), dtype=int)
        self.assertTrue(np.isnan(instance_metrics(a, a)["object_f1"]))
        self.assertEqual(instance_metrics(a, a + 1)["object_f1"], 0)
        self.assertEqual(instance_metrics([[1, 1, 1]], [[7, 0, 0]])["tp"], 0)
        with self.assertRaises(ValueError):
            instance_metrics(a, a - 1)

    def test_gray_ssim_and_channelwise_error(self):
        a = np.zeros((8, 9, 3), dtype=np.uint8)
        a[:, :, 0] = 255
        b = a[:, :, ::-1]
        result = roi_metrics(a, b, np.ones(a.shape[:2], bool))
        self.assertEqual(result["roi_pixels"], 72)
        self.assertAlmostEqual(result["ssim"], 1)
        self.assertAlmostEqual(result["rgb_mae"], 170)

    def test_window_uses_off_mask_pixels_and_reflects_edges(self):
        a = np.zeros((9, 9, 3), dtype=np.uint8)
        b = a.copy()
        b[1, 1] = 255
        mask = np.zeros((9, 9), bool)
        mask[0, 0] = True
        result = roi_metrics(a, b, mask)
        # Mirroring the upper-left corner includes the bright neighbor four times.
        mean = 4 * 255 / 49
        variance = 4 * 255**2 / 49 - mean**2
        expected = 2.55**2 / (mean**2 + 2.55**2) * 7.65**2 / (variance + 7.65**2)
        self.assertAlmostEqual(result["ssim"], expected)
        self.assertEqual(result["rgb_mae"], 0)
        with self.assertRaises(ValueError):
            roi_metrics(a, b, ~np.ones_like(mask))

    def test_cloud_uses_optical_z_and_independent_mask(self):
        z = np.array([[0.5, 0.2, 0.0, np.nan, 50.0]])
        rays = np.ones((*z.shape, 2))
        mask = np.array([[True, False, True, True, True]])
        np.testing.assert_array_equal(visible_cloud(z, rays, mask), [[500, 500, 500]])

    def test_distance_boundary_and_asymmetric_coverage(self):
        ref = [[0, 0, 0], [0, 0, 25]]
        sim = [[0, 0, 9], [0, 0, 10], [0, 0, 15]]
        scores = surface_metrics(ref, sim)
        self.assertAlmostEqual(scores["p10"], 1 / 3)
        self.assertAlmostEqual(scores["r10"], 1 / 2)
        self.assertAlmostEqual(scores["f10"], 0.4)
        self.assertEqual(surface_metrics(ref, [[10, 0, 0]])["f10"], 0)
        with self.assertRaises(ValueError):
            surface_metrics(ref, np.zeros((0, 3)))


if __name__ == "__main__":
    unittest.main()

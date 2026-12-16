"""Synthetic CPU checks for initialization, response and final-task agreement."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from r2s_eval import gate, robot, semantic


class GateTest(unittest.TestCase):
    def test_independent_worst_bodies_and_inclusive_penetration(self):
        cfg = dict(translation_mm=10, rotation_deg=5, penetration_mm=1)
        bodies = {
            "pestle": dict(
                displacement_mm=10, functional_angle_deg=0.5, rotation_deg=43, initial_penetration_mm=1
            ),
            "mortar": dict(
                displacement_mm=0, functional_angle_deg=5, rotation_deg=5, initial_penetration_mm=0
            ),
        }
        row = gate.static_checks(bodies, cfg)
        self.assertEqual(set(row["failures"]), {"mortar:rotation", "pestle:displacement"})
        self.assertEqual(row["position_mm_max"], 10)
        self.assertEqual(row["functional_angle_deg_max"], 5)
        self.assertEqual(row["penetration_mm_max"], 1)
        bodies["pestle"]["initial_penetration_mm"] = 1.001
        self.assertIn("pestle:penetration", gate.static_checks(bodies, cfg)["failures"])
        bodies["pestle"]["displacement_mm"] = float("nan")
        with self.assertRaises(ValueError):
            gate.static_checks(bodies, cfg)

    def test_expected_components_depend_on_annotation(self):
        ids = "white_rack|cup|decoration"
        row = dict(
            task="shiguan",
            case="demo-a",
            engine="v1",
            inventory=ids,
            rendered=ids,
            expected="white_rack",
        )
        self.assertEqual(gate.inventory_failures(row), ["extra:cup"])
        row["expected"] = "white_rack|cup"
        self.assertEqual(gate.inventory_failures(row), [])
        row["inventory"] = "white_rack"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            gate.inventory_failures(row)

    def test_custom_scope_and_multiplicity(self):
        row = dict(
            task="align",
            case="demo-b",
            engine="mujoco",
            expected="block|block",
            scope="block|peg",
            inventory="block|peg|table",
            rendered="block|peg",
        )
        self.assertEqual(gate.inventory_failures(row), ["missing:block", "extra:peg"])
        row["scope"] = "peg"
        with self.assertRaisesRegex(ValueError, "scope"):
            gate.inventory_failures(row)
        del row["expected"]
        with self.assertRaisesRegex(ValueError, "expected"):
            gate.inventory_failures(row)


def trace():
    data = {}
    for side in ("left", "right"):
        data[side + "_time"] = np.arange(4) / 30
        data[side + "_elapsed"] = np.array([False, True, True, True])
        data[side + "_real_open"] = np.array([70.0, 70.0, 75.0, 80.0])
        data[side + "_cmd_open"] = np.array([65.0, 80.0, 75.0, 60.0 if side == "right" else 80.0])
        tcp = np.zeros((4, 4, 3))
        tcp[1:, 1] = [3.0, 4.0, 0.0] if side == "left" else [2.0, 6.0, 3.0]
        tcp[2, 1] = 1000  # At exactly 75 mm the sample is outside both windows.
        data[side + "_tcp"] = tcp
        width = np.zeros((4, 4))
        width[:, 0] = [0.0, 0.0, 5.0, 10.0]
        width[:, 1] = [0.0, -2.0, 1000.0, 4.0]
        width[:, 2] = width[:, 0]
        data[side + "_width"] = width
    return data


class RobotTest(unittest.TestCase):
    def test_window_and_equal_arm_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "observations/phys_extra/traces/align"
            directory.mkdir(parents=True)
            np.savez(directory / "demo-a.npz", **trace())
            v1, mj = robot.evaluate(Path(tmp), {"active_width_mm": 75})
            self.assertEqual((v1["active_samples"], v1["active_arms"]), (3, 2))
            self.assertEqual(v1["tcp_mm"], (5 + 7) / 2)
            self.assertEqual(v1["width_mm"], (2 + (2 + 6) / 2) / 2)
            self.assertEqual((mj["tcp_mm"], mj["width_mm"]), (0, 0))
            for row in robot.evaluate(Path(tmp), {"active_width_mm": 60}):
                self.assertEqual(row["active_arms"], 0)
                self.assertIsNone(row["tcp_mm"])
                self.assertIsNone(row["width_mm"])

    def test_bad_time_or_origin(self):
        for key in ("left_time", "left_tcp"):
            t = trace()
            t[key][0] = 1
            with self.assertRaises(ValueError):
                robot.arm_errors(t, "left", 75)


class SemanticTest(unittest.TestCase):
    cfg = dict(received_pct=80, duration_s=0.15, path_mm=35, tray_pct=50, seat_count=2)

    def test_same_outer_rules(self):
        grind = dict(grind_s=0.15, grind_m=0.035, tray_fraction=0.5, pestle_return=False)
        self.assertTrue(semantic.success("grind_solid", grind, self.cfg))
        for k in ("grind_s", "grind_m", "tray_fraction"):
            self.assertFalse(semantic.success("grind_solid", {**grind, k: grind[k] * 0.99}, self.cfg))
        tube = dict(received_fraction=0.80, seated=True)
        self.assertTrue(semantic.success("shiguan", tube, self.cfg))
        self.assertFalse(semantic.success("shiguan", {**tube, "seated": False}, self.cfg))
        for n in (0, 1, 2):
            self.assertEqual(semantic.success("align", {"seat_count": n}, self.cfg), n == 2)

    def test_unknown_only_excludes_that_version_from_its_own_score(self):
        known = dict(
            task="shiguan",
            case="demo-a",
            version="V1",
            action_sha256="d" * 64,
            real_success=False,
            undetermined_reason="",
            features=dict(received_fraction=0.0, seated=True),
        )
        unknown = dict(known, version="MuJoCo", undetermined_reason="missing_event")
        del unknown["features"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "observations/semantics/semantic_inputs.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"cases": [known, unknown]}))
            a, b = semantic.evaluate(Path(tmp), self.cfg)
            self.assertFalse(a["sim_success"])
            self.assertIsNone(b["sim_success"])
            self.assertTrue(a["outcome_agreement"])
            self.assertEqual(a["confusion"], "TN")
            self.assertFalse(a["common"])
            self.assertIsNone(b["outcome_agreement"])
            self.assertIn("missing_event", b["semantic_reason"])
            unknown["action_sha256"] = "e" * 64
            path.write_text(json.dumps({"cases": [known, unknown]}))
            with self.assertRaises(ValueError):
                semantic.evaluate(Path(tmp), self.cfg)

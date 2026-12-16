"""Reference counts for the handoff's real–sim event and acceptance rules."""

import copy
import unittest

from r2s_eval import inputs, semantic

CFG = inputs.read_json(inputs.PROTOCOL)["semantic"]
RULE = dict(condition="in target after release", window="final hold", insufficient="occluded")
VERSIONS = ["V1", "MuJoCo"]


def side(value, action=None):
    entry = (
        dict(success=value, evidence="frames 12-16") if value is not None else dict(reason="occluded")
    )
    record = dict(events=dict(place=entry.copy(), outcome=entry.copy()))
    if action:
        record.update(action_sha256=action, physics_pass=True)
    return record


def example():
    cases = []
    for number, (real, sim) in enumerate(
        [
            (True, True),
            (False, False),
            (False, True),
            (True, False),
            (True, None),
            (None, True),
            (None, None),
            (False, None),
        ]
    ):
        action = f"{number:064x}"
        cases.append(
            dict(
                task="align",
                case=f"toy-{number}",
                group="validation",
                action_sha256=action,
                real=side(real),
                sim={"V1": side(sim, action), "MuJoCo": side(True, action)},
            )
        )
    del cases[4]["sim"]["V1"]
    return dict(definitions={"align": dict(place=RULE.copy(), outcome=RULE.copy())}, cases=cases)


def run(doc, gates=None):
    return semantic.assess(doc, CFG, VERSIONS, gates)


def summary(result, event="outcome", version="V1", group="validation"):
    return next(
        r
        for r in result["agreement"]
        if (r["event"], r["version"], r["group"]) == (event, version, group)
    )


class HandoffTest(unittest.TestCase):
    def test_denominators_and_independent_sides(self):
        data = run(example())
        a = summary(data)
        for k, expected in dict(
            case_n=8,
            decidable_n=4,
            tp=1,
            tn=1,
            fp=1,
            fn=1,
            real_unknown_n=2,
            sim_unknown_n=3,
            unresolved_n=2,
            real_success_n=3,
            real_failure_n=3,
            agreement=0.5,
            coverage=0.5,
            success_recall=1 / 3,
            failure_recall=1 / 3,
        ).items():
            self.assertEqual(a[k], expected, k)
        b = summary(data, version="MuJoCo")
        self.assertEqual((b["decidable_n"], b["common_n"], b["success_recall"]), (6, 4, 1))
        self.assertEqual({x["case"] for x in data["unresolved"]}, {"toy-4", "toy-7"})
        self.assertEqual(len(data["unresolved"]), 2)  # same case unresolved on two events
        both = next(x for x in data["events"] if x["case"] == "toy-6" and x["version"] == "V1")
        self.assertEqual((both["real_reason"], both["sim_reason"]), ("occluded", "occluded"))
        self.assertIsNone(both["agreement"])
        self.assertFalse(both["unresolved"])

    def test_physics_and_events_do_not_overwrite_terminal(self):
        doc = example()
        a = doc["cases"][0]["sim"]["V1"]
        a["events"]["place"]["success"] = False
        a.update(physics_pass=False, physics_reason="unphysical support")
        b = doc["cases"][1]["sim"]["V1"]
        del b["events"]["place"]
        gates = [
            dict(task="align", case="toy-0", version="MuJoCo", gate_pass=False, gate_failures="drift")
        ]
        data = run(doc, gates)
        self.assertEqual(summary(data)["tp"], 1)
        self.assertEqual(summary(data)["unresolved_n"], 3)
        self.assertEqual(summary(data, "place")["tp"], 0)
        self.assertEqual(summary(data, "place")["decidable_n"], 3)
        self.assertEqual(summary(data, "place")["fn"], 2)
        self.assertEqual(summary(data, version="MuJoCo")["unresolved_n"], 1)
        self.assertEqual(len(data["unresolved"]), 5)
        self.assertEqual([x["unresolved_n"] for x in data["acceptance"]], [4, 1])
        self.assertIn("drift", str(data["unresolved"]))
        self.assertIn("unphysical support", str(data["unresolved"]))

    def test_multiple_groups_no_decidable_pairs(self):
        doc = example()
        for i in (4, 5, 6):
            doc["cases"][i]["group"] = "test"
        data = run(doc)
        a = summary(data, group="test")
        self.assertEqual(a["case_n"], 3)
        self.assertEqual(a["coverage"], 0)
        self.assertIsNone(a["agreement"])
        self.assertEqual(a["success_recall"], 0)
        self.assertIsNone(a["failure_recall"])
        self.assertEqual(summary(data)["case_n"], 5)
        self.assertIsNone(summary(data, group="test", version="MuJoCo")["common_agreement"])

    def test_no_sim_and_unverified_physics(self):
        doc = example()
        doc["cases"] = doc["cases"][:2]
        doc["cases"][0]["sim"] = {}
        del doc["cases"][1]["sim"]["V1"]["physics_pass"]
        data = run(doc)
        a = summary(data)
        self.assertEqual((a["tn"], a["unresolved_n"], a["success_recall"]), (1, 2, 0))
        self.assertEqual(len(data["unresolved"]), 3)
        self.assertEqual(summary(data, version="MuJoCo")["decidable_n"], 1)

    def test_shared_feature_rule_on_real_and_sim(self):
        doc = example()
        doc["cases"] = doc["cases"][:1]
        row = doc["cases"][0]
        doc["definitions"]["align"]["outcome"]["rule"] = "features"
        for obj in (row["real"], *row["sim"].values()):
            obj["events"]["outcome"] = dict(features=dict(seat_count=2))
        row["sim"]["V1"]["events"]["outcome"]["features"]["seat_count"] = 1
        data = run(doc)
        self.assertEqual(summary(data)["fn"], 1)
        self.assertEqual(summary(data, version="MuJoCo")["tp"], 1)
        row["real"]["events"]["outcome"] = dict(success=True)
        with self.assertRaises(ValueError):
            run(doc)

    def test_reject_conflicting_or_incomplete_evidence(self):
        for change in [
            lambda d: d["cases"].append(copy.deepcopy(d["cases"][0])),
            lambda d: d["cases"][0]["sim"]["V1"].update(action_sha256="e" * 64),
            lambda d: d["definitions"]["align"]["place"].pop("window"),
            lambda d: d["definitions"]["align"].pop("place"),
            lambda d: d["cases"][0]["real"]["events"]["place"].update(success=1),
            lambda d: d["cases"][0]["real"]["events"]["place"].update(reason="ambiguous"),
            lambda d: d["cases"][0]["real"]["events"]["place"].update(success=None),
            lambda d: d["cases"][0]["sim"]["V1"].update(physics_pass=False),
            lambda d: d["cases"][0]["sim"]["V1"]["events"].update(undeclared=dict(success=True)),
        ]:
            with self.subTest(change=change), self.assertRaises((ValueError, KeyError)):
                doc = example()
                change(doc)
                run(doc)

    def test_insert_requires_target_and_stable_release(self):
        doc = example()
        doc["cases"] = doc["cases"][:1]
        doc["definitions"]["align"]["place"]["rule"] = "insert"
        row = doc["cases"][0]
        for side, entered, stable in [
            (row["real"], True, True),
            (row["sim"]["V1"], False, True),
            (row["sim"]["MuJoCo"], True, False),
        ]:
            side["events"]["place"] = dict(
                features=dict(entered_target=entered, stable_after_release=stable)
            )
        del row["sim"]["V1"]["events"]["place"]["features"]["stable_after_release"]
        data = run(doc)
        for v in VERSIONS:
            self.assertEqual(summary(data, "place", v)["fn"], 1)
        row["real"]["events"]["place"] = dict(reason="no view after release")
        self.assertIsNone(summary(run(doc), "place")["agreement"])

    def test_legacy_real_unknown_and_missing_method(self):
        row = dict(
            task="align",
            case="example",
            version="V1",
            action_sha256="a" * 64,
            real_success=None,
            real_undetermined_reason="obstructed",
            features=dict(seat_count=2),
            undetermined_reason="",
        )
        data = run(dict(cases=[row]))
        self.assertTrue(data["event_definitions"][0]["legacy"])
        self.assertEqual(len(data["events"]), 2)
        self.assertIsNone(data["events"][0]["agreement"])
        self.assertEqual(data["events"][1]["real_reason"], "obstructed")
        self.assertTrue(data["events"][1]["sim_reason"])
        self.assertEqual(data["unresolved"], [])
        row.update(real_success=False, real_undetermined_reason="")
        data = run(dict(cases=[row]))
        self.assertEqual(data["events"][0]["confusion"], "FP")
        self.assertEqual(summary(data, version="MuJoCo", group="all")["coverage"], 0)

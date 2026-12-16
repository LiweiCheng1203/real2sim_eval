"""Apply one registered event definition to the real recording and each replay."""

import json
import math
import re
from pathlib import Path

from . import agreement

_VERSIONS = ("V1", "MuJoCo")


def _number(value, upper=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"Invalid event value or threshold: {value!r}")
    return value


def success(task: str, features: dict, cfg: dict) -> bool:
    """Apply the same terminal predicate to any source with measured features."""
    if task == "shiguan":
        received = _number(features["received_fraction"], 1)
        if type(features["seated"]) is not bool:
            raise ValueError("seated must be boolean")
        return features["seated"] and received >= _number(cfg["received_pct"], 100) / 100
    if task == "grind_solid":
        # Returning the pestle is not required for the common task outcome.
        duration = _number(features["grind_s"])
        path = _number(features["grind_m"])
        fraction = _number(features["tray_fraction"], 1)
        return (
            duration >= _number(cfg["duration_s"])
            and path >= _number(cfg["path_mm"]) / 1000
            and fraction >= _number(cfg["tray_pct"], 100) / 100
        )
    if task == "align":
        seats, expected = features["seat_count"], cfg["seat_count"]
        if (
            type(seats) is not int
            or type(expected) is not int
            or not 0 <= seats <= 2
            or not 1 <= expected <= 2
        ):
            raise ValueError("Invalid seat count")
        return seats == expected
    raise ValueError(f"Unsupported task: {task}")


def _text(value, field, *, optional=False):
    if not isinstance(value, str) or (not value.strip() and not (optional and value == "")):
        raise ValueError(f"Expected text for {field}")
    return value


def _mapping(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for {field}")
    return value


def _legacy(records, versions, cfg):
    """Import the old terminal-only format without manufacturing any interactions."""
    cases = {}
    for r in records:
        key = r["task"], r["case"]
        version = r["version"]
        real = dict(success=r["real_success"], reason=r.get("real_undetermined_reason", ""))
        base = dict(
            task=key[0],
            case=key[1],
            group=r.get("group", "all"),
            action_sha256=r["action_sha256"],
            real={"events": {"outcome": real}},
        )
        case = cases.setdefault(key, dict(**base, sim={}))
        if any(case[k] != v for k, v in base.items()):
            raise ValueError(f"{key}: inconsistent real outcome, group or action")
        if version not in versions or version in case["sim"]:
            raise ValueError(f"{key}: invalid or duplicate semantic version {version!r}")
        reason = _text(r["undetermined_reason"], "undetermined_reason", optional=True)
        if "native" in r and (r["native"] is None) != bool(reason):
            raise ValueError(f"{key}: inconsistent archived simulation status")
        event = dict(reason=reason) if reason else dict(success=success(key[0], r["features"], cfg))
        case["sim"][version] = dict(
            action_sha256=r["action_sha256"],
            events={"outcome": event},
            physics_pass=r.get("physics_pass"),
            physics_reason=r.get("physics_reason", ""),
        )
    return list(cases.values())


def _definitions(doc, tasks, legacy):
    if legacy:
        # An existing binary label provides no information about the task's stages.
        return {
            t: {
                "outcome": dict(
                    rule="label",
                    condition="历史终局标签与协议中的仿真判据",
                    window="历史记录未登记",
                    insufficient="按原始缺测原因处理",
                )
            }
            for t in tasks
        }
    definitions = _mapping(doc["definitions"], "definitions")
    for t in tasks:
        rules = _mapping(definitions[t], t)
        if "outcome" not in rules or len(rules) < 2:
            raise ValueError(f"{t}: register interaction(s) and outcome")
        for event, d in rules.items():
            _text(event, "event")
            _mapping(d, event)
            for field in ("condition", "window", "insufficient"):
                _text(d[field], field)
            if d.get("rule", "label") not in ("label", "features", "insert") or (
                d.get("rule") == "features" and event != "outcome"
            ):
                raise ValueError(f"{t}/{event}: invalid rule")
    return definitions


def _read_side(side, task, rules, cfg):
    """Unknown, observed failure and absent records have distinct meanings."""
    if side is None:
        return {e: (None, "缺少整条记录", "") for e in rules}
    _mapping(side, task)
    missing = _text(side.get("undetermined_reason", ""), "undetermined_reason", optional=True)
    data = _mapping(side.get("events", {}), "events")
    if data.keys() - rules.keys() or (missing and data):
        raise ValueError(f"{task}: undeclared events or contradictory missing record")
    out = {}
    for event, rule in rules.items():
        if event not in data:
            out[event] = (None, missing or "缺少事件记录", "")
            continue
        entry = _mapping(data[event], event)
        reason = _text(entry.get("reason", ""), "reason", optional=True)
        evidence = _text(entry.get("evidence", ""), "evidence", optional=True)
        if reason:
            if entry.get("success") is not None or "features" in entry:
                raise ValueError(f"{event}: decision conflicts with missing evidence")
            result = None
        elif rule.get("rule") in ("features", "insert"):
            if "success" in entry or "features" not in entry:
                raise ValueError(f"{event}: expected features under shared predicate")
            features = _mapping(entry["features"], event)
            if rule["rule"] == "insert":
                entered = features["entered_target"]
                stable = features.get("stable_after_release")
                if type(entered) is not bool or (
                    (entered or stable is not None) and type(stable) is not bool
                ):
                    raise ValueError(f"{event}: expected observed insertion and release flags")
                result = entered and stable
            else:
                result = success(task, features, cfg)
        else:
            result = entry.get("success")
            if type(result) is not bool or "features" in entry:
                raise ValueError(f"{event}: expected boolean success or explicit reason")
        out[event] = (result, reason, evidence)
    return out


def _physics(sim, gate):
    reviewed = sim.get("physics_pass")
    note = _text(sim.get("physics_reason", ""), "physics_reason", optional=True)
    if reviewed is not None and type(reviewed) is not bool:
        raise ValueError("physics_pass must be boolean or null")
    if (reviewed is False and not note) or (reviewed is True and note):
        raise ValueError("Inconsistent physical review and reason")
    if reviewed is None and not note:
        note = "未提供物理核验记录"
    failure = None
    if gate is not None:
        failure = "" if gate["gate_pass"] else (gate["gate_failures"] or "静态门控未通过")
    return dict(physics_pass=reviewed, physics_reason=note, static_gate_failure=failure)


def _events(row, rules, cfg, versions, gates):
    t, c, h = row["task"], row["case"], row["action_sha256"]
    group = _text(row["group"], "group")
    if row["real"] is not None and _mapping(row["real"], "real").get("action_sha256", h) != h:
        raise ValueError(f"{t}/{c}: different real action SHA-256")
    real = _read_side(row["real"], t, rules, cfg)
    source = _text((row["real"] or {}).get("source", ""), "source", optional=True)
    sims = _mapping(row.get("sim", {}), "sim")
    if sims.keys() - set(versions):
        raise ValueError(f"{t}/{c}: unexpected simulation version")
    simulated, physics = {}, {}
    for v in versions:
        side = sims.get(v)
        if side is not None:
            side = _mapping(side, v)
            # A missing replay may have a reason but no receipt to hash.
            if side.get("action_sha256", None if side.get("events") else h) != h:
                raise ValueError(f"{t}/{c}/{v}: different action SHA-256")
        simulated[v] = _read_side(side, t, rules, cfg)
        physics[v] = _physics(side or {}, gates.get((t, c, v)))

    for event, (actual, real_reason, real_ref) in real.items():
        common = actual is not None and all(s[event][0] is not None for s in simulated.values())
        for v in versions:
            label, sim_reason, sim_ref = simulated[v][event]
            review = physics[v]
            issues = [sim_reason, review["physics_reason"], review["static_gate_failure"]]
            pending = " | ".join(filter(None, issues)) if actual is not None else ""
            decision = agreement.decision(actual, label)
            yield dict(
                task=t,
                group=group,
                case=c,
                version=v,
                event=event,
                action_sha256=h,
                real_success=actual,
                sim_success=label,
                real_reason=real_reason,
                sim_reason=sim_reason,
                real_source=source,
                real_evidence=real_ref,
                sim_evidence=sim_ref,
                confusion=decision,
                agreement=actual == label if decision else None,
                common=common,
                **review,
                unresolved=bool(pending),
                unresolved_reason=pending,
            )


def assess(doc, cfg, versions=_VERSIONS, gates=None):
    """Score the registered cohort, including cases with no simulation at all."""
    if not versions or len(set(versions)) != len(versions) or isinstance(versions, str):
        raise ValueError("Expected distinct simulation versions")
    for v in versions:
        _text(v, "version")
    records = _mapping(doc, "semantic input")["cases"]
    if not isinstance(records, list) or not records:
        raise ValueError("Missing semantic records")
    for row in records:
        _mapping(row, "case")
    legacy = "definitions" not in doc
    if legacy and not all("version" in r for r in records):
        raise ValueError("Missing shared event definitions")
    cases = _legacy(records, versions, cfg) if legacy else records
    tasks = sorted({_text(r["task"], "task") for r in cases})
    definitions = _definitions(doc, tasks, legacy)
    reviews = {(r["task"], r["case"], r["version"]): r for r in gates or []}
    events = []
    seen, actions = set(), set()
    for row in cases:
        key = row["task"], _text(row["case"], "case")
        action = _text(row["action_sha256"], "action_sha256")
        if key in seen or action.lower() in actions or not re.fullmatch("[0-9a-fA-F]{64}", action):
            raise ValueError(f"{key}: duplicate episode or invalid/reused action SHA-256")
        seen.add(key)
        actions.add(action.lower())
        events.extend(_events(row, definitions[key[0]], cfg, versions, reviews))
    rules = [
        dict(
            task=t,
            event=e,
            rule=d.get("rule", "label"),
            condition=d["condition"],
            window=d["window"],
            insufficient=d["insufficient"],
            legacy=legacy,
        )
        for t in tasks
        for e, d in definitions[t].items()
    ]
    return agreement.tables(events, rules)


def terminal(events):
    """Join only terminal outcomes to the other eleven episode metrics."""
    pending = {(r["task"], r["case"], r["version"]) for r in events if r["unresolved"]}
    return [
        dict(
            acceptance_pending=(r["task"], r["case"], r["version"]) in pending,
            task=r["task"],
            case=r["case"],
            version=r["version"],
            group=r["group"],
            real_success=r["real_success"],
            sim_success=r["sim_success"],
            outcome_agreement=r["agreement"],
            confusion=r["confusion"],
            common=r["common"],
            real_reason=r["real_reason"],
            sim_reason=r["sim_reason"],
            semantic_reason=" | ".join(filter(None, [r["real_reason"], r["sim_reason"]])),
            physics_pass=r["physics_pass"],
            physics_reason=r["physics_reason"],
            unresolved=r["unresolved"],
            unresolved_reason=r["unresolved_reason"],
            semantic_action_sha256=r["action_sha256"],
        )
        for r in events
        if r["event"] == "outcome"
    ]


def read(root: Path, cfg: dict, gates=None):
    path = root / "observations/semantics/semantic_inputs.json"
    return assess(json.loads(path.read_text(encoding="utf-8")), cfg, gates=gates)


def evaluate(root: Path, cfg: dict) -> list[dict]:
    return terminal(read(root, cfg)["events"])

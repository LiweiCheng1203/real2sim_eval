"""Count real–sim decisions. Keep acceptance issues separate from event verdicts."""

from collections import Counter, defaultdict

PENDING_FIELDS = ("task", "group", "case", "version", "action_sha256", "events", "reasons")


def ratio(num, den):
    return num / den if den else None


def decision(real, sim):
    if real is None or sim is None:
        return ""
    if real:
        return "TP" if sim else "FN"
    return "FP" if sim else "TN"


def summarize(rows):
    """One row per registered case for one method, task, group and event."""
    counts = Counter(r["confusion"] for r in rows)
    n = len(rows)
    known = sum(counts[k] for k in ("TP", "TN", "FP", "FN"))
    pos = sum(r["real_success"] is True for r in rows)
    neg = sum(r["real_success"] is False for r in rows)
    shared = [r["agreement"] for r in rows if r["common"]]
    return dict(
        case_n=n,
        tp=counts["TP"],
        tn=counts["TN"],
        fp=counts["FP"],
        fn=counts["FN"],
        real_unknown_n=n - pos - neg,
        sim_unknown_n=sum(r["sim_success"] is None for r in rows),
        real_success_n=pos,
        real_failure_n=neg,
        decidable_n=known,
        coverage=ratio(known, n),
        agreement=ratio(counts["TP"] + counts["TN"], known),
        success_recall=ratio(counts["TP"], pos),
        failure_recall=ratio(counts["TN"], neg),
        common_n=len(shared),
        common_agreement=ratio(sum(shared), len(shared)),
        unresolved_n=sum(r["unresolved"] for r in rows),
        physics_unknown_n=sum(r["physics_pass"] is None for r in rows),
        physics_failed_n=sum(r["physics_pass"] is False for r in rows),
        static_gate_failed_n=(
            sum(bool(r["static_gate_failure"]) for r in rows)
            if any(r["static_gate_failure"] is not None for r in rows)
            else None
        ),
    )


def tables(events, definitions):
    """Do not count a trajectory twice if several interactions need review."""
    groups = defaultdict(list)
    pending = defaultdict(list)
    for r in events:
        key = r["task"], r["group"], r["version"]
        groups[(*key, r["event"])].append(r)
        if r["unresolved"]:
            pending[(*key, r["case"])].append(r)
    stats = [
        dict(task=t, group=g, version=v, event=e, **summarize(rows))
        for (t, g, v, e), rows in groups.items()
    ]
    issues = []
    for (task, group, version, case), rows in pending.items():
        issues.append(
            dict(
                task=task,
                group=group,
                case=case,
                version=version,
                action_sha256=rows[0]["action_sha256"],
                events=" | ".join(r["event"] for r in rows),
                reasons=" | ".join(
                    dict.fromkeys(
                        reason
                        for r in rows
                        for reason in (r["sim_reason"], r["physics_reason"], r["static_gate_failure"])
                        if reason
                    )
                ),
            )
        )
    # Physical review applies to the entire replay. Count it once per registered case.
    by_group = Counter(key[:3] for key in pending)
    acceptance = [
        {
            **{
                k: r[k]
                for k in (
                    "task",
                    "group",
                    "version",
                    "case_n",
                    "physics_unknown_n",
                    "physics_failed_n",
                    "static_gate_failed_n",
                )
            },
            "unresolved_n": by_group[r["task"], r["group"], r["version"]],
        }
        for r in stats
        if r["event"] == "outcome"
    ]
    return dict(
        agreement=stats,
        events=events,
        acceptance=acceptance,
        unresolved=issues,
        event_definitions=definitions,
    )


def registration(data, protocol_hash):
    """Freeze the Real side without depending on the availability of any simulation."""
    real = {}
    for r in data["events"]:
        key = r["task"], r["group"], r["case"], r["event"]
        real[key] = {
            k: r[k]
            for k in (
                "task",
                "group",
                "case",
                "event",
                "action_sha256",
                "real_success",
                "real_reason",
                "real_source",
                "real_evidence",
            )
        }
    return dict(
        protocol_sha256=protocol_hash,
        definitions=sorted(data["event_definitions"], key=lambda d: (d["task"], d["event"])),
        reference=[real[key] for key in sorted(real)],
    )

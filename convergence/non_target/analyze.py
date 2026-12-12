"""Paired non-target observable motion trial and native-state negative controls."""

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
PAIRS = {
    "align": [("board", "wooden shape sorting board", 3000), ("cup", "paper cup", 800)],
    "grind_solid": [
        ("rest", "white bowl", 400),
        ("tray", "white square tray", 800),
        ("rack", "yellow test tube rack", 2500),
    ],
    "shiguan": [
        ("white_rack", "white holder", 1800),
        ("yellow_rack", "yellow test tube rack", 2500),
        ("cup", "plastic cup", 800),
        ("tube_left", "test tube", 400),
        ("tube_middle", "test tube", 400),
    ],
}


def save(name, rows):
    with (ROOT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: (round(float(v), 5) if np.isfinite(v) else "")
                    if isinstance(v, (float, np.floating))
                    else v
                    for k, v in r.items()
                }
            )


def valid(r, rel):
    a, u, v, x, y, z, s, n = r.T
    return (
        (a >= max(35, rel * a[0]))
        & (a < 6 * a[0])
        & (n >= 0.4 * a)
        & (0.15 < z)
        & (z < 0.90)
        & (s < 0.04)
        & np.isfinite(r).all(axis=1)
    )


def scalar(x, fn=np.mean):
    return fn(x) if len(x) else np.nan


def norm(a):
    return np.linalg.norm(a, axis=-1)


def avg(a):
    a = np.array(list(a), float)
    return scalar(a[np.isfinite(a)])


def tracks():
    for path in sorted((ROOT / "samples").glob("*/*.npz")):
        t, c = path.parent.name, path.stem
        with np.load(path) as z, np.load(ROOT / "states" / t / path.name) as s:
            for name in ("ix", "v1", "mj"):
                assert np.array_equal(z[name], s[name])
            n, k = len(z["ids"]), len(z["v1"])
            f = z["feat"].astype(float)
            assert k == len(PAIRS[t])
            for j, (name, prompt, minarea) in enumerate(PAIRS[t]):
                a, u, v = f[0, :n, :3].T
                ok = (z["prompts"] == prompt) & (a >= 35)
                if t == "grind_solid" and name == "rest":
                    ok &= (u < 260) & (v > 160)
                if t == "align" and name == "cup":
                    ok &= (u < 290) & (v < 280)
                if t == "shiguan" and name.startswith("tube"):
                    options = np.flatnonzero(ok & (a > 400) & (u < 425))
                    assert len(options) == 2
                    ok = np.arange(n) == options[u[options].argsort()[j - 3]]
                    assert np.all(
                        f[0, [n + 3, n + k + 3], 1] < f[0, [n + 4, n + k + 4], 1]
                    )
                if t == "shiguan" and name == "cup" and c == "P090":
                    ok[:] = False
                link = np.flatnonzero(ok)
                u0 = link.item() if len(link) == 1 else None
                tr = f[:, u0] if u0 is not None else np.zeros_like(f[:, 0])
                x = f[:, [n + j, n + k + j]]
                flags = s["free"][[j, k + j]]
                state = s["motion"][:, [j, k + j]]
                data = dict(
                    task=t,
                    case=c,
                    obj=name,
                    prompt=prompt,
                    sam_id=int(z["ids"][u0]) if u0 is not None else "",
                    v1_id=z["v1"][j],
                    mj_id=z["mj"][j],
                    v1_free=flags[0],
                    mj_free=flags[1],
                    both_free=int(np.all(flags == 1)),
                    n=len(tr) - 1,
                    init_area=tr[0, 0],
                    minarea=minarea,
                    initial_candidates=len(link),
                    initial_active=int(z["active"][0].any()),
                )
                yield data, tr, x, state, flags


def run():
    windows = []
    controls = defaultdict(list)
    ctrlrows = []
    disrupt = []
    noise = []
    for base, r, x, state, flags in tracks():
        real = (r[:, 3:6] - r[0, 3:6]) * 1000
        sim = (x[:, :, 3:6] - x[0, :, 3:6]) * 1000
        n = base["n"]
        t = base["task"]
        for rel in (0.15, 0.50, 0.70, 0.85):
            ok = valid(r, rel)
            a_ok = int(r[0, 0] >= base["minarea"])
            ok &= ok[0] & bool(a_ok)
            ok[0] = False
            both = ok.copy()
            for j, k in enumerate(("v1", "mj")):
                h = valid(x[:, j], rel)
                h &= h[0]
                h[0] = False
                both &= h
                if flags[j] < 0:
                    continue
                mm = state[:, j, 0]
                deg = state[:, j, 1]
                visible = norm(sim[:, j])
                eligible = h.sum() >= 5 and 2 * h.sum() >= n
                if not eligible:
                    continue
                mask = (mm < 1.0) & (deg < 1.0) & h
                ctrlrows.append(
                    {
                        **base,
                        "rel": rel,
                        "version": k,
                        "free": flags[j],
                        "obs": h.sum(),
                        "active_state_max": mm.max(),
                        "active_rot_max": deg.max(),
                        "render_max": visible[h].max(),
                        "quiet": mask.sum(),
                        "quiet_gt20": ((visible > 20) & mask).sum(),
                        "quiet_gt10": ((visible > 10) & mask).sum(),
                        "quiet_peak": scalar(visible[mask], np.max),
                    }
                )
                for group, select in [
                    ("fixed", h & (flags[j] == 0)),
                    ("quiet_free", mask & (flags[j] == 1)),
                    ("quiet_all", mask),
                ]:
                    if select.any():
                        controls[rel, group].append(visible[select])
                # Episodes with persistent displacement in the motion state vs points.
                for tau in (5, 10, 20, 30, 50):
                    for runlength in (1, 3):

                        def over(z):
                            return (
                                np.convolve(
                                    (z > tau).astype(int),
                                    np.ones(runlength, dtype=int),
                                    mode="valid",
                                ).max()
                                >= runlength
                            )

                        disrupt.append(
                            (
                                rel,
                                t,
                                k,
                                flags[j],
                                tau,
                                runlength,
                                over(mm[1:]),
                                over(np.where(h, visible, 0)[1:]),
                            )
                        )
            rec = {
                **base,
                "rel": rel,
                "area_ok": a_ok,
                "real_valid": int(ok.sum()),
                "common": int(both.sum()),
                "eligible": int(both.sum() >= 5 and 2 * both.sum() >= n),
            }
            rec["first_center_sep_v1_px"] = (
                norm(x[0, 0, 1:3] - r[0, 1:3]) if a_ok else np.nan
            )
            rec["first_center_sep_mj_px"] = (
                norm(x[0, 1, 1:3] - r[0, 1:3]) if a_ok else np.nan
            )
            rec["real_max"] = scalar(norm(real[both]), np.max)
            rec["real_ade_if_frozen"] = scalar(norm(real[both]))
            for j, k in enumerate(("v1", "mj")):
                rec[k + "_ade"] = scalar(norm(sim[both, j] - real[both]))
                rec[k + "_native_peak"] = state[:, j, 0].max()
                rec[k + "_render_peak"] = scalar(norm(sim[both, j]), np.max)
            windows.append(rec)
    save("windows", windows)
    save("state_windows", ctrlrows)
    for (rel, group), rows in sorted(controls.items()):
        a = np.concatenate(rows)
        noise.append(
            dict(
                rel=rel,
                group=group,
                windows=len(rows),
                n=len(a),
                median=np.median(a),
                p95=np.quantile(a, 0.95),
                p99=np.quantile(a, 0.99),
                max=a.max(),
                gt10=(a > 10).sum(),
                gt20=(a > 20).sum(),
                gt50=(a > 50).sum(),
                windows_gt10=sum(np.max(b) > 10 for b in rows),
                windows_gt20=sum(np.max(b) > 20 for b in rows),
            )
        )
    save("quiet", noise)
    rollup = []
    for rel in (0.15, 0.50, 0.70, 0.85):
        for task in (*PAIRS, "all"):
            for free in (0, 1):
                den = [
                    d
                    for d in windows
                    if d["rel"] == rel
                    and (task == "all" or task == d["task"])
                    and (not free or d["both_free"])
                ]
                ok = [d for d in den if d["eligible"]]
                covered = {(d["task"], d["case"]) for d in ok}

                def macro(metric):
                    return avg(
                        avg(d[metric] for d in ok if key == (d["task"], d["case"]))
                        for key in sorted(covered)
                    )

                rollup.append(
                    dict(
                        rel=rel,
                        task=task,
                        free_only=free,
                        slots=len(den),
                        anchor_area_ok=sum(d["area_ok"] for d in den),
                        windows=len(ok),
                        episodes=len(covered),
                        frames=sum(d["n"] for d in den),
                        common=sum(d["common"] for d in ok),
                        frozen=macro("real_ade_if_frozen"),
                        v1_ade=macro("v1_ade"),
                        mj_ade=macro("mj_ade"),
                    )
                )
    save("summary", rollup)
    confusion = defaultdict(lambda: np.zeros(4, dtype=int))
    for rel, t, k, free, tau, steps, truth, pred in disrupt:
        for scope in ("all", "free" if free else "fixed"):
            confusion[rel, scope, tau, steps][2 * int(truth) + int(pred)] += 1
    from_matrix = []
    for (rel, scope, tau, steps), (tn, fp, fn, tp) in sorted(confusion.items()):
        from_matrix.append(
            dict(
                rel=rel,
                scope=scope,
                tau=tau,
                steps=steps,
                n=tn + fp + fn + tp,
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                positive_precision=tp / (tp + fp) if tp + fp else np.nan,
                positive_recall=tp / (tp + fn) if tp + fn else np.nan,
            )
        )
    save("detector", from_matrix)
    assert len(windows) == 800


if __name__ == "__main__":
    run()

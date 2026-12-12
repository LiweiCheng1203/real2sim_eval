"""Reconstruct the frozen real trajectory protocol and verify against archived scores.
No simulation feature, label, or source outcome participates in tracking.
"""

from pathlib import Path
from collections import defaultdict
import sys, os
import numpy as np

D = Path(__file__).resolve().parent
B = D.parent / "framework_20261212"
P = D.parent / "motion_pilot_20261212"
sys.path[:0] = [str(P), str(B)]
os.environ.update(B=str(B), F=str(B), PILOT=str(P))
from baseline import table, save, T, O, active, good, track, qualifies
from align_relink import estimate
from compare import use_wrist
from grind.recover import recover
from tube.trial import first_anchor, continuity

if not __debug__:
    raise ValueError("Do not run with -O")
ENG = ("V1", "MJ")


def dist(a):
    return np.linalg.norm(a, axis=-1)


def windows(group, rows):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in group)].append(r)
    return by


def mean_by_case(rows, fields):
    groups = windows(["case"], rows)
    return np.array(
        [
            np.nanmean([[r[k] for k in fields] for r in g], axis=0)
            for g in groups.values()
        ]
    )


def summary(rows, keys, fields):
    out = []
    for items, g in windows(keys, rows).items():
        a = mean_by_case(g, fields)
        out.append(
            dict(
                **dict(zip(keys, items)),
                cases=len(a),
                windows=len(g),
                frames=sum(r["frames"] for r in g),
                **dict(zip(fields, np.nanmean(a, axis=0).round(6))),
            )
        )
    return out


def reconstruct(t, z, q, on):
    h = 0
    r = track(t, q, z)
    ok = good(r) & good(r)[0]
    if t == "shiguan":
        r = continuity(z, r)[0]
        ok = good(r)
        if not ok[0]:
            a, _ = first_anchor(track(t, q, z), on, z["ts"])
            if a is not None:
                r[0, 3:6] = a
                ok[0] = True
        ok &= ok[0]
    elif t == "grind_solid" and q == 0:
        r, ok, _ = recover(dict(z))
    elif t == "align":
        seed = estimate(z, q)
        if seed is None:
            return np.zeros_like(on), np.full((len(on), 3), np.nan), 0
        h = seed["seed"]
        r = seed["r"].copy()
        ok = seed["ok"].copy()
        side = O[t][q]
        tcp = z["tcp" + side]
        conflict = (
            (tcp[:, 5] <= 40)
            & (dist(tcp[:, 3:5] - r[:, 1:3]) < 25)
            & (abs(tcp[:, 2] - r[:, 5]) > 0.065)
        )
        keys = "i delta_ms id area valid_frac mad dist_mm r g b x y z".split()
        rows = [dict(zip(keys, x)) for x in z["wrist" + side]]
        ids, xyz, _ = use_wrist(rows, r[h], z["ts"], on, 45)
        both = ok[ids] & (dist(r[ids, 3:6] - xyz) > 0.05)
        ok &= ~(on & conflict)
        r[ids, 3:6] = xyz
        ok[ids] = ~both
    if on[h] or not ok[h]:
        ok[:] = False
    return ok, (r[:, 3:6] - r[h, 3:6]) * 1000, h


def get_observations():
    allrows = [r for r in table(P / "trajectories.csv") if r["mode"] == "strict"]
    refs = windows(["task", "case", "object"], allrows)
    win = {
        (r["task"], r["case"], r["object"]): r
        for r in table(P / "windows.csv")
        if r["mode"] == "strict"
    }
    val = []
    fit = []
    audit = []
    for role in ["fit", "val"]:
        root = D / "fit" / "fit" if role == "fit" else B / "samples"
        for t in T:
            fs = sorted((root / t).glob("*.npz"))
            assert len(fs) == (30 if role == "fit" else 20)
            for f in fs:
                c = f.stem
                with np.load(f) as zf:
                    z = dict(zf)
                if role == "fit":
                    assert not (B / "samples" / t / f.name).exists()
                else:
                    tmp = D / "fit" / "val" / t / f.name
                    if tmp.exists():
                        with np.load(tmp) as chk:
                            for key in (
                                "ids",
                                "ts",
                                "action",
                                "ix",
                                "active",
                                "prompts",
                            ):
                                assert np.array_equal(z[key], chk[key])
                            assert np.allclose(
                                chk["feat"],
                                z["feat"][:, : len(z["ids"])],
                                equal_nan=True,
                            )
                            z.update({k: chk[k] for k in chk if k not in z})
                for q, o in enumerate(O[t]):
                    key = t, c, o
                    on = active(t, q, z)
                    ix = np.flatnonzero(on)
                    if not len(ix):
                        continue
                    checked = role == "fit" or tmp.exists()
                    if checked:
                        ok, delta, h = reconstruct(t, z, q, on)
                    if role == "val":
                        ref = refs[key]
                        r = win[key]
                        assert np.array_equal(ix, [int(a["i"]) for a in ref])
                        v = np.array([a["source"] != "missing" for a in ref])
                        if checked:
                            assert np.array_equal(v, ok[ix]), (
                                key,
                                v.sum(),
                                ok[ix].sum(),
                            )
                            np.testing.assert_allclose(
                                dist(delta[ix[v]]),
                                [
                                    float(a["real_mm"])
                                    for a in ref
                                    if a["source"] != "missing"
                                ],
                                atol=1e-3,
                            )
                        h = int(r["anchor"])
                        # Recheck zero point without relying on accepted active samples.
                        if t == "shiguan":
                            raw = track(t, q, z)
                            center = (
                                raw[0, 3:6]
                                if good(raw)[0]
                                else first_anchor(raw, on, z["ts"])[0]
                            )
                        elif t == "align":
                            center = estimate(z, q)["r"][h, 3:6]
                        else:
                            center = track(t, q, z)[0, 3:6]
                        delta = np.full((len(on), 3), np.nan)
                        delta[ix] = 1000 * (
                            np.array(
                                [
                                    [float(a[k + "_m"] or "nan") for k in "xyz"]
                                    for a in ref
                                ]
                            )
                            - center
                        )
                        ok = np.isfinite(delta).all(axis=1)
                        assert int(r["ref"]) == ok.sum()
                        if np.any(ok):
                            np.testing.assert_allclose(
                                dist(delta[ok]),
                                [
                                    float(a["real_mm"])
                                    for a in ref
                                    if a["source"] != "missing"
                                ],
                                atol=1e-6,
                            )
                    valid = ok & on
                    a = dict(split=role, task=t, case=c, object=o)
                    late = np.array_split(ix, 3)[-1]
                    passed = qualifies(valid.sum(), len(ix))
                    audit.append(
                        dict(
                            **a,
                            active=len(ix),
                            ref=valid.sum(),
                            passed=int(passed),
                            scored=int(passed) * valid.sum(),
                            late=ok[late].sum(),
                            late_n=len(late),
                            anchor=h,
                            extraction_check=int(role == "val" and checked),
                        )
                    )
                    if role == "val" or passed:
                        rec = dict(**a, q=q, ix=ix, valid=valid, delta=delta, anchor=h)
                        if role == "val":
                            val.append(dict(**rec, z=z, received=ref))
                        else:
                            fit.append(rec)
    save(D / "reference.csv", audit)
    groups = []
    for (role, t), g in windows(["split", "task"], audit).items():
        groups.append(
            dict(
                split=role,
                task=t,
                cases=sum(
                    any(a["passed"] for a in x) for x in windows(["case"], g).values()
                ),
                slots=len(g),
                **{
                    k: sum(a[k] for a in g)
                    for k in ("active", "ref", "scored", "passed", "late", "late_n")
                },
            )
        )
    save(D / "reference_summary.csv", groups)
    assert (
        len(val) == 91
        and sum(len(a["ix"]) for a in val) == 6254
        and len({(a["task"], a["case"]) for a in audit if a["extraction_check"]}) == 4
    )
    return fit, val


def rotation(q):
    x, y, z, w = q.T
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)


def measure_sim(g):
    z = g["z"]
    t, c, q, h = g["task"], g["case"], g["q"], g["anchor"]
    k = len(z["ids"])
    L = (z["feat"].shape[1] - k) // 2
    with np.load(D / "body" / t / (c + ".npz")) as states:
        assert str(states["action"]) == str(z["action"]) and np.array_equal(
            states["ts"], z["ts"]
        )
        A = states["cam"]
        world = states["world"]
    for b, e in enumerate(ENG):
        x = z["feat"][:, k + b * L + q]
        ok = good(x) & good(x)[h]
        delta = (x[:, 3:6] - x[h, 3:6]) * 1000
        delta[~ok] = np.nan
        err = dist(delta - g["delta"])
        np.testing.assert_allclose(
            err[g["ix"]],
            [float(a[e + "_mm"] or "nan") for a in g["received"]],
            equal_nan=True,
            atol=1e-6,
        )
        pose = world[b, q]
        R = rotation(pose[:, 3:])
        anchor = (x[h, 3:6] - A[:3, 3]) @ A[:3, :3]
        p = pose[:, :3]
        # Compare the moving median to a virtual marker transported by true object rotation and translation.
        marker = p + R @ (R[h].T @ (anchor - p[h]))
        rigid = (marker - marker[h]) @ A[:3, :3].T * 1000
        g[e] = dict(
            visible=ok,
            obs=delta,
            err=err,
            rigid=rigid,
            proxy=dist(rigid - delta),
            body_err=dist(rigid - g["delta"]),
            origin=dist(p - p[h]) * 1000,
            turn=np.rad2deg(
                2 * np.arccos(np.clip(abs(pose[:, 3:] @ pose[h, 3:]), 0, 1))
            ),
        )
    g["common"] = g["valid"] & g["V1"]["visible"] & g["MJ"]["visible"]


if __name__ == "__main__":
    fit, val = get_observations()
    for g in val:
        measure_sim(g)
    print(len(fit), len(val))

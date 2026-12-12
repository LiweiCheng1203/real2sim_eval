"""Reacquire a pre-grasp instance on real data only. No positions are interpolated."""

from baseline import here, base, load, save, active, track, good, qualifies
import numpy as np

dest = here / "align"
PILOT = ("P001", "P047", "P010", "P029", "P060", "P046", "P025", "P026")


def estimate(z, q, px=14, need=3):
    n = len(z["ids"])
    f = z["feat"][:, :n]
    on = active("align", q, z)
    old = track("align", q, z)
    work = np.where(on)[0]
    if not len(work):
        return None
    a = work[0]
    k = 0
    start = (265, 369) if q == 0 else (386, 369)
    area, u, v, x, y, d, mad, r, g, b, count = f.transpose(2, 0, 1)
    seed = (
        (np.hypot(u - start[0], v - start[1]) < 30)
        & (area >= 150)
        & (area < 1400)
        & (mad < 0.04)
        & (d > 0.15)
        & (d < 0.9)
        & (count >= 0.4 * area)
    )
    valid = np.where(seed[: min(10, a)].sum(1) == 1)[0]
    if not len(valid):
        return None
    k = int(valid[0])
    j0 = int(np.argmax(seed[k]))
    s = f[k, j0]
    # Re-lock on a stationary, individually resolved piece in the same slot.
    # Chromaticity tolerates shadows. Constrain both optical depth and local position.
    chrom = f[:, :, 7:10] / np.maximum(f[:, :, 7:10].sum(2, keepdims=True), 1)
    same = (
        (np.hypot(u - s[1], v - s[2]) <= px)
        & (abs(d - s[5]) <= 0.025)
        & (mad < 0.04)
        & (area >= 0.2 * s[0])
        & (area < 1.8 * s[0])
        & (count >= 0.4 * area)
        & (np.linalg.norm(chrom - chrom[k, j0], axis=2) < 0.1)
    )
    same[same.sum(1) != 1] = False
    same[a + 11 :] = False
    held = np.zeros(len(same), dtype=int) - 1
    for j in range(n):
        success = np.convolve(same[:, j], np.ones(need, dtype=int), "valid") == need
        held[np.where(success)[0] + need - 1] = j
    sel = np.flatnonzero(held >= 0)
    if not len(sel):
        return None
    jj = int(held[sel[-1]])
    # Use only observed SAM masks with this ID after the qualifying run begins.
    first = int(sel[-1] - need + 1)
    while first > 0 and same[first - 1, jj]:
        first -= 1
    if jj == j0:
        first = k
    cand = f[:, jj].copy()
    cand[:first] = np.nan
    cand[k] = s
    accepted = good(np.concatenate([s[None, :], cand]))[1:]
    # Discard off-table aliases and impossible teleports. A frame gap never fills a coordinate.
    accepted &= (
        (cand[:, 1] > 130) & (cand[:, 1] < 540) & (cand[:, 2] > 75) & (cand[:, 2] < 440)
    )
    accepted &= np.linalg.norm(chrom[:, jj] - chrom[k, j0], axis=1) < 0.14
    accepted[k] = True
    prev = k
    for i in np.flatnonzero(accepted):
        if i < k:
            accepted[i] = False
            continue
        if np.linalg.norm(cand[i, 3:6] - cand[prev, 3:6]) > min(
            0.26, 0.12 * (i - prev) + 0.01
        ):
            accepted[i] = False
        else:
            prev = i
    return dict(
        ok=accepted,
        r=cand,
        seed=k,
        orig=int(z["ids"][j0]),
        final=int(z["ids"][jj]),
        at=first,
        last=int(sel[-1]),
    )


def run():
    dest.mkdir(exist_ok=True)
    outcomes = []
    rows = []
    sensitivity = []
    for p in sorted((base / "samples" / "align").glob("*.npz")):
        c = p.stem
        z = load("align", c)
        for q, obj in enumerate(("left", "right")):
            on = active("align", q, z)
            old = track("align", q, z)
            if not on.any():
                continue
            oldkeep = good(old) & good(old)[0]
            n0 = int((on & oldkeep).sum())
            n = int(on.sum())
            info = estimate(z, q)
            for px, need in [(10, 3), (14, 3), (18, 3), (14, 4), (14, 5)]:
                h = estimate(z, q, px, need)
                n1 = int((on & h["ok"]).sum()) if h else 0
                sensitivity.append(
                    dict(
                        case=c,
                        object=obj,
                        radius=px,
                        consecutive=need,
                        eligible=int(qualifies(n1, n)),
                        observed=n1,
                        id=h["final"] if h else None,
                    )
                )
            if info is None:
                raise ValueError((c, q))
            ok = info["ok"]
            u = info["r"]
            n1 = int((on & ok).sum())
            outcomes.append(
                dict(
                    case=c,
                    object=obj,
                    pilot=int(c in PILOT),
                    active=n,
                    before=n0,
                    after=n1,
                    eligible_before=int(qualifies(n0, n)),
                    eligible_after=int(qualifies(n1, n)),
                    added=int((on & ok & ~oldkeep).sum()),
                    removed=int((on & ~ok & oldkeep).sum()),
                    **{k: info[k] for k in ("seed", "orig", "final", "at", "last")},
                )
            )
            for i in range(len(u)):
                xyz = u[i, 3:6] if ok[i] else (None, None, None)
                rows.append(
                    dict(
                        task="align",
                        case=c,
                        object=obj,
                        i=i,
                        ref_valid=int(ok[i]),
                        x=xyz[0],
                        y=xyz[1],
                        z=xyz[2],
                        method="slot_lock",
                        anchor=info["seed"],
                        id=info["orig"] if i == info["seed"] else info["final"],
                    )
                )
    save(dest / "updates.csv", rows)
    save(dest / "results.csv", outcomes)
    save(dest / "sensitivity.csv", sensitivity)


if __name__ == "__main__":
    run()

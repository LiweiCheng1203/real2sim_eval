"""Compare gates on fixed windows and check a terminal-shift-only alternative."""

import numpy as np
from analyze import tracks, save, norm, valid, avg


def run():
    grid = (0.15, 0.50, 0.70, 0.85)
    rows = []
    for b, r, x, state, flags in tracks():
        n = b["n"]
        if not b["both_free"] or r[0, 0] < b["minarea"]:
            continue
        f = np.concatenate([r[:, None], x], axis=1)
        pts = f[:, :, 3:6] * 1000
        for rel in grid:
            vis = np.stack([valid(u, rel) for u in f.transpose(1, 0, 2)], axis=1).all(1)
            if not vis[0]:
                continue
            keep = vis.copy()
            keep[0] = False
            if keep.sum() >= 5 and keep.sum() * 2 >= n:
                move = pts[keep] - pts[0]
                rows.append(
                    dict(
                        **b,
                        protocol="all",
                        rel=rel,
                        frames=keep.sum(),
                        frozen=norm(move[:, 0]).mean(),
                        V1=norm(move[:, 0] - move[:, 1]).mean(),
                        MJ=norm(move[:, 0] - move[:, 2]).mean(),
                    )
                )
            # Maintain the same five exposures (~1 s) on all three streams. No fallback.
            if vis[:5].sum() >= 3 and vis[-5:].sum() >= 3:
                shift = np.median(pts[-5:][vis[-5:]], axis=0) - np.median(
                    pts[:5][vis[:5]], axis=0
                )
                rows.append(
                    dict(
                        **b,
                        protocol="ends",
                        rel=rel,
                        frames=vis[:5].sum() + vis[-5:].sum(),
                        frozen=norm(shift[0]),
                        V1=norm(shift[0] - shift[1]),
                        MJ=norm(shift[0] - shift[2]),
                    )
                )
    save("robust_windows", rows)
    out = []
    for mode in ("all", "ends"):
        candidates = [q for q in rows if q["protocol"] == mode]
        group = lambda x: (x["task"], x["case"], x["obj"])
        retained = set.intersection(
            *[set(group(d) for d in candidates if d["rel"] == v) for v in grid]
        )
        for common in (False, True):
            for rel in grid:
                s = [
                    r
                    for r in candidates
                    if r["rel"] == rel and (not common or group(r) in retained)
                ]
                cases = {group(x)[:2] for x in s}

                def score(m):
                    return avg(
                        avg(r[m] for r in s if group(r)[:2] == c) for c in sorted(cases)
                    )

                out.append(
                    dict(
                        protocol=mode,
                        fixed_set=int(common),
                        rel=rel,
                        n=len(s),
                        episodes=len(cases),
                        frozen_mm=score("frozen"),
                        v1_mm=score("V1"),
                        mj_mm=score("MJ"),
                    )
                )
    save("robust", out)


if __name__ == "__main__":
    run()

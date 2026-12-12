"""Audit that the replacement initial point does not change prior controls."""

from trial import *


def controls():
    rows = []
    for p in sorted((root / "samples/shiguan").glob("*.npz")):
        z = dict(np.load(p))
        r = track("shiguan", 0, z)
        on = z["active"].any(1)
        g = good(r)
        u, old, linked = continuity(z, r)
        center, ii = first_anchor(r, on, z["ts"])
        assert center is not None
        shift = np.linalg.norm(center - r[0, 3:6]) * 1000
        start = r[0, 3:6] if g[0] else center
        score = (good(u) & on) if p.stem in CS else (g & on)
        d = np.linalg.norm((u[:, 3:6] - start), axis=1)[score]
        rows.append(
            [
                p.stem,
                int(p.stem in CS),
                len(ii),
                round(float(shift), 6),
                int((g & g[0] & on).sum()),
                int((good(u) & on).sum()),
                int(score.sum()),
                int(on.sum()),
                (d <= 0.05).mean(),
            ]
        )
    with (here / "controls.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(
            "case pilot anchor_frames candidate_shift_mm old_active proposed_if_all pilot_active active frozen_pilot_hit50".split()
        )
        w.writerows(rows)
    print(
        "control shift mm", np.percentile([r[3] for r in rows if not r[1]], [50, 100])
    )
    print("total", np.asarray(rows)[:, 4:8].astype(int).sum(0))


if __name__ == "__main__":
    controls()

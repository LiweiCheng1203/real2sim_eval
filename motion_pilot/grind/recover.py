"""Recover uniquely re-identified mortar IDs on real observations only, without interpolation."""

from pathlib import Path
import csv
import numpy as np
from evaluate import good, track, BASE

ROOT = Path(__file__).resolve().parent
TASK = "grind_solid"
CASES = ("G104", "G116", "G148", "G183")


def write(path, rows):
    with (ROOT / path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def recover(z):
    # Never access engine observations. 'feat' includes them after the real instances.
    n = len(z["ids"])
    z["feat"] = z["feat"][:, :n].copy()
    r = track(TASK, 0, z)
    a = z["active"][:, 1]
    ok = good(r) & good(r)[0]
    s = a & ok
    if not s.any():
        return r, ok, None
    last = np.flatnonzero(s)[-1]
    after = np.arange(len(r)) > last
    choices = []
    for j in np.flatnonzero(z["prompts"] == "white bowl"):
        x = z["feat"][:, j].copy()
        if np.any(x[: last + 1, 0] >= 35):
            continue  # avoid the already visible pestle holder or a pre-existing tray
        x[0] = r[0]  # define area ratios using the original mortar
        m = good(x) & after & a
        m &= (x[:, 0] >= 0.30 * r[0, 0]) & (x[:, 0] <= 2 * r[0, 0])
        m &= (x[:, 1] > 250) & (x[:, 1] < 550) & (x[:, 2] > 120) & (x[:, 2] < 330)
        m &= np.ptp(x[:, 7:10], axis=1) < 65  # approximately achromatic
        p = np.flatnonzero(m)
        if len(p) < 5 or np.diff(p).max() > 4:
            continue
        delta_t = (z["ts"][p[0]] - z["ts"][last]) / 1000.0
        delta_x = np.linalg.norm(x[p[0], 3:6] - r[last, 3:6])
        if not (0 < delta_t <= 5) or delta_x > min(0.20, 0.4 * delta_t):
            continue
        # Reject unstable mask handoffs using local 3-D speed.
        spd = np.linalg.norm(np.diff(x[p, 3:6], axis=0), axis=1) / (
            np.diff(z["ts"][p]) / 1000.0
        )
        if np.max(spd) > 0.7:
            continue
        choices.append((j, m, x, delta_x, delta_t, spd.max()))
    if len(choices) != 1:
        return r, ok, None
    j, m, x, dx, dt, speed = choices[0]
    assert not np.any(m & ok)
    new = r.copy()
    new[m] = x[m]
    return (
        new,
        ok | m,
        dict(
            new_id=int(z["ids"][j]),
            last_old=int(last),
            first_new=int(np.flatnonzero(m)[0]),
            bridge_mm=round(dx * 1000, 1),
            bridge_s=round(dt, 3),
            max_new_speed=round(speed, 3),
        ),
    )


def run():
    summary = []
    out = []
    for c in CASES:
        z = dict(np.load(BASE / f"samples/{TASK}/{c}.npz"))
        r = track(TASK, 0, z)
        base = good(r) & good(r)[0]
        a = z["active"][:, 1]
        new, valid, info = recover(z)
        assert info is not None
        assert np.array_equal(new[base], r[base], equal_nan=True)
        assert not np.any(base & ~valid)
        assert valid[0] and (valid & a).sum() >= max(5, 0.5 * a.sum())
        assert ((valid & ~base) & ~a).sum() == 0
        summary.append(
            dict(
                task=TASK,
                case=c,
                object="mortar",
                active=a.sum(),
                baseline=(a & base).sum(),
                recovered=(a & valid).sum(),
                added=(valid & ~base).sum(),
                **info,
            )
        )
        for i, row in enumerate(new):
            x, y, d = row[3:6] if valid[i] else ("", "", "")
            method = "original" if base[i] else ("bowl_reid" if valid[i] else "missing")
            out.append(
                dict(
                    task=TASK,
                    case=c,
                    object="mortar",
                    i=i,
                    ref_valid=int(valid[i]),
                    x=x,
                    y=y,
                    z=d,
                    method=method,
                )
            )
    write("updates.csv", out)
    write("recovery.csv", summary)
    for u in summary:
        print(u)


if __name__ == "__main__":
    run()

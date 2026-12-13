"""Robot response on matched, timestamp-aligned displacement traces in mm.

framework/phys_extra/response.py saves the channels real, V1, MuJoCo, command
in this order. All displacements start at the first common sample. Commanded
opening helps define the window but is never used as a simulated response.
"""

from pathlib import Path

import numpy as np


def arm_errors(trace, side: str, active_width_mm: float) -> tuple:
    """Return sample count and two per-version mean errors, or None for idle arms."""

    def read(name):
        return trace[f"{side}_{name}"]

    t, elapsed = read("time"), read("elapsed")
    tcp, width = read("tcp"), read("width")
    real_open, cmd_open = read("real_open"), read("cmd_open")
    if t.ndim != 1 or not t.size:
        raise ValueError(f"{side}: expected a nonempty 1D clock")
    if (
        tcp.shape != (t.size, 4, 3)
        or width.shape != (t.size, 4)
        or elapsed.dtype != np.bool_
        or elapsed.shape != t.shape
        or real_open.shape != t.shape
        or cmd_open.shape != t.shape
    ):
        raise ValueError(f"{side}: inconsistent channels or lengths")
    if not all(np.isfinite(v).all() for v in (t, tcp, width, real_open, cmd_open)):
        raise ValueError(f"{side}: nonfinite input")
    if np.any(np.diff(t) <= 0) or np.any(elapsed[:-1] & ~elapsed[1:]):
        raise ValueError(f"{side}: inconsistent timestamps or action onset")
    if np.any(tcp[0] != 0) or np.any(width[0] != 0):
        raise ValueError(f"{side}: expected displacements relative to first common sample")
    if not np.allclose(width[:, 0], real_open - real_open[0], atol=1e-6, rtol=0):
        raise ValueError(f"{side}: real opening does not match displacement trace")

    # Do not reuse the archived active mask. Recompute for this threshold.
    keep = elapsed & (np.minimum(real_open, cmd_open) < active_width_mm)
    n = int(keep.sum())
    if n == 0:
        return 0, None
    tcp_error = np.linalg.norm(tcp[keep, 1:3] - tcp[keep, :1], axis=2)
    width_error = np.abs(width[keep, 1:3] - width[keep, :1])
    return n, np.stack((tcp_error.mean(axis=0), width_error.mean(axis=0)), axis=1)


def evaluate(root: Path, cfg: dict) -> list[dict]:
    """Average each active arm equally, even when the arm windows differ."""
    threshold = cfg["active_width_mm"]
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("active_width_mm must be finite and positive")
    source = root / "framework_20261212/phys_extra/traces"
    files = sorted(source.glob("*/*.npz"))
    if not files:
        raise FileNotFoundError(f"No robot traces in {source}")
    rows = []
    for path in files:
        counts, scores = {}, []
        with np.load(path, allow_pickle=False) as trace:
            for side in ("left", "right"):
                try:
                    n, errors = arm_errors(trace, side, threshold)
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                counts[f"{side}_active_samples"] = n
                if n:
                    scores.append(errors)
        means = np.mean(scores, axis=0) if scores else None
        for index, version in enumerate(("V1", "MuJoCo")):
            rows.append(
                dict(
                    task=path.parent.name,
                    case=path.stem,
                    version=version,
                    tcp_mm=float(means[index, 0]) if scores else None,
                    width_mm=float(means[index, 1]) if scores else None,
                    active_arms=len(scores),
                    active_samples=sum(counts.values()),
                    **counts,
                )
            )
    return rows

"""Align guest in the frozen runtime. Replace only the view transform."""

import sys
from pathlib import Path

A = Path("/mnt/data/clw/project/real2sim_eval/appearance")
sys.path.insert(0, str(A))
import numpy as np
from v1_common import E, Wrist, lens_at
import json

sys.path.insert(0, str(E / "adapters/v1_align"))
from guest import Snapshot


def main():
    _, _, case, job, cuda, release, clock_path, mode, ffmpeg, manifest = sys.argv
    job, cuda, release = map(Path, (job, cuda, release))
    conf = json.loads(Path(manifest).read_bytes())
    sys.path[:0] = [
        str(Path(conf["official_guest"]).parent),
        str(release / "render_v2"),
    ]
    import align_visual_guest
    from align_v1_guest import native_display

    display = native_display(align_visual_guest, job, cuda, release, case)
    display._ensure_initialized(0.0)
    snap = Snapshot(display)
    clock = json.loads(Path(clock_path).read_bytes())
    lo = max(display.track.state["time"][0], display.track.action["time"][0])
    hi = min(display.track.state["time"][-1], display.track.action["time"][-1])
    cal = snap.engine.cal
    old = type(cal).lens
    selected = None

    def adjust(self, view, frames):
        out = old(self, view, frames)
        if selected is not None and view == c.cam[:-2]:
            return lens_at(out, selected)
        return out

    type(cal).lens = adjust
    results = {}
    for k in (1, 2):
        c = Wrist("align", case, k)
        time = np.clip(clock[c.cam]["t"], lo, hi)
        for i, j in enumerate(c.ix):
            t = time[j]
            selected = None
            rgb, z, _ = snap.frame(k, t)
            c.test(i, rgb, z)
            selected = c.poses[i]
            rgb, z, _ = snap.frame(k, t)
            assert np.allclose(snap.engine._cam_mats[k], np.linalg.inv(selected)[:3])
            c.add(i, rgb, z)
        c.save()
        results[c.cam] = len(c.ix)
    snap.finish(
        {"native": results, "views": snap.count, "verified_rgb": sum(results.values())}
    )


if __name__ == "__main__":
    main()

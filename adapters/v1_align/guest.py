"""Run under the published Align guest runtime via host.py."""
import ctypes as C
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from eval_sink import CAMS, Sink, loc

def group_ids(display, engine):
    names = [str(name) for name, _ in display.object_poses]
    excluded = {"table","mat","wall",*display.gel_links}
    instances = []
    lut = np.zeros(len(engine.slots)+1, dtype=np.uint16)
    assert not display.static, "Review new static geometry"
    for i, (family,slot) in enumerate(engine.slots, start=1):
        if family == "robot":
            continue
        assert family == "object"
        name = names[slot]
        if name in excluded:
            continue
        if name.startswith("peg_"):
            name = "board"
        if name not in instances:
            instances.append(name)
        lut[i] = instances.index(name)+1
    assert {"board","piece_left","piece_right"} <= set(instances)
    assert len(engine.slots) < 65535
    return dict(enumerate(instances,1)), lut

class Snapshot:
    """Use the release's transforms, camera optics and lighting. Read the visible triangle at each pixel."""
    def __init__(self, display):
        self.display = display
        self.engine = display.cuda.current
        self.names, self.lut = group_ids(display.display, self.engine)
        self.lib = self.engine.render_triplet.__globals__["library"]()
        self.original = self.lib.render_triplet
        ext = C.CDLL(str(HERE/"read_z.so"))
        ptr = C.c_void_p
        ext.eval_view.argtypes = [ptr,ptr,ptr,C.c_uint,C.c_int,ptr,ptr,ptr]
        ext.eval_view.restype = C.c_int
        ext.last_error.restype = C.c_char_p
        self.ext = ext
        self.rgb = np.empty((480,640,3), dtype=np.uint8)
        self.z = np.empty((480,640), dtype=np.float32)
        self.groups = np.empty((480,640), dtype=np.uint16)
        self.ids = np.empty_like(self.groups)
        self.camera = 0
        self.count = 0
        self.checked = 0
        self.lib.render_triplet = self._draw

    def _draw(self, context, matrices, cfg, border, panel_flag, panel, rgb_flag, rgb):
        assert context == self.engine.handle and not panel_flag and not rgb_flag
        status = self.ext.eval_view(context, matrices, cfg, border, self.camera,
                                    self.rgb.ctypes.data,self.z.ctypes.data,self.groups.ctypes.data)
        if status != 0:
            raise RuntimeError(self.ext.last_error().decode())
        self.count += 1
        return 0

    def frame(self, view, t, verify=False):
        self.camera = view
        start = self.count
        self.display.capture_triplet(float(t), want_panel=False, want_rgb=False)
        assert self.count == start+1
        # Numeric group IDs start at one. Zero is an empty ray.
        if self.groups.max() >= len(self.lut):
            raise ValueError("Unknown renderer mesh group")
        np.take(self.lut, self.groups, out=self.ids, mode="clip")
        if verify:
            self.lib.render_triplet = self.original
            try:
                panel, _ = self.display.capture_triplet(float(t), want_panel=True, want_rgb=False)
                ref = panel[:,view*640:(view+1)*640,::-1]
                if not np.array_equal(ref, self.rgb):
                    raise ValueError(f"Native RGB mismatch {view} {t} {np.count_nonzero(ref!=self.rgb)}")
                assert np.isfinite(self.z).all() and self.z.min() >= 0 and (self.z>0).any()
                assert not ((self.z==0) & (self.ids>0)).any()
                self.checked += 1
            finally:
                self.lib.render_triplet = self._draw
        return self.rgb, self.z, self.ids

    def verify_depth(self, view):
        """Cross-check against the unmodified CUDA basis() and a host-side lens remap."""
        matrices = np.ascontiguousarray(self.engine._mats3[view], dtype=np.float64)
        cfg = np.ascontiguousarray(self.engine._cfgs3[view], dtype=np.float64)
        color, z = np.empty_like(self.rgb), np.empty_like(self.z)
        glass_z, glass_ids = np.empty_like(self.z), np.empty_like(self.ids)
        status = self.lib.basis(self.engine.handle, matrices.ctypes.data, cfg.ctypes.data,
                                color.ctypes.data, z.ctypes.data, glass_z.ctypes.data, glass_ids.ctypes.data)
        if status != 0:
            raise RuntimeError(self.lib.last_error().decode())
        assert not glass_ids.any() and np.array_equal(z, glass_z)
        mapping = self.engine.maps[("head", "left_wrist", "right_wrist")[view]]
        x,y = np.rint(mapping).astype(np.int32).transpose(2,0,1)
        valid = (x >= 0) & (x < z.shape[1]) & (y >= 0) & (y < z.shape[0])
        expected = np.zeros_like(z)
        expected[valid] = z[y[valid], x[valid]]
        expected[~np.isfinite(expected)] = 0
        if not np.array_equal(expected, self.z):
            raise ValueError(f"Native depth mismatch view {view} pixels {np.count_nonzero(expected!=self.z)}")

    def finish(self, results):
        self.lib.render_triplet = self.original
        self.display.finish(results)

def main():
    _, _, case, job, cuda, release, clock_path, mode, ffmpeg, manifest = sys.argv
    job, cuda, release = map(Path, (job, cuda, release))
    config = json.loads(Path(manifest).read_bytes())
    official = Path(config["official_guest"])
    sys.path[:0] = [str(official.parent), str(release/"render_v2")]
    import align_visual_guest
    from align_v1_guest import native_display
    display = native_display(align_visual_guest, job, cuda, release, case)
    display._ensure_initialized(0.)
    snap = Snapshot(display)
    print(case, "instances",snap.names)
    clock = json.loads(Path(clock_path).read_bytes())
    lo = max(display.track.state["time"][0], display.track.action["time"][0])
    hi = min(display.track.state["time"][-1], display.track.action["time"][-1])
    results = {}
    for i, cam in enumerate(CAMS):
        if not config["smoke"] and (loc("v1","align",case,cam)/"meta.json").is_file():
            continue
        times = np.asarray(clock[cam]["t"],dtype=float)
        timing = np.clip(times,lo,hi)
        assert np.all(np.diff(times)>0) and hi>lo
        checks = {0,len(times)//2,len(times)-1}
        prov = {**config["provenance"], "sim_clock":"interpolated at recorded RGB timestamps, held at state/action limits",
                "sim_range_s":[float(lo),float(hi)],"first_last_exposure_s":[float(times[0]),float(times[-1])],
                "held":int(np.count_nonzero(timing!=times)), "native_rgb_verified_indices":sorted(checks),
                "eval_cuda_sha256":hashlib.sha256((HERE/"read_z.so").read_bytes()).hexdigest(),
                "sampled_state_frames":len(display.track.state["time"])}
        started = time.perf_counter()
        if config["smoke"]:
            for j in sorted(checks):
                rgb,z,ids = snap.frame(i,timing[j],verify=True)
                snap.verify_depth(i)
                print(cam, j, "Z verified, visible", np.bincount(ids.ravel()).tolist(), "median_z",np.median(z[z>0]))
            continue
        sink = Sink("v1","align",case,cam,snap.names,prov)
        assert len(times)==sink.n
        for j, t in enumerate(timing):
            rgb, z, ids = snap.frame(i,t,verify=j in checks)
            sink.add(j,rgb,z,ids,sim_time_error_ms=1000*(t-times[j]))
        meta = sink.close()
        results[cam] = meta["frames"]
        print(case,cam,meta["frames"],"valid_depth",round(meta["valid_percent"],3),
              "held",prov["held"],"fps",round(len(times)/(time.perf_counter()-started),2), flush=True)
    print(case,"RGB comparisons passed",snap.checked)
    snap.finish({"native":results, "views":snap.count, "verified_rgb":snap.checked})

if __name__=="__main__":
    main()

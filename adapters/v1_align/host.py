"""Evaluate already-recorded, released Align traces without starting physics or changing their acceptance."""
import argparse
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from eval_sink import CAMS, DATA, loc

SCENES = Path("/mnt/data/clw/scenes")
CURRENT = SCENES / "POLICY_ROLLOUT_CURRENT.json"
SUITE = json.loads(CURRENT.read_bytes())
RELEASE = Path(SUITE["runtime"]).parent
sys.path.insert(0, str(RELEASE))
import render_v1
import run
from v1_scene_acceptance import receipt_path, review_result

def check_ref(spec):
    return run.checked_json(Path(spec["path"]), spec["sha256"])

def released():
    pointer = SUITE["tasks"]["align"]
    merged = SCENES / pointer["fit_val_merged_receipts"]["source"]
    report = run.load(merged)
    release_hash = run.digest(RELEASE / "RELEASE.json")
    assert release_hash == SUITE["manifest_sha256"] == report["original_four_task_release_sha256"]
    audit = check_ref(report["paired_replay_audit"])
    assert audit["source_release_sha256"] == release_hash
    rows = {v["case"]: v for v in report["cases"] if v["task"] == "align" and v["role"] == "validation"}
    assert len(rows) == 20 and sorted(rows) == sorted(p.name for p in (DATA / "raw/align/val").glob("P*"))
    return rows, merged, audit["cases"]

def inputs(rec, merged, audit):
    case = rec["case"]
    # Same offline selection as the released comparison renderer (render_changed_v1.py).
    # Preserve all seals and record the original admission status. This is not formal replay.
    sel, row, files = run.selected_case("align", case, formal=False)
    path = receipt_path(run.selected_metadata(), row)
    gate = review_result(sel, row, files, run.load(path))
    assert row["role"] == "validation" and row["case"] == case
    raw = (DATA / "raw/align/val" / case).resolve(strict=True)
    assert raw == Path(row["observations"]["source_episode"]).resolve(strict=True)
    action = run.digest(raw / "action_traces.pkl")
    assert action == rec["source_action_sha256"] == row["observations"]["original_recorded_action_sha256"]
    original_hash = run.digest(files["trajectory"])
    changed = []
    if rec["pose_changed"]:
        assert rec["score_source"] == "confirmed_layout_replay"
        score = check_ref(rec["score_receipt"])
        v = score["verified_replay"]
        assert v["case"] == case and v["task"] == "align" and v["role"] == "validation"
        assert v["raw_action_sha256"] == action and v["frozen_parameters_sha256"] == sel["parameter_sha256"]
        assert v["version"] == sel["version"] and v["physics_hz"] == 960
        assert run.digest(Path(v["trace"])) == v["trace_sha256"]
        paired, = [a for a in audit if a["task"] == "align" and a["case"] == case]
        assert all(paired[k] for k in ("same_timebase","same_actions","frozen_parameters_verified","solver_t0_verified"))
        with np.load(files["trajectory"]) as a, np.load(v["trace"]) as b:
            assert np.allclose(a["time"], b["time"], rtol=0, atol=1e-6)
        changed = v["initial_changes"]
        row = {**row, "native_run":v["native_run"]}
        files = {**files, "trajectory":Path(v["trace"]), "physical_scene":Path(v["physical_scene"]),
                 "solver_t0":Path(v["solver_t0"]), "initial_scene_recipe":Path(v["initial_recipe"]),
                 "completion":Path(v["completion"]), "replay_inputs":Path(v["native_run"])/"replay/INPUTS.json"}
    else:
        assert rec["score_source"] == "frozen_v1_receipt"
    assert run.load(files["solver_t0"])["pass"] is True
    assert run.load(files["completion"])["physics_hz"] == 960
    provenance = dict(
        release=sel["version"], parameter_sha256=sel["parameter_sha256"], native_run=row["native_run"],
        release_sha256=SUITE["manifest_sha256"], merged_receipts=str(merged), merged_sha256=run.digest(merged),
        recorded_actions_sha256=action, original_review=str(path), original_visual_status=gate["visual_status"],
        formal_replay_allowed_original=gate["formal_replay_allowed"], offline_diagnostic=True,
        receipt_type=rec["score_source"], merged_review=rec["initial_review"], changed_objects=changed,
        original_trace_sha256=original_hash, trajectory=str(files["trajectory"]),
        trajectory_sha256=run.digest(files["trajectory"]), physical_scene_sha256=run.digest(files["physical_scene"]),
        solver_t0_sha256=run.digest(files["solver_t0"]), calibration_sha256=row["observations"]["camera_calibration_sha256"],
        cached_z="optical metres, nearest sample of native opaque Z via the native RGB lens map, empty=0",
        labels="frontmost triangle group to object, attached shafts counted with board, robot and supports excluded",
        render_sha256=run.digest(Path(sel["v0_render_package"])/"render_v2/renderer.cu"),
        recording_timestamps_sha256=run.digest(raw/"image_timestamps.pkl"))
    return sel, row, files, provenance

def process(rec, merged, audit, gpu, smoke):
    case = rec["case"]
    sel,row,files,prov = inputs(rec, merged, audit)
    if not smoke:
        completed = 0
        for cam in CAMS:
            path = loc("v1", "align", case, cam)
            if (path/"meta.json").is_file():
                meta = run.load(path/"meta.json")
                assert (path/"frames.lz4").stat().st_size > 0
                assert all(meta[k] == v for k,v in dict(case=case,task="align",cam=cam,version="v1").items())
                if any(meta["provenance"].get(k) != v for k,v in prov.items()):
                    raise RuntimeError(f"{path} has different inputs. Set EVAL_CACHE to a fresh directory.")
                expected = run.load(DATA/"masks/align/val"/case/(cam+"_masks_meta.json"))["frames_written"]
                assert expected == meta["frames"]
                completed += 1
        if completed == len(CAMS):
            print("already rendered", case)
            return
    old_module = render_v1.module
    def redirect(*args, **kwargs):
        mod = old_module(*args, **kwargs)
        if mod.__name__ == "v1_align_renderer":
            native_runner = mod.run
            def runner(source, output, gpu, prepared, *, guest, extra_args):
                assert guest.resolve() == RELEASE/"align_v1_guest.py"
                stamp = run.load(Path(prepared)/"input.json")
                clock = run.load(Path(extra_args[0]))
                with (Path(row["observations"]["source_episode"])/"image_timestamps.pkl").open("rb") as f:
                    times = pickle.load(f)
                for cam in CAMS:
                    expected = (np.asarray(times[cam+"_rgb"], dtype=float)-stamp["origin_ms"])/1000.
                    assert np.allclose(expected, clock[cam]["t"], atol=2e-6, rtol=0)
                meta = source / "eval_input.json"
                meta.write_text(json.dumps(dict(provenance=prov, smoke=smoke, official_guest=str(guest))))
                return native_runner(source, output, gpu, prepared, guest=HERE/"guest.py",
                                     extra_args=(*extra_args, meta))
            mod.run = runner
        return mod
    print("Starting",case,prov["receipt_type"],prov["trajectory_sha256"], flush=True)
    render_v1.module = redirect
    try:
        with tempfile.TemporaryDirectory(prefix="align_eval_",dir="/dev/shm") as tmp:
            out = Path(tmp)
            render_v1.align(sel,row,files,out,"native",gpu)
            receipt = run.load(out/"delivery/rgb/RECEIPT.json")
            assert receipt["device"].startswith("NVIDIA")
            print("Finished",case,receipt["saved_frames"],receipt["raster_wall_s"],flush=True)
    finally:
        render_v1.module = old_module

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="validate samples against the original color and depth passes, no cache")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    rows, merged, audit = released()
    for name in (args.cases or sorted(rows)):
        process(rows[name],merged,audit,args.gpu,args.smoke)

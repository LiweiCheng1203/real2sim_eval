"""Independent native gravity diagnostic on existing USD. Uses no actuator commands."""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from host import HERE, RELEASE, run, released, inputs, CAMS, DATA, loc
from eval_sink import read_json

RUNTIME = Path("/dev/shm/arx2-real2sim-cache/3113604f7d890a48")
OUT = HERE.parents[1]/"results/physics/v1/align"

def selected(cases):
    groups={}
    rows,merged,audit=released()
    calibration,=(DATA/"hardware").glob("*/calibration.json")
    calibration_sha=run.digest(calibration)
    streams=[]
    for case in cases or sorted(rows):
        selection,row,f,prov=inputs(rows[case],merged,audit)
        assert calibration_sha == prov["calibration_sha256"]
        declared = run.load(f["replay_inputs"])
        ent, = [r for r in declared["cases"] if r["case"]==case]
        assert ent["scene_sha256"]==run.digest(f["initial_scene_recipe"])
        checks=run.load(f["solver_t0"])["cases"][case]
        raw=Path(row["observations"]["source_episode"])
        with (raw/"action_traces.pkl").open("rb") as src:
            commands=pickle.load(src)
        prep=Path(prov["native_run"])/"inputs_package"/"prepared"/case
        if not (prep/"input.json").is_file():
            prep=Path("/mnt/data/zyc/align_phoenix_policy_fit_20261129_ScZDN28i/fit60/prepared")/case
        info=run.load(prep/"input.json")
        assert info["raw_action_sha256"]==prov["recorded_actions_sha256"]
        assert run.digest(prep/"action.npz")==ent["actions_sha256"]
        assert all(c["action_space"]=="abs_qpos" for c in commands)
        first_command_s=(int(commands[0]["metadata"]["wall_time_ns"])-int(info["origin_wall_ns"]))/1e9
        with np.load(f["trajectory"],allow_pickle=False) as z:
            names=z["object_names"].tolist()
            clock=z["time"]
            assert clock[0]==0. and clock[-1]>1.25 and np.all(np.diff(clock)>0)
            k=int(np.searchsorted(clock,1.25))
            x=z["objects"]
            mid=(1.25-clock[k-1])/(clock[k]-clock[k-1])
            start=x[0]
            pos=x[k-1,:,:3]+mid*(x[k,:,:3]-x[k-1,:,:3])
            rot=[Slerp(clock[k-1:k+1],Rotation.from_quat(x[k-1:k+1,j,3:]))([1.25]).as_quat()[0]
                 for j in range(len(names))]
            angles=np.rad2deg((Rotation.from_quat(start[:,3:]).inv()*Rotation.from_quat(rot)).magnitude())
            moves=np.linalg.norm(pos-start[:,:3],axis=1)
            assert np.isfinite(moves).all() and np.isfinite(angles).all()
            touch=np.any(z["pair_contact"][:k+1,:,:len(names),:],axis=(0,1,3))
        usd_pose={name:checks[name]["solver_pose"] for name in names}
        assert np.allclose(np.asarray(list(usd_pose.values()))[:,:3]-ent["offset_m"],start[:,:3],atol=2e-5,rtol=0)
        for cam in CAMS:
            path=loc("v1","align",case,cam)
            m=read_json(path/"meta.json")
            assert all(v==m["provenance"][k] for k,v in prov.items())
            assert set(names)<=set(m["ids"].values())
            assert set(m["ids"].values()) == {k for k in checks if not k.startswith("peg_")}
            assert m["frames"]==read_json(DATA/"masks/align/val"/case/(cam+"_masks_meta.json"))["frames_written"]
            assert m["frames"]==read_json(DATA/"depth/align/val"/case/(cam+"_depth.stats.json"))["frames_written"]
            assert m["provenance"]["native_rgb_verified_indices"]==[0,m["frames"]//2,m["frames"]-1]
            err=np.asarray(m["sim_time_error_ms"])
            assert len(err)==m["frames"] and np.isfinite(err).all()
            streams.append(dict(case=case,cam=cam,frames=m["frames"],sha256=m["sha256"],
                held=int(np.count_nonzero(err)),max_abs_clip_ms=float(abs(err).max()),
                valid_percent=float(m["valid_percent"]),ids=m["ids"],status=prov["merged_review"]))
        group=groups.setdefault(prov["physical_scene_sha256"],dict(usd=str(f["physical_scene"]),
                               usd_sha256=prov["physical_scene_sha256"],cases=[]))
        group["cases"].append(dict(case=case,env=ent["env"],offset_m=ent["offset_m"],
            usd_pose=usd_pose,provenance=prov,first_command_s=first_command_s,
            motion_on_recorded_replay={n:dict(recorded_displacement_m=float(moves[i]),
                recorded_rotation_deg=float(angles[i]),gripper_contact_in_bracketing_window=bool(touch[i])) for i,n in enumerate(names)}))
        print("Checked",case,round(first_command_s,6),prov["receipt_type"],flush=True)
    return list(groups.values()),streams

def probe(groups,gpu):
    release = Path(run.load(RELEASE/"align/SELECTION.json")["v0_render_package"])
    sys.path.insert(0,str(release/"render_v2"))
    from fast_align_physics import prepare_native_env
    uid=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    with tempfile.TemporaryDirectory(prefix="gravity_align_",dir="/dev/shm") as tmp:
        work=Path(tmp)
        os.environ.update(CUDA_VISIBLE_DEVICES=uid,ALIGN_GPU_INDEX="0",REAL2SIM_CPU_THREADS="6",
                          REAL2SIM_TMPDIR=str(work/"tmp"),GENIESIM_KIT_RUNTIME_DIR=str(work/"kit_runtime"),
                          GENIESIM_OMNI_DOCUMENTS_DIR=str(work/"kit_documents"))
        py,kit,cal,env=prepare_native_env(RUNTIME,work)
        (work/"input.json").write_text(json.dumps(groups,allow_nan=False))
        subprocess.run([py,"-Bu",str(HERE/"gravity_kit.py"),kit,str(work)],cwd=work,env=env,check=True)
        assert int((work/"succeeded").read_text())==len(groups)
        return [read_json(work/f"probe_{i:02d}.json") for i in range(len(groups))]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpu",type=int,default=1)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("cases",nargs="*")
    args=ap.parse_args()
    if args.cases and args.out==OUT:
        raise ValueError("Use an alternate --out for a subset")
    groups,streams=selected(args.cases)
    results=probe(groups,args.gpu)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for g,res in zip(groups,results,strict=True):
        assert run.digest(Path(g["usd"]))==g["usd_sha256"]==res["world_hash"]
        for row in res["rows"]:
            entry,=[it for it in g["cases"] if it["case"]==row["case"]]
            row["first_command_s"]=entry["first_command_s"]
            row.update(entry["motion_on_recorded_replay"][row["object"]])
            row["layout"]=entry["provenance"]["receipt_type"]
            row["trace_sha256"]=entry["provenance"]["trajectory_sha256"]
            rows.append(row)
    rows.sort(key=lambda r:(r["case"],r["object"]))
    assert len(rows)==6*(len(args.cases) or 20)
    with (out/"objects.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,rows[0])
        w.writeheader()
        w.writerows(rows)
    (out/"evidence.json").write_text(json.dumps(dict(sources=groups,results=results,streams=streams),indent=2,allow_nan=False))
    print("Verified",len(rows),"objects",sum(r["stable"] for r in rows),"stable",max(r["penetration_m"] for r in rows),"max penetration")

if __name__=="__main__":
    assert __debug__
    main()

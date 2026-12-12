"""MuJoCo-only settling screen. No original action is applied."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import csv
import numpy as np
import mujoco as mj
from probe_axis import paths, root, write


def angles(mats, ref):
    c=(np.einsum("btij,bij->bt",mats,ref)-1.)/2.
    return np.rad2deg(np.arccos(np.clip(c,-1.,1.)))


def trajectory(case):
    base=paths["align"]/case
    xml=base/"scene.xml"
    sha=sha256(xml.read_bytes()).hexdigest()
    recorded={r["object"]:r for r in csv.DictReader((root/"physics/mujoco/align/objects.csv").open()) if r["case"]==case}
    assert len(recorded)==9 and all(r["xml_sha256"]==sha for r in recorded.values())
    model=mj.MjModel.from_xml_path(str(xml))
    d=mj.MjData(model)
    with np.load(base/"trajectory.npz") as z:
        q=z["qpos"][0]
    assert np.max(abs(q[16:]-model.qpos0[16:]))<1.e-6
    assert abs(model.opt.timestep*960.-1.)<1.e-6
    d.ctrl[:16]=d.qpos[:16]=q[:16]
    assert not d.eq_active.any()
    ids=[model.body(name).id for name in recorded]
    xyz=np.empty((len(ids),2881,3))
    mats=np.empty((len(ids),2881,3,3))
    # mj_step leaves the full state in qpos, so use kinematics on each time sample.
    for i in range(2881):
        mj.mj_kinematics(model,d)
        xyz[:,i,:]=d.xpos[ids]
        mats[:,i,:,:]=d.xmat[ids].reshape(-1,3,3)
        if i < 2880: mj.mj_step(model,d)
    assert abs(d.time-3.)<1.e-6
    assert not any(w.number for w in d.warning) and np.isfinite(xyz).all() and np.isfinite(mats).all()
    pos=np.linalg.norm(xyz-xyz[:,:1],axis=-1)*1000.
    rot=angles(mats,mats[:,0])
    late_pos=np.linalg.norm(xyz[:,1200:]-xyz[:,1200:1201],axis=-1)*1000.
    late_rot=angles(mats[:,1200:],mats[:,1200])
    rows=[]
    for j,(name,ref) in enumerate(recorded.items()):
        assert abs(rot[j,1200]-float(ref["rotation_deg"]))<1.e-4
        assert abs(pos[j,1200]-1000*float(ref["displacement_m"]))<1.e-5
        hits=np.flatnonzero(rot[j]>=5)
        rows.append(dict(task="align",case=case,engine="mujoco",object=name,
                         first_ge5_s=hits[0]/960. if hits.size else "",
                         rot_100ms_deg=rot[j,96],rot_250ms_deg=rot[j,240],rot_1250ms_deg=rot[j,1200],
                         rot_3s_deg=rot[j,-1],rot_peak_deg=max(rot[j]),pos_peak_mm=max(pos[j]),
                         max_angle_after_1p25_rel_1p25_deg=max(late_rot[j]),
                         max_pos_after_1p25_rel_1p25_mm=max(late_pos[j]),xml_sha256=sha))
    return rows


if __name__=="__main__":
    cases=sorted({r["case"] for r in csv.DictReader((root/"physics/mujoco/align/objects.csv").open())})
    assert len(cases)==20
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=sum(pool.map(trajectory,cases),[])
    write("mj_align_3s.csv",rows)
    print("rot_peak>=5 deg",[(r["case"],r["object"],r["first_ge5_s"],r["rot_peak_deg"],r["rot_3s_deg"]) for r in rows if r["rot_peak_deg"]>=5])
    for field in ("max_angle_after_1p25_rel_1p25_deg","max_pos_after_1p25_rel_1p25_mm"):
        print(field,max(r[field] for r in rows))

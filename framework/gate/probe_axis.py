"""On pro5000. Extract declared/renderable inventory and recheck all 60 MuJoCo holds."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import csv
import json
import numpy as np
import mujoco as mj
import cv2

root = Path("/mnt/data/clw/project/real2sim_eval/results")
src = Path("/mnt/data/clw/scenes_mujoco4")
paths = dict(shiguan=src/'shiguan/refinement_03/experiments/rack_pegs', grind_solid=src/'grind_solid/iteration_01/runs', align=src/'align_v3/runs')
data = Path("/mnt/data/clw/datasets/real2sim_5tasks/raw")
out = Path(__file__).resolve().parent

def write(name, rows):
    with (out/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run(taskcase):
    task, case = taskcase
    cv2.setNumThreads(1)
    base=paths[task]/case
    xml=base/'scene.xml'
    sha=sha256(xml.read_bytes()).hexdigest()
    recorded={r['object']:r for r in csv.DictReader((root/'physics'/'mujoco'/task/'objects.csv').open()) if r['case']==case}
    assert all(r['xml_sha256']==sha for r in recorded.values())
    model=mj.MjModel.from_xml_path(str(xml))
    d=mj.MjData(model)
    with np.load(base/'trajectory.npz') as z:
        q=z['qpos'][0]
    assert np.max(abs(q[16:]-model.qpos0[16:]))<1e-6
    assert abs(model.opt.timestep*960.-1.)<1e-6
    assert np.array_equal(model.jnt_qposadr[model.actuator_trnid[:16,0]],np.arange(16))
    d.qpos[:16]=q[:16]
    d.ctrl[:16]=q[:16]
    if task=='grind_solid':
        d.ctrl[16:]=1.
    assert not d.eq_active.any()
    mj.mj_forward(model,d)
    ids=[model.body(name).id for name in recorded]
    xyz=d.xpos[ids].copy()
    mats=d.xmat[ids].reshape(-1,3,3).copy()
    peak=np.zeros(len(ids))
    for i in range(1200):
        mj.mj_step(model,d)
        peak=np.maximum(peak,np.linalg.norm(d.xpos[ids]-xyz,axis=1))
    mj.mj_forward(model,d)
    assert not any(w.number for w in d.warning) and np.isfinite(d.qpos).all()
    assert abs(d.time-1.25)<1e-6
    rows=[]
    for j,(name,ref) in enumerate(recorded.items()):
        a=mats[j]
        b=d.xmat[ids[j]].reshape(3,3)
        dist=np.linalg.norm(d.xpos[ids[j]]-xyz[j])*1000
        angle=np.degrees(np.arccos(np.clip((np.trace(a.T@b)-1)/2,-1,1)))
        tilt=np.degrees(np.arccos(np.clip(np.dot(a[:,2],b[:,2]),-1,1)))
        dd=abs(dist-1000*float(ref['displacement_m']))
        da=abs(angle-float(ref['rotation_deg']))
        rows.append(dict(task=task,case=case,object=name,hold_steps=1200,mm=dist,deg=angle,axis_deg=tilt,peak_displacement_mm=max(peak[j]*1000,dist),delta_mm=dd,delta_deg=da,xml_sha256=sha))
    entry=json.loads((root/'streams'/task/case/'base_0/verified.json').read_bytes())
    inv=[]
    for v in ['v1','mujoco']:
        sim=entry['sim'][v]
        p=sim['provenance']
        action=p.get('action_sha256',p.get('recorded_actions_sha256'))
        assert {r['action_sha256'] for r in recorded.values()}=={action}
        names=sorted(sim['ids'].values())
        shown=sorted(sim['ids'][str(i)] for i in sim['present'] if int(i))
        inv.append(dict(task=task,case=case,engine=v,inventory='|'.join(names),rendered='|'.join(shown),camera='base_0',real_sam='|'.join(sorted(entry['sam_labels'].values())),action_sha256=action))
    cap=cv2.VideoCapture(str(data/task/'val'/case/'base_0_rgb.mp4'))
    ok,im=cap.read()
    assert ok
    cap.release()
    im=cv2.resize(im,(400,300),interpolation=cv2.INTER_AREA)
    cv2.putText(im,case,(4,292),cv2.FONT_HERSHEY_SIMPLEX,.67,(255,240,0),2,cv2.LINE_AA)
    return rows,inv,im
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        cases=[(t,c.name) for t in paths for c in sorted((root/'streams'/t).iterdir()) if c.is_dir()]
        assert len(cases)==60
        runs=list(pool.map(run,cases))
    rows=sum([r[0] for r in runs],[])
    inv=sum([r[1] for r in runs],[])
    write('mj_axis.csv',rows)
    write('inventory.csv',inv)
    for task in paths:
        frames=[r[2] for (t,c),r in zip(cases,runs) if t==task]
        assert cv2.imwrite(str(out/(task+'_real.jpg')),np.vstack([np.hstack(frames[i:i+4]) for i in range(0,20,4)]))
    print(len(rows),len(inv),'maximum hold discrepancies',max(float(r['delta_mm']) for r in rows),max(float(r['delta_deg']) for r in rows))
    print(next(x for x in rows if x['case']=='G163' and x['object']=='pestle'))

"""Isolated no-command native gravity test. This does not change any delivered scene."""
from render_mj import PATHS, REPORTS, DATA, read_json, sha, mj, np, Path, pickle
from eval_sink import atomic
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation
import csv
BASE=Path(__file__).resolve().parent
def probe(tc):
    task,case=tc
    src=PATHS[task]/case
    raw=DATA/'raw'/task/'val'/case/'action_traces.pkl'
    rep=read_json(src/REPORTS[task])
    digest=sha(raw)
    assert digest==rep.get('action_sha256',rep.get('source_sha256'))
    with raw.open('rb') as f: sent=pickle.load(f)
    m=mj.MjModel.from_xml_path(str(src/'scene.xml'))
    assert np.allclose(m.opt.gravity,[0,0,-9.81]) and abs(m.opt.timestep*960-1)<1.e-6
    d=mj.MjData(m)
    with np.load(src/'trajectory.npz') as z:
        q=z['qpos']
        start_ns=int(z['wall_ns'][0])
        first=(int(sent[0]['metadata']['wall_time_ns'])-start_ns)*1e-9
        # Stored grind trajectory is FP32. Use full precision MJCF object initializers
        # only after verifying that they represent the same stored first state.
        delta=float(np.abs(m.qpos0[16:]-q[0,16:]).max())
        assert delta<1.e-6,(task,case,delta)
        d.qpos[:16]=q[0,:16]
        motor=m.jnt_qposadr[m.actuator_trnid[:16,0]]
        assert np.array_equal(motor,np.arange(16))
        d.ctrl[:16]=d.qpos[motor]
        if task=='grind_solid': d.ctrl[16:]=1.0
        assert not d.eq_active.any()
        mj.mj_forward(m,d)
        poses=d.xpos.copy()
        rot=d.xmat.copy()
        bodies={m.jnt_bodyid[j] for j in range(m.njnt)
                if m.jnt_type[j]==mj.mjtJoint.mjJNT_FREE and not m.body(m.jnt_bodyid[j]).name.startswith('grain')}
        # Welded and flexing children of a free body are part of its contact assembly.
        def owner(b):
            while b!=0 and b not in bodies: b=m.body_parentid[b]
            return b
        pen={b:0. for b in bodies}
        touched={b:set() for b in bodies}
        for (u,v),dist in zip(d.contact.geom,d.contact.dist):
            a,b=owner(m.geom_bodyid[u]),owner(m.geom_bodyid[v])
            if a==b:continue
            for x,y,geom in ((a,b,v),(b,a,u)):
                if x in bodies:
                    pen[x]=max(pen[x],-float(dist))
                    touched[x].add(m.body(y).name if y else m.geom(geom).name)
        # Replaying the first 1.25 s of recorded commands would not be a rest test.
        mj.mj_step(m,d,nstep=1200)
        mj.mj_forward(m,d)
        assert not any(w.number for w in d.warning) and np.isfinite(d.qpos).all() and abs(d.time-1.25)<1.e-6
        rows=[]
        for b in sorted(bodies):
            dist=float(np.linalg.norm(d.xpos[b]-poses[b]))
            deg=float(np.degrees(Rotation.from_matrix(d.xmat[b].reshape(3,3)@rot[b].reshape(3,3).T).magnitude()))
            rows.append(dict(task=task,case=case,object=m.body(b).name,penetration_m=pen[b],displacement_m=dist,rotation_deg=deg,
                       stable=int(dist<.01 and deg<5),penetration_score=float(np.exp(-pen[b]/.001)),first_command_s=first,
                       t0_counterparts='|'.join(sorted(touched[b])),t0_max_delta=delta,xml_sha256=sha(src/'scene.xml'),
                       action_sha256=digest,steps=1200,timestep=m.opt.timestep))
    return rows
def run():
    cases=[(t,c.name) for t in PATHS for c in sorted((DATA/'raw'/t/'val').glob('*')) if c.is_dir()]
    assert len(cases)==60
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(probe,cases))
    for t in PATHS:
        rows=[x for result in results for x in result if x['task']==t]
        assert len({r['case'] for r in rows})==20
        out=BASE/'results/physics/mujoco'/t
        out.mkdir(parents=True,exist_ok=True)
        with (out/'objects.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(t,len(rows),sum(r['stable'] for r in rows),max(r['penetration_m'] for r in rows),max(r['displacement_m'] for r in rows))
if __name__=='__main__': run()

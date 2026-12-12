"""Native PhysX gravity hold. No recorded actions or control targets are updated."""
from pathlib import Path
import hashlib
import json
import sys
import traceback

inputs, out=map(Path,sys.argv[1:])
del sys.argv[1:]
MOTION=Path('/mnt/workspace/zyc/real2sim_grind_motion_v2_20261104')
sys.path.insert(0,str(MOTION))
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'limit_cpu_threads':6},experience=str(MOTION/'physics_cpu_api.kit'))
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdUtils, UsdPhysics, PhysicsSchemaTools
import omni.physx
import omni.physics.tensors as tensors
from physics_postsolve import PostsolveCheck, verify_fcl

DT=1/960
NAMES=('mortar','pestle','small_bowl','tray')
ENV='/World/env_000/'


def bounds(p,xcache):
    """Active collider AABB from authored local geometry and transforms."""
    w=np.array(xcache.GetLocalToWorldTransform(p)).T
    if p.IsA(UsdGeom.Mesh):
        points=np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(),float)
        world=points @ w[:3,:3].T + w[:3,3]
        return world.min(axis=0),world.max(axis=0)
    if p.IsA(UsdGeom.Cube):
        half=np.full(3,UsdGeom.Cube(p).GetSizeAttr().Get()/2)
    elif p.IsA(UsdGeom.Cylinder):
        cylinder=UsdGeom.Cylinder(p)
        assert cylinder.GetAxisAttr().Get()=='Z'
        half=np.full(3,cylinder.GetRadiusAttr().Get())
        half[2]=cylinder.GetHeightAttr().Get()/2
    elif p.IsA(UsdGeom.Sphere):
        half=np.full(3,UsdGeom.Sphere(p).GetRadiusAttr().Get())
    else:
        raise ValueError(str(p.GetPath()))
    half=np.abs(w[:3,:3]) @ half
    return w[:3,3]-half,w[:3,3]+half


def fcl_initial(stage,poses):
    """Measure t0 overlaps as an independent check on first-step contact reports."""
    checker=PostsolveCheck(stage)
    for p in stage.Traverse():
        assert not p.GetRelationship('physics:filteredPairs').GetTargets(),p.GetPath()
    shapes=[]
    for p in stage.Traverse():
        if not p.HasAPI(UsdPhysics.CollisionAPI): continue
        if p.GetAttribute('physics:collisionEnabled').Get() is False: continue
        path=str(p.GetPath())
        assert path.startswith(ENV)
        actor=ENV+path[len(ENV):].split('/')[0]
        assert actor in poses or not stage.GetPrimAtPath(actor).HasAPI(UsdPhysics.RigidBodyAPI)
        shapes.append((actor,path,*bounds(p,checker.xcache)))
    primary={ENV+n for n in NAMES}
    checked={n:0 for n in NAMES}
    overlaps={}
    low=np.array([s[2] for s in shapes])
    high=np.array([s[3] for s in shapes])
    for i,(a,c,x,y) in enumerate(shapes):
        if a not in primary: continue
        # Conservative broad phase padding for float32 pose quantization.
        for j in np.flatnonzero(((low<=y+1e-5)&(high>=x-1e-5)).all(axis=1)):
            b,d,_,_=shapes[j]
            if a==b or (b in primary and i>j): continue
            for path in (c,d):
                prim=stage.GetPrimAtPath(path)
                if prim.IsA(UsdGeom.Mesh):
                    assert prim.GetAttribute('physics:approximation').Get()=='convexHull',path
            depth,_=checker.depth(dict(a0=a,a1=b,c0=c,c1=d),poses)
            assert np.isfinite(depth)
            checked[a[len(ENV):]]+=1
            if b in primary: checked[b[len(ENV):]]+=1
            if depth>0:
                overlaps[(a,b,c,d)]=depth
    return overlaps,checked,len(shapes)


def motion(p,q):
    r1=Rotation.from_quat(p[3:])
    r2=Rotation.from_quat(q[3:])
    return float(np.linalg.norm(q[:3]-p[:3])),float(np.degrees((r1.inv()*r2).magnitude()))


def trace_info(rec):
    # Diagnostic only, never used for the gravity test or first-step contact.
    trace=Path(rec['trace'])
    validity=trace.parent/'PHYSICS_VALIDITY.json'
    episode=json.loads(validity.read_bytes())['episodes'][0]
    assert episode['case']==rec['case'] and episode['contact_separation_measured']
    with np.load(rec['actions']) as a:
        first=float(a['time'][0])
    with np.load(trace) as tr:
        t=tr['time']
        k=int(np.searchsorted(t,1.25))
        assert t[0]==0 and np.isclose((t[k]+t[k-1])/2,1.25,atol=1e-7)
        idx=[tr['object_names'].tolist().index(n) for n in NAMES]
        start,a,b=tr['objects'][[0,k-1,k]][:,idx].astype(float)
        # A sign-corrected normalized midpoint equals shortest arc SLERP at 0.5.
        for part in (a,b): part[:,3:]/=np.linalg.norm(part[:,3:],axis=1)[:,None]
        b[(a[:,3:]*b[:,3:]).sum(axis=1)<0,3:]*=-1
        end=(a+b)/2
        end[:,3:]/=np.linalg.norm(end[:,3:],axis=1)[:,None]
        touches=np.flatnonzero(np.any(tr['contact'],axis=1))
        first_contact=float(t[touches[0]]) if len(touches)>0 else None
    return (start,end,dict(first_command_s=first,first_pad_contact_s=first_contact,
                           native_replay_initial_max_m=episode['initial_max_penetration_m'],
                           native_replay_valid=episode['valid'],
                           validity_sha256=hashlib.sha256(validity.read_bytes()).hexdigest()))


def check(rec):
    path=Path(rec['scene'])
    case=rec['case']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['metadata']['scene_sha256']
    stage=Usd.Stage.Open(str(path))
    scene=stage.GetPrimAtPath('/physicsScene')
    assert scene.GetAttribute('physxScene:timeStepsPerSecond').Get()==960
    assert not scene.GetAttribute('physxScene:enableGPUDynamics').Get()
    assert abs(scene.GetAttribute('physics:gravityMagnitude').Get()-9.81)<1e-5
    assert list(scene.GetAttribute('physics:gravityDirection').Get())==[0,0,-1]
    assert UsdGeom.GetStageMetersPerUnit(stage)==1
    cache=UsdUtils.StageCache.Get()
    cache_id=cache.Insert(stage)
    sid=cache_id.ToLongInt()
    sim=omni.physx.get_physx_simulation_interface()
    sim.attach_stage(sid)
    sv=tensors.create_simulation_view('numpy',stage_id=sid)
    sv.set_subspace_roots('/')
    names=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    v=sv.create_rigid_body_view(names)
    labels=list(v.prim_paths)
    assert set(labels)==set(names) and len(names)==36
    start=v.get_transforms().astype(float)
    poses=dict(zip(labels,start))
    assert np.isfinite(start).all()
    fcl,checked,n_shapes=fcl_initial(stage,poses)
    pairs={}
    def contact(headers,data):
        for h in headers:
            if h.num_contact_data<=0: continue
            key=tuple(str(PhysicsSchemaTools.intToSdfPath(x)) for x in
                      (h.actor0,h.actor1,h.collider0,h.collider1))
            points=data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
            depth=max(-float(d.separation) for d in points)
            pairs[key]=max(pairs.get(key,0.),depth)
    sub=sim.subscribe_contact_report_events(contact)
    sim.simulate(DT,0.)
    sim.fetch_results()
    sub=None
    assert pairs
    for k in range(1,1200):
        sim.simulate(DT,k*DT)
        sim.fetch_results()
    end=v.get_transforms().astype(float)
    assert np.isfinite(end).all()
    finishes=dict(zip(labels,end))
    for target in (ENV+'target_0',ENV+'target_1'):
        assert np.allclose(poses[target],finishes[target],rtol=0,atol=1e-6)
    del v,sv
    sim.detach_stage()
    cache.Erase(cache_id)
    replay0,replay1,info=trace_info(rec)
    native=max(pairs.values())
    assert abs(info['native_replay_initial_max_m']-native)<1e-6,(case,info,native)
    rows=[]
    for i,n in enumerate(NAMES):
        path=ENV+n
        a,b=poses[path],finishes[path]
        d0,r0=motion(a,replay0[i])
        assert d0<1e-5 and r0<1e-3,(case,n,d0,r0)
        d,r=motion(a,b)
        dr,rr=motion(replay0[i],replay1[i])
        measured=[d for key,d in pairs.items() if path in key[:2]]
        crossing=[d for key,d in fcl.items() if path in key[:2]]
        penetration=max(measured,default=0.)
        rows.append(dict(task='grind_solid',case=case,object=n,
            penetration_m=penetration,displacement_m=d,rotation_deg=r,
            stable=int(d<.01 and r<5.),penetration_score=float(np.exp(-penetration/.001)),
            render_id=rec['ids'][n],first_step_contact_pairs=len(measured),
            fcl_penetration_m=max(crossing,default=0.),fcl_tested_pairs=checked[n],
            first_step_scene_max_m=native,steps=1200,physics_hz=960,timestep=DT,
            recorded_displacement_m=dr,recorded_rotation_deg=rr,
            action_sha256=rec['metadata']['action_sha256'],trace_sha256=rec['metadata']['trajectory_sha256'],
            scene_sha256=rec['metadata']['scene_sha256'],
            t0_translation_error_m=d0,t0_rotation_error_deg=r0,
            source=rec['metadata']['source'],**info))
    print('Idle',case,'steps',1200,'contact pairs',len(pairs),'penetration maxima PhysX/FCL',native,
          max(fcl.values(),default=0.),'drift max (m,deg)',max(x['displacement_m'] for x in rows),
          max(x['rotation_deg'] for x in rows))
    def format_pairs(ps):
        return [dict(actors=k[:2],colliders=k[2:],depth_m=ps[k]) for k in sorted(ps)]
    return dict(rows=rows,source=rec,
                poses_xyzw={n:dict(start=poses[ENV+n].tolist(),end=finishes[ENV+n].tolist(),
                                  action_at_1_25=replay1[i].tolist()) for i,n in enumerate(NAMES)},
                fcl_shapes=n_shapes,fcl_overlaps=format_pairs(fcl),
                native_contact_pairs=format_pairs(pairs))


try:
    fcl_test=verify_fcl()
    runs=[check(row) for row in json.loads(inputs.read_text())]
    out.write_text(json.dumps(dict(fcl_test=fcl_test,runs=runs),indent=2,allow_nan=False)+'\n')
except BaseException:
    traceback.print_exc()
    raise
finally:
    app.close()


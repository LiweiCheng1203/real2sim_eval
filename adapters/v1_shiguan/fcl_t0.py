"""Independent geometric t=0 check for every active USD collider pair involving a scored body."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, sys, math, time
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from inspect_frozen import run, V, NAMES

CHECKER=Path('/dev/shm/arx2-real2sim-cache/3113604f7d890a48/rootfs/mnt/workspace/zyc/real2sim_grind_motion_v2_20261104')
sys.path.insert(0,str(CHECKER))
from physics_postsolve import PostsolveCheck,verify_fcl
ROOT=Path(__file__).resolve().parents[2]/'results/physics/v1/shiguan/fcl'
PROP={name for idx,name in NAMES.items() if 2<=idx<=10}
BASE='/World/env_000'
def box(half):
    x,y,z=half
    return np.array([[i,j,k] for i in (-x,x) for j in (-y,y) for k in (-z,z)])

def coordinates(c):
    if c.IsA(UsdGeom.Mesh):
        assert c.GetAttribute('physics:approximation').Get()=='convexHull'
        return np.asarray(UsdGeom.Mesh(c).GetPointsAttr().Get(),dtype=float)
    if c.IsA(UsdGeom.Cube):
        return box([UsdGeom.Cube(c).GetSizeAttr().Get()/2]*3)
    if c.IsA(UsdGeom.Cylinder):
        s=UsdGeom.Cylinder(c)
        assert s.GetAxisAttr().Get()=='Z'
        return box([s.GetRadiusAttr().Get()]*2+[s.GetHeightAttr().Get()/2])
    raise ValueError(c.GetPath())
def filters(path):
    return {str(t) for t in path.GetRelationship('physics:filteredPairs').GetTargets()}

def probe(row):
    c=row['case']
    start=time.monotonic()
    validator=verify_fcl()
    context=row['sealed_native_inputs']
    src=run.verify_file(context['physical_scene'])
    t0=run.load(run.verify_file(context['solver_t0']))
    assert t0['pass'] and not t0['verification_errors']
    poses={BASE+'/'+n:np.array(a['native_rigid_pose']) for n,a in t0['instances'].items() if 'native_rigid_pose' in a}
    scene=Usd.Stage.Open(str(src))
    checker=PostsolveCheck(scene)
    results={n:dict(count=0,depth_m=0.,deepest=None) for n in sorted(PROP)}
    records=[]
    meta=[]
    inactive=[]
    at=checker.xcache
    for body in scene.GetPrimAtPath(BASE).GetChildren():
        actor=str(body.GetPath())
        target=body.GetName() in PROP
        if target:
            assert actor in poses
        if body.HasAPI(UsdPhysics.RigidBodyAPI) and not body.GetAttribute('physics:kinematicEnabled').Get():
            assert actor in poses
        flags=filters(body)
        base=np.array(at.GetLocalToWorldTransform(body)).T
        transform=np.eye(4)
        if actor in poses:
            q=poses[actor]
            transform[:3,:3]=Rotation.from_quat(q[3:]).as_matrix()
            transform[:3,3]=q[:3]
            transform=transform@np.linalg.inv(base)
        for shape in Usd.PrimRange(body):
            if not shape.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if not shape.GetAttribute('physics:collisionEnabled').Get():
                inactive.append(str(shape.GetPath()))
                continue
            xyz=coordinates(shape)
            mat=transform@np.asarray(at.GetLocalToWorldTransform(shape)).T
            w=xyz@mat[:3,:3].T+mat[:3,3]
            meta.append((str(shape.GetPath()),actor,body.GetName(),target,flags|filters(shape),w.min(0),w.max(0)))
    lower=np.array([v[-2] for v in meta])
    upper=np.array([v[-1] for v in meta])
    assert set(v[2] for v in meta if v[3])==PROP
    epsilon=1.e-6
    count=skip=0
    for i,(c0,a0,n0,target0,f0,lo,hi) in enumerate(meta):
        if not target0:
            continue
        intersects=np.all((lo-epsilon<=upper)&(lower<=hi+epsilon),axis=1)
        for j in np.flatnonzero(intersects):
            c1,a1,n1,target1,f1,_,_=meta[j]
            if (target1 and j<=i) or a1==a0:
                continue
            if {a1,c1}&f0 or {a0,c0}&f1:
                skip+=1
                continue
            pair=dict(a0=a0,a1=a1,c0=c0,c1=c1)
            depth,_=checker.depth(pair,poses)
            assert np.isfinite(depth) and depth>=0
            count+=1
            if depth>0:
                records.append(dict(**pair,depth_m=float(depth)))
            for n in [n0,n1]:
                if n in results:
                    r=results[n]
                    r['count']+=1
                    if depth>r['depth_m']:
                        r.update(depth_m=float(depth),deepest=[c0,c1])
    payload=dict(case=c,rows=results,checked_candidates=count,excluded_by_filter=skip,
                 active_colliders=len(meta),disabled_colliders=len(inactive),broadphase_padding_m=epsilon,
                 positive_depth_pairs=records,asset_sha256=run.digest(src),fcl_tests=validator,
                 checker_sha256=run.digest(CHECKER/'physics_postsolve.py'),runner_sha256=run.digest(Path(__file__)))
    p=ROOT/(c+'.json')
    p.with_suffix('.partial').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    p.with_suffix('.partial').replace(p)
    print('FCL',c,len(meta),skip,count,len(records),round(time.monotonic()-start,2),'s',max(r['depth_m'] for r in results.values()),flush=True)
    return c
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    records=[r for r in run.read_selection('shiguan')[1] if r['role']=='validation' and (not sys.argv[1:] or r['case'] in sys.argv[1:])]
    with ProcessPoolExecutor(4) as exe:
        print('checked',len(list(exe.map(probe,records))))

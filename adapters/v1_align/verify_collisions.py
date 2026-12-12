"""Audit native initial penetration via independent FCL tests of all candidate collider pairs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from physics_postsolve import PostsolveCheck, verify_fcl
import physics_postsolve

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def shape_bounds(prim, xf, actor, solver):
    matrix = np.asarray(xf.GetLocalToWorldTransform(prim)).T.copy()
    if actor in solver:
        pos = np.asarray(solver[actor])
        body = np.asarray(xf.GetLocalToWorldTransform(prim.GetStage().GetPrimAtPath(actor))).T
        baked = np.eye(4)
        baked[:3,3] = pos[:3]
        baked[:3,:3] = Rotation.from_quat(pos[3:]).as_matrix()
        matrix = baked @ np.linalg.inv(body) @ matrix
    kind=prim.GetTypeName()
    if kind=="Mesh":
        points=np.asarray(prim.GetAttribute("points").Get(),dtype=float)
        vertices=points@matrix[:3,:3].T+matrix[:3,3]
        return vertices.min(0),vertices.max(0)
    if kind=="Cube":
        radii=np.full(3,float(prim.GetAttribute("size").Get())/2)
    elif kind=="Cylinder":
        radii=np.full(3,float(prim.GetAttribute("radius").Get()))
        radii["XYZ".index(prim.GetAttribute("axis").Get())]=float(prim.GetAttribute("height").Get())/2
    else:
        raise ValueError(f"Unrecognized collider {prim.GetPath()} ({kind})")
    half=np.abs(matrix[:3,:3])@radii
    return matrix[:3,3]-half,matrix[:3,3]+half

def check(stage, source, result):
    env=source["env"]
    poses={name:values["initial"] for name,values in result["poses"].items() if name.startswith(env+"/")}
    assert len(poses)==6
    pieces=set(poses)
    with np.load(source["provenance"]["trajectory"],allow_pickle=False) as z:
        for j,peg in enumerate(z["peg_poses"][0]):
            poses[env+f"/peg_{j}"]=np.r_[peg[:3]+source["offset_m"],peg[3:]]
    checker=PostsolveCheck(stage)
    xs=UsdGeom.XformCache()
    shape=[]
    # Include all enabled physical colliders, even hidden/guide geometry.
    for prim in Usd.PrimRange(stage.GetPrimAtPath(env)):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if prim.GetAttribute("physics:collisionEnabled").Get() is False:
            continue
        parent=prim
        while parent and not parent.HasAPI(UsdPhysics.RigidBodyAPI):
            parent=parent.GetParent()
        actor=str(parent.GetPath()) if parent else str(prim.GetPath())
        lo,hi=shape_bounds(prim,xs,actor,poses)
        shape.append((str(prim.GetPath()),actor,lo,hi,prim.GetAttribute("physics:approximation").Get()))
    lo=np.stack([r[2] for r in shape])
    hi=np.stack([r[3] for r in shape])
    dynamic=np.array([r[1] in pieces for r in shape])
    assert set(s[1] for s in shape if s[1] in pieces)==pieces
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    deepest={k:0. for k in pieces}
    pairs=[]
    tested=0
    for i in np.flatnonzero(dynamic):
        s,a,bot,top,approx=shape[i]
        for j in np.flatnonzero(((hi>=bot-1e-9)&(lo<=top+1e-9)).all(axis=1)):
            t,b,_,_,ap=shape[j]
            if a==b or (dynamic[j] and j<=i):
                continue
            # Never convexify the nonconvex board. A positive initial gap rules out its AABB.
            assert approx!="none" and ap!="none", (s,t,source["case"])
            pair=dict(a0=a,a1=b,c0=s,c1=t)
            depth,_=checker.depth(pair,poses)
            tested+=1
            if depth>0:
                pairs.append({**pair,"depth_m":depth})
                deepest[a]=max(deepest[a],depth)
                if b in pieces:
                    deepest[b]=max(deepest[b],depth)
    return dict(case=source["case"],tested=tested,colliders=len(shape),overlaps=pairs,penetration=deepest)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[2]/"results/physics/v1/align")
    out=ap.parse_args().out.resolve()
    evidence=json.loads((out/"evidence.json").read_bytes())
    controls=verify_fcl()
    records=[]
    audit=[]
    for group,result in zip(evidence["sources"],evidence["results"],strict=True):
        assert sha(group["usd"])==result["world_hash"]
        stage=Usd.Stage.Open(group["usd"])
        for item in group["cases"]:
            details=check(stage,item,result)
            audit.append(details)
            for r in result["rows"]:
                if r["case"]!=item["case"]:
                    continue
                a=r["penetration_m"]
                b=details["penetration"][r["native_path"]]
                records.append(dict(task="align",case=r["case"],object=r["object"],penetration_m=a,
                                    fcl_penetration_m=b,abs_error_m=abs(a-b)))
            print(item["case"],details["tested"],len(details["overlaps"]),max(details["penetration"].values()))
    assert len(records)==6*len(audit)
    with (out/"initial_fcl.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,records[0])
        w.writeheader()
        w.writerows(sorted(records,key=lambda x:(x["case"],x["object"])))
    controls["source"]=physics_postsolve.__file__
    controls["source_sha256"]=sha(controls["source"])
    (out/"initial_fcl.json").write_text(json.dumps(dict(controls=controls,cases=audit),indent=2,allow_nan=False))
    print("FCL controls",controls,"max absolute discrepancy m",max(r["abs_error_m"] for r in records))

if __name__=="__main__":
    assert __debug__
    main()

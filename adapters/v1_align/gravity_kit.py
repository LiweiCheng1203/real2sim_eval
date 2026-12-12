"""Isaac Sim worker. Read frozen worlds into memory. No drives, target poses, USD or assets are altered."""
from functools import lru_cache
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PIECES = ("base_0", "base_1", "base_2", "base_3", "piece_left", "piece_right")
HZ = 960
STEPS = 1200

def run(world):
    import carb
    import omni.physx
    import omni.physics.tensors as tensors
    from pxr import Usd, UsdUtils, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
    from scipy.spatial.transform import Rotation

    @lru_cache(maxsize=16384)
    def decode(key):
        return str(PhysicsSchemaTools.intToSdfPath(key))

    # Preserve full released batches, including other environments. Read results only for selected rows.
    stage = Usd.Stage.CreateInMemory()
    assert stage.GetRootLayer().Import(world["usd"])
    assert UsdGeom.GetStageMetersPerUnit(stage)==1. and UsdGeom.GetStageUpAxis(stage) == "Z"
    ps = stage.GetPrimAtPath("/physicsScene")
    assert ps.IsA(UsdPhysics.Scene)
    props = PhysxSchema.PhysxSceneAPI(ps)
    assert props.GetEnableGPUDynamicsAttr().Get() and props.GetBroadphaseTypeAttr().Get().lower()=="gpu"
    assert props.GetTimeStepsPerSecondAttr().Get()==HZ
    assert np.allclose(ps.GetAttribute("physics:gravityDirection").Get(),[0,0,-1])
    assert np.isclose(ps.GetAttribute("physics:gravityMagnitude").Get(),9.81)
    cache = UsdUtils.StageCache.Get()
    stage_index = cache.Insert(stage)
    sid = stage_index.ToLongInt()
    carb.settings.get_settings().set_bool("/physics/suppressReadback", False)
    sim = omni.physx.get_physx_simulation_interface()
    sim.attach_stage(sid)
    sv = tensors.create_simulation_view("numpy",stage_id=sid)
    sv.set_subspace_roots("/")
    dynamic = {}
    anchors = []
    for rec in world["cases"]:
        env = rec["env"]
        bodies = {str(p.GetName()) for p in stage.GetPrimAtPath(env).GetChildren()
                  if p.HasAPI(UsdPhysics.RigidBodyAPI) and not p.GetAttribute("physxRigidBody:disableGravity").Get()}
        assert bodies == set(PIECES), bodies
        for name in PIECES:
            path = env+"/"+name
            body = stage.GetPrimAtPath(path)
            assert body.HasAPI(PhysxSchema.PhysxContactReportAPI)
            assert body.GetAttribute("physxContactReport:threshold").Get()==0.
            assert not body.GetAttribute("physics:kinematicEnabled").Get()
            dynamic[path]=(rec,name)
        anchors.extend([env+"/target_0",env+"/target_1"])
    pv = sv.create_rigid_body_view(list(dynamic))
    assert set(pv.prim_paths)==set(dynamic)
    kv = sv.create_rigid_body_view(anchors)
    assert set(kv.prim_paths)==set(anchors)
    start = np.array(pv.get_transforms(),dtype=np.float64,copy=True)
    poses = dict(zip(pv.prim_paths,start))
    errors = {}
    for path, (rec,name) in dynamic.items():
        expected = np.asarray(rec["usd_pose"][name])
        actual = poses[path]
        pos_err = np.linalg.norm(actual[:3]-expected[:3])
        rot_err = (Rotation.from_quat(expected[3:]).inv()*Rotation.from_quat(actual[3:])).magnitude()
        assert pos_err < 2e-5 and rot_err < 1.e-4, (name,pos_err,rot_err)
        errors[path]=[float(pos_err),float(rot_err)]
    anchor0=np.array(kv.get_transforms(),copy=True)
    initial_pairs = {}
    first_step = {}
    robot_touch = set()
    counts = {k:0 for k in dynamic}
    callback_error = []
    step = 0

    def contact(headers, data):
        try:
            for h in headers:
                if not h.num_contact_data:
                    continue
                a,b=decode(h.actor0),decode(h.actor1)
                if a not in dynamic and b not in dynamic:
                    continue
                for subject,other in ((a,b),(b,a)):
                    if subject in dynamic:
                        first_step.setdefault(subject,step)
                        if other.rsplit("/",1)[-1].startswith(("wrist_","pad_","target_")):
                            robot_touch.add(subject)
                        if step==1:
                            counts[subject]+=int(h.num_contact_data)
                if step != 1:
                    continue
                key=(a,b,decode(h.collider0),decode(h.collider1))
                points=data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
                value=min(float(x.separation) for x in points)
                assert np.isfinite(value)
                initial_pairs[key]=min(value,initial_pairs.get(key,float("inf")))
        except Exception:
            callback_error.append(traceback.format_exc())

    handler=sim.subscribe_contact_report_events(contact)
    dt=1./HZ
    t=time.perf_counter()
    for step in range(1,STEPS+1):
        sim.simulate(dt,(step-1)*dt)
        sim.fetch_results()
        if callback_error:
            raise RuntimeError(callback_error[0])
        if step==1:
            after_first = np.array(pv.get_transforms(),dtype=np.float64,copy=True)
    final = np.array(pv.get_transforms(),dtype=np.float64,copy=True)
    assert np.array_equal(anchor0,kv.get_transforms())
    assert np.isfinite(final).all() and not robot_touch, (robot_touch,final)
    assert set(first_step)==set(dynamic), (first_step,list(dynamic))
    rows=[]
    for i,path in enumerate(pv.prim_paths):
        rec,name=dynamic[path]
        scene=rec["case"]
        a,b=start[i],final[i]
        rot = (Rotation.from_quat(a[3:]).inv()*Rotation.from_quat(b[3:])).magnitude()
        move=float(np.linalg.norm(a[:3]-b[:3]))
        angle=float(np.rad2deg(rot))
        pen=max([0.] + [-v for key,v in initial_pairs.items() if path in key[:2]])
        rows.append(dict(task="align",case=scene,object=name,penetration_m=pen,
                         displacement_m=move,rotation_deg=angle,
                         stable=int(move<0.01 and angle<5.),penetration_score=float(np.exp(-pen/0.001)),
                         first_contact_step=first_step.get(path),t0_native_contact_points=counts[path],
                         t0_position_error_m=errors[path][0], t0_rotation_error_rad=errors[path][1],
                         first_step_displacement_m=float(np.linalg.norm(a[:3]-after_first[i,:3])),
                         native_path=path))
    result=dict(rows=rows,initial_pairs=[dict(a0=k[0],a1=k[1],c0=k[2],c1=k[3],separation_m=s)
                                        for k,s in initial_pairs.items()],
                dt_s=dt,steps=STEPS,gravity_m_s2=9.81,targets_unchanged=True,robot_contact=sorted(robot_touch),
                poses={k:dict(initial=a.tolist(),final=b.tolist()) for k,a,b in zip(pv.prim_paths,start,final)},
                runtime_s=time.perf_counter()-t, world=world["usd"], world_hash=world["usd_sha256"])
    print("Gravity result",world["usd"],len(rows), max(r["displacement_m"]for r in rows),
          max(r["rotation_deg"]for r in rows),max(r["penetration_m"]for r in rows),
          "first step pairs",len(initial_pairs),"runtime",result["runtime_s"],flush=True)
    del handler, pv, kv, sv
    sim.detach_stage()
    cache.Erase(stage_index)
    return result

def main():
    kit, work = sys.argv[1:]
    work=Path(work)
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"active_gpu":0,"physics_gpu":0,"multi_gpu":False,
                       "limit_cpu_threads":6},experience=kit)
    try:
        worlds=json.loads((work/"input.json").read_bytes())
        for i, world in enumerate(worlds):
            result=run(world)
            (work/f"probe_{i:02d}.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
        (work/"succeeded").write_text(str(len(worlds)))
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()

if __name__=="__main__":
    main()

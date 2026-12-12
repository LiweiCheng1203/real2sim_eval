"""No-command equilibrium probe, with frozen v1 PhysX geometry, PBD and 60 Hz residual load."""
import argparse, sys, os, csv, json, pickle, time, math, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = Path('/mnt/data/clw/scenes/policy_rollout_v1_20261211_whole_scene_native')
DATA = Path('/mnt/data/clw/datasets/real2sim_5tasks')
DEFAULT = HERE.parents[1]/'results/physics/v1/shiguan'
PROP = ('white_rack','yellow_rack','cup','spout_bottle','white_bottle','orange_bottle','tube_1','tube_2','tube_5')
BASE='/World/env_000/'
HZ=960
STEPS=1200
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,default=DEFAULT)
ap.add_argument('--cases',nargs='*')
args=ap.parse_args()
sys.argv=sys.argv[:1]
sys.path.insert(0,str(V))
import run, v1_scene_acceptance as gate

from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'limit_cpu_threads':4},experience=os.environ['R2SE_KIT'])

import carb, omni.physx, omni.usd, omni.physics.tensors as tensors
from omni.physx.bindings import _physx
from pxr import PhysicsSchemaTools, UsdGeom, UsdPhysics, Usd
import numpy as np
from scipy.spatial.transform import Rotation
from collections import defaultdict
sel,cohort=run.read_selection('shiguan')
taskroot=Path(sel['v0_render_package'])/'physics'
sys.path.insert(0,str(taskroot/'code'))
from simulated_liquid_load import VesselLoad, inside_vessel, load_curves
k=carb.settings.get_settings()
k.set('/physics/cudaDevice',0)
for name in ('SETTING_UPDATE_TO_USD','SETTING_UPDATE_PARTICLES_TO_USD','SETTING_UPDATE_VELOCITIES_TO_USD'):
    if hasattr(_physx,name):
        k.set(getattr(_physx,name),True)

def delta(x,y):
    return float(np.linalg.norm(x[:3]-y[:3])), math.degrees(float(
        (Rotation.from_quat(x[3:]).inv()*Rotation.from_quat(y[3:])).magnitude()))

def name_of(path):
    return path[len(BASE):].split('/')[0] if path.startswith(BASE) else path

class Contacts:
    def __init__(self):
        self.step=0
        self.records={}
        self.error=None
        self.any_robot=set()
        self.counters=defaultdict(int)
    def observe(self,headers,points):
        try:
            for h in headers:
                if not h.num_contact_data:
                    continue
                decode=lambda x:str(PhysicsSchemaTools.intToSdfPath(x))
                a,b=decode(h.actor0),decode(h.actor1)
                n,m=name_of(a),name_of(b)
                if n not in PROP and m not in PROP:
                    continue
                if n.startswith(('wrist','skin','pad')) or m.startswith(('wrist','skin','pad')):
                    self.any_robot.add((n,m))
                self.counters[self.step]+=h.num_contact_data
                if 2<self.step<=STEPS-32:continue
                c,d=decode(h.collider0),decode(h.collider1)
                values=points[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
                pair=(c,d)
                rec=self.records.setdefault(pair,dict(a0=a,a1=b,c0=c,c1=d,step1_count=0,step2_count=0,step1_m=0.,step2_m=0.,last32_count=0,tail_abs_z_impulse_Ns=0.))
                if self.step<=2:
                    tag='step'+str(self.step)
                    rec[tag+'_count']+=len(values)
                    rec[tag+'_m']=max(rec[tag+'_m'],-min(float(p.separation) for p in values))
                else:
                    rec['last32_count']+=len(values)
                    rec['tail_abs_z_impulse_Ns']+=sum(abs(float(p.impulse[2])) for p in values)
        except Exception:
            self.error=traceback.format_exc()

def analyze(case):
    t=time.monotonic()
    selected,row,files=run.selected_case('shiguan',case,formal=False)
    assert row['role']=='validation' and selected==sel
    receipt=gate.receipt_path(run.selected_metadata(),row)
    status=gate.review_result(sel,row,files,run.load(receipt))
    assert status['solver_t0_status']=='pass' and not status['conflicts']
    if status['formal_replay_allowed']:
        gate.require_scene(run.selected_metadata(),sel,row,files)
    ref=run.load(files['solver_t0'])['instances']
    comp=run.load(files['completion'])
    assert comp['world_sha256']==run.digest(files['physical_scene']) and comp['physics_hz']==HZ
    assert comp['completed_full_episodes'] and not comp['initial_hold_only']
    branch=Path(row['native_run'])/'private_physics'
    proof,=comp['cases']
    curves=branch/'NATIVE_VESSEL_LOAD_CURVES.json'
    assert run.digest(curves)==comp['liquid_reaction_curve_sha256']==run.load(branch/'PARAMS.json')['liquid_reaction_curve_sha256']
    assert run.digest(branch/'PARAMS.json')==selected['parameter_sha256']==comp['config_sha256']
    assert run.digest(files['initial_scene_recipe'])==proof['scene_sha256']
    recipe=run.load(files['initial_scene_recipe'])
    prep=branch/'prepared'/case
    input_data=run.load(prep/'input.json')
    raw_path=DATA/'raw/shiguan/val'/case/'action_traces.pkl'
    assert run.digest(raw_path)==input_data['raw_action_sha256']==row['observations']['original_recorded_action_sha256']
    assert run.digest(prep/'actions.npz')==input_data['action_sha256']==proof['action_sha256']
    assert run.digest(prep/'dispatch.npz')==input_data['dispatch_sha256']
    with raw_path.open('rb') as f:
        raw=pickle.load(f)
    with np.load(prep/'dispatch.npz') as act:
        assert np.array_equal(np.stack([item['action'] for item in raw]),act['q14'])
        assert np.array_equal([x['metadata']['wall_time_ns'] for x in raw],act['wall_time_ns'])
        first=float(act['time'][0])
        assert abs(act['wall_time_ns'][0]/1e9-input_data['action_start_epoch_s']-first)<2e-6
    with np.load(files['trajectory']) as z:
        names=list(map(str,z['object_names']))
        src=z['objects'].astype(np.float64)
        t_src=z['time']
        load_mass=float(z['particle_mass_kg'])
        assert t_src[0]==0 and np.allclose(t_src[:39],np.arange(39)/30)
        assert len(set(names)&set(PROP))==9
        first_hold=min(int(np.searchsorted(t_src,first))-1,STEPS//32)
        assert first_hold>=0
        samples=z['pad_contact_impulse_Ns']
        action_contact=[str(n) for j,n in enumerate(z['contact_object_names']) if n in PROP and np.any(samples[1:39,:,j]!=0)]
    ctx=omni.usd.get_context()
    ctx.new_stage()
    stage=ctx.get_stage()
    assert stage.GetRootLayer().ImportFromString(files['physical_scene'].read_text())
    assert stage.GetRootLayer().anonymous
    assert stage.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:timeStepsPerSecond').Get()==HZ
    assert stage.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:enableGPUDynamics').Get()
    for n in PROP:
        a=stage.GetPrimAtPath(BASE+n)
        assert a.IsActive() and a.HasAPI(UsdPhysics.RigidBodyAPI) and not a.GetAttribute('physics:kinematicEnabled').Get()
    liquid=UsdGeom.Points(stage.GetPrimAtPath(BASE+'Liquid')).GetPointsAttr()
    x0=np.asarray(liquid.Get(),np.float32)
    locked=np.load(files['liquid_initial_particles'])
    assert x0.shape==locked.shape and np.max(np.abs(x0-locked))<1.e-7
    sim=omni.physx.get_physx_simulation_interface()
    physx=omni.physx.get_physx_interface()
    sid=ctx.get_stage_id()
    sim.attach_stage(sid)
    contact=Contacts()
    watcher=sim.subscribe_contact_report_events(contact.observe)
    try:
        physx.force_load_physics_from_usd()
        view=tensors.create_simulation_view('numpy',stage_id=sid)
        view.set_subspace_roots('/')
        dyn=view.create_rigid_body_view([BASE+n for n in names])
        order={str(p).split('/')[-1]:i for i,p in enumerate(dyn.prim_paths)}
        assert set(names)==set(order)
        initial=np.array(dyn.get_transforms(),dtype=float,copy=True)
        readback={n:delta(initial[order[n]],np.array(ref[n]['native_rigid_pose'])) for n in PROP}
        print('t0',case,'liquid max error',np.max(abs(x0-locked)), 'max angular and translation differences',np.max(list(readback.values()),axis=0))
        assert max(t[0] for t in readback.values())<1.e-6 and max(t[1] for t in readback.values())<.02
        load_view=view.create_rigid_body_view([BASE+'tube_5',BASE+'cup'])
        ids=[list(load_view.prim_paths).index(BASE+n) for n in ('tube_5','cup')]
        kinds=('source','receiver')
        shapes=(next(x for x in recipe['tubes'] if x['active']),recipe['cup'])
        profiles=load_curves(run.load(curves))
        controls=[VesselLoad(profiles[kind]) for kind in kinds]
        forces=np.zeros((2,3),np.float32)
        positions=np.zeros_like(forces)
        torque=np.zeros_like(forces)
        idx=np.arange(2,dtype=np.uint32)
        force_history=[]
        before=None
        for step in range(1,STEPS+1):
            if np.any(forces):
                load_view.apply_forces_and_torques_at_position(forces,torque,positions,idx,True)
            contact.step=step
            sim.simulate(1./HZ,step/HZ)
            sim.fetch_results()
            if contact.error:
                raise ValueError(contact.error)
            if step==first_hold*32:
                before=np.array(dyn.get_transforms(),dtype=float,copy=True)
            if step%16==0:
                physx.update_transformations(False,True,True,False)
                pose=load_view.get_transforms()
                vel=load_view.get_velocities()
                xyz=np.asarray(liquid.Get(),dtype=np.float32)
                assert xyz.shape==x0.shape and np.isfinite(xyz).all()
                regions=[inside_vessel(shape,pose[k],xyz,kind) for shape,k,kind in zip(shapes,ids,kinds,strict=True)]
                conflict=regions[0][0]&regions[1][0]
                for k,control,(mask,local) in zip(ids,controls,regions,strict=True):
                    control.observe(step/HZ,vel[k],xyz,local,mask&~conflict,load_mass)
                    forces[k]=control.applied_force_N
                    positions[k]=control.application_point_m
                force_history.append(float(np.linalg.norm(forces)))
        final=np.array(dyn.get_transforms(),dtype=float,copy=True)
        assert np.isfinite(final).all() and max(force_history)>0 and before is not None
        assert contact.counters[1]>0 and contact.counters[2]>0
        assert not contact.any_robot,contact.any_robot
        print('native contact points',sum(contact.counters.values()),contact.counters[1],contact.counters[2],max(force_history))
        result=[]
        for n in PROP:
            i=order[n]
            a=names.index(n)
            x=initial[i]
            y=final[i]
            d,angle=delta(x,y)
            registered_pre=delta(before[i],src[first_hold,a])
            u,v=src[37,a],src[38,a].copy()
            if np.dot(u[3:],v[3:])<0:v[3:]*=-1
            past_d,past_ang=delta(src[0,a],(u+v)/2)
            records=[r for r in contact.records.values() if n in (name_of(r['a0']),name_of(r['a1']))]
            initial_pen=max((r['step1_m'] for r in records),default=0.)
            next_pen=max((r['step2_m'] for r in records),default=0.)
            result.append(dict(task='shiguan',case=case,object=n,penetration_m=initial_pen,
                displacement_m=d,rotation_deg=angle,stable=int(d<.01 and angle<5),physics_hz=HZ,
                steps=STEPS,second_step_penetration_m=next_pen,first_step_contact_points=sum(r['step1_count'] for r in records),
                original_first_dispatch_s=first,original_sent_actions=len(raw),original_1p25s_displacement_m=past_d,
                original_1p25s_rotation_deg=past_ang,original_pad_impulse_0_to_1p267s=n in action_contact,
                before_action_time_s=float(t_src[first_hold]),before_action_delta_m=registered_pre[0],before_action_delta_deg=registered_pre[1],
                t0_readback_position_error_m=readback[n][0],t0_readback_rotation_error_deg=readback[n][1],
                formal_replay_allowed=status['formal_replay_allowed'],world_sha256=comp['world_sha256'],
                **{prefix+'_'+key:float(value) for prefix,arr in [('initial',x),('final',y)] for key,value in zip(['x','y','z','qx','qy','qz','qw'],arr)}))
        peak=max(max(r['penetration_m'],r['second_step_penetration_m']) for r in result)
        print('PROBE',case,'initial mm proxy/ref',peak*1000,proof['initial_contact_depth_mm'],'stable',sum(r['stable'] for r in result),'max(mm,deg)',max(r['displacement_m'] for r in result)*1000,max(r['rotation_deg'] for r in result),'seconds',round(time.monotonic()-t,3))
        return dict(case=case,rows=result,contact_pairs=list(contact.records.values()),contact_points=sum(contact.counters.values()),
                    first2_native_ref_mm=proof['initial_contact_depth_mm'],first2_proxy_mm=1000*peak,
                    initial_liquid_count=len(x0),liquid_t0_error_m=float(np.max(abs(x0-locked))),max_residual_force_N=max(force_history),
                    provenance=row['sealed_native_inputs'],runner_sha256=run.digest(Path(__file__)),
                    reaction_code_sha256=run.digest(taskroot/'code/simulated_liquid_load.py'),
                    raw_action_sha256=input_data['raw_action_sha256'],dispatch_sha256=input_data['dispatch_sha256'])
    finally:
        del watcher
        sim.detach_stage()

def execute():
    args.out.mkdir(exist_ok=True,parents=True)
    allcases=sorted(r['case'] for r in cohort if r['role']=='validation')
    assert len(allcases)==20
    for case in args.cases or allcases:
        out=args.out/(case+'.json')
        if out.is_file():
            prior=run.load(out)
            if prior['runner_sha256']==run.digest(Path(__file__)):
                print('reusing',case)
                continue
            raise RuntimeError(f'Probe exists with a different hash at {out}')
        value=analyze(case)
        tmp=out.with_suffix('.partial')
        tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        tmp.replace(out)
    print('GRAVITY_DONE')

try:
    execute()
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(2)
finally:
    app.close()

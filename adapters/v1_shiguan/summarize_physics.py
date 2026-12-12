"""Join sealed input evidence with held PhysX measurements and independent t=0 geometry."""
import csv, hashlib, json, math, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from inspect_frozen import NAMES, V, run

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'results/physics/v1/shiguan'
IDS={name:i for i,name in NAMES.items() if 2<=i<=10}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save_csv(filename,rows):
    target=ROOT/filename
    tmp=target.with_suffix('.partial')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)
    return digest(target)
def rotation(x):
    return Rotation.from_quat([x['q'+k] for k in 'xyzw'])
def difference(r):
    states=[{k:r[p+'_'+k] for k in ['x','y','z','qx','qy','qz','qw']} for p in ('initial','final')]
    p,q=states
    d=math.dist([p[t] for t in 'xyz'],[q[t] for t in 'xyz'])
    a,b=map(rotation,states)
    angle=math.degrees((a.inv()*b).magnitude())
    z=[0.,0.,1.]
    tilt=math.degrees(math.acos(float(np.clip(a.apply(z)@b.apply(z),-1.,1.))))
    assert np.allclose([d,angle],[r['displacement_m'],r['rotation_deg']],atol=1e-12,rtol=1e-10)
    assert int(d<.01 and angle<5)==r['stable']
    return tilt

def verify_runner(a):
    # The first six episodes were run before clipping the optional pre-dispatch
    # comparison sample to the duration of the probe. For these six, that sample
    # was already within the probe, so both expressions select the identical step.
    current=(HERE/'gravity.py').read_bytes()
    prior=current.replace(b'first_hold=min(int(np.searchsorted(t_src,first))-1,STEPS//32)',
                          b'first_hold=int(np.searchsorted(t_src,first))-1')
    if hashlib.sha256(current).hexdigest()==a['runner_sha256']:
        return
    assert hashlib.sha256(prior).hexdigest()==a['runner_sha256']=='69813769e4db1bd8675092e8d9df7150104961e96fcc221a9af7102abfa8e311'
    assert all(0 < r['original_first_dispatch_s'] < 1.25 for r in a['rows'])
    assert all(r['before_action_time_s'] <= 37/30+1.e-6 for r in a['rows'])

def summarize():
    cases=sorted(r['case'] for r in run.read_selection('shiguan')[1] if r['role']=='validation')
    assert len(set(cases))==len(cases)==20
    rows=[]
    inputs={}
    contacts=[]
    dispatch=[]
    gaps=[]
    for c in cases:
        paths=[ROOT/(c+'.json'), ROOT/'fcl'/(c+'.json')]
        a,g=map(run.load,paths)
        assert a['case']==g['case']==c
        assert len(a['rows'])==9 and {r['object'] for r in a['rows']}==set(g['rows'])==set(IDS)
        verify_runner(a)
        assert g['runner_sha256']==digest(HERE/'fcl_t0.py')
        assert g['fcl_tests']['checked'] and a['liquid_t0_error_m']<1e-7
        assert a['provenance']['physical_scene']['sha256']==g['asset_sha256']
        assert a['contact_points']>0 and a['max_residual_force_N']>0
        gap=abs(a['first2_proxy_mm']-a['first2_native_ref_mm'])/1000
        gaps.append(gap)
        pairs=defaultdict(list)
        for rec in a['contact_pairs']:
            x,y=sorted([rec[k].removeprefix('/World/env_000/').split('/')[0] for k in ('a0','a1')])
            pairs[x,y].append(rec)
        for (x,y),records in sorted(pairs.items()):
            contacts.append(dict(task='shiguan',case=c,actor_a=x,actor_b=y,
                first_step_contact_points=sum(rec['step1_count'] for rec in records),
                first_step_max_overlap_m=max(rec['step1_m'] for rec in records),
                last32_contact_points=sum(rec['last32_count'] for rec in records),
                last32_abs_z_impulse_Ns=sum(rec['tail_abs_z_impulse_Ns'] for rec in records)))
        for r in a['rows']:
            obj=r['object']
            assert r['task']=='shiguan' and r['case']==c and r['world_sha256']==g['asset_sha256']
            assert r['physics_hz']==960 and r['steps']==1200
            assert 0<=r['before_action_time_s']<r['original_first_dispatch_s']
            assert r['t0_readback_position_error_m']<1e-6 and r['t0_readback_rotation_error_deg']<.02
            recs=[rec for actors,recs in pairs.items() if obj in actors for rec in recs]
            assert r['first_step_contact_points']==sum(rec['step1_count'] for rec in recs)
            assert r['penetration_m']==max((rec['step1_m'] for rec in recs),default=0.)
            assert r['penetration_m']>=0 and g['rows'][obj]['depth_m']>=0
            rows.append(dict(**r,render_id=IDS[obj],native_first_step_penetration_m=r['penetration_m'],
                fcl_t0_penetration_m=g['rows'][obj]['depth_m'],fcl_candidates=g['rows'][obj]['count'],
                local_z_tilt_deg=difference(r),first2_depth_gap_m=gap,
                raw_action_sha256=a['raw_action_sha256'],dispatch_sha256=a['dispatch_sha256']))
        dispatch.append(a['rows'][0]['original_first_dispatch_s'])
        inputs[c]={str(p.relative_to(ROOT)):digest(p) for p in paths}
    assert len(rows)==180
    keys=['penetration_m','fcl_t0_penetration_m','displacement_m','rotation_deg','local_z_tilt_deg',
          'before_action_delta_m','before_action_delta_deg','t0_readback_position_error_m','t0_readback_rotation_error_deg']
    stats={k:dict(mean=statistics.mean(r[k] for r in rows),max=max(r[k] for r in rows)) for k in keys}
    failed=[{k:r[k] for k in ('case','object','rotation_deg','local_z_tilt_deg','displacement_m')} for r in rows if not r['stable']]
    payload=dict(task='shiguan',version='v1',split='val',cases=len(cases),objects=len(rows),render_ids=IDS,
        method='Independent no-command PhysX/PBD held-state diagnostic, 960 Hz x 1200 steps, native residual liquid load updated at 60 Hz. No robot to prop contacts. No new formal replay.',
        penetration='Maximum clipped negative separation in first PhysX step. FCL t=0 is separate, using USD collision shapes, authored pair exclusions and sealed solver rigid poses.',
        stability='Rigid origin displacement < 0.010 m AND full quaternion rotation < 5 degrees at 1.25 s. Local Z tilt is diagnostic only.',
        contact_pairs='Unordered native contact evidence. Absolute Z impulse is unsigned. Sleeping bodies may have zero reported contacts. No reference support graph is inferred.',
        original='Recorded action clock, dispatched raw q14 count, and interpolated rigid poses at 1.25 s in the sealed action rollout are reported separately and do not enter the held-state stability probe.',
        allowed_for_formal_replay=sorted({r['case'] for r in rows if r['formal_replay_allowed']}),
        max_first2_depth_gap_m=max(gaps),original_first_dispatch_s=[min(dispatch),max(dispatch)],
        original_dispatch_before_1p25s=sum(d<1.25 for d in dispatch),original_pad_impulse_cases_0_to_1p267s=sorted({r['case'] for r in rows if r['original_pad_impulse_0_to_1p267s']}),
        stable=len(rows)-len(failed),stable_fraction=1-len(failed)/len(rows),unstable=failed,stats=stats,inputs=inputs,
        physics_code_sha256={p.name:digest(p) for p in [HERE/filename for filename in ('gravity.py','fcl_t0.py','run_physics.sh','summarize_physics.py')]})
    payload['contact_pairs_csv_sha256']=save_csv('contact_pairs.csv',contacts)
    payload['objects_csv_sha256']=save_csv('objects.csv',rows)
    tmp=ROOT/'summary.partial'
    tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    tmp.replace(ROOT/'summary.json')
    print(json.dumps({k:v for k,v in payload.items() if k!='inputs'},indent=2))
if __name__=='__main__':
    summarize()

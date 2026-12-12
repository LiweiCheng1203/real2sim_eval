"""Revalidate saved geometry, clock, action, depth and first-frame bindings."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from binding import HERE, TASK, ID_NAMES, manifest, prepare, digest, load
from eval_sink import CAMS, DATA, loc, frames
from run import selected_metadata, verify_file


def inspect_case(item):
    case,row=item
    _,_,_,version=prepare(case,row)
    records=[]
    for cam,view in zip(CAMS,('head','left_wrist','right_wrist')):
        path=loc('v1',TASK,case,cam)
        m=load(path/'meta.json')
        p=m['provenance']
        assert m['ids']=={str(k):n for k,n in ID_NAMES.items()}
        assert (m['version'],m['task'],m['case'],m['cam'])==('v1',TASK,case,cam)
        assert all(p[k]==v for k,v in version.items())
        assert p['render_source']['physics_sha256']==p['trajectory_sha256']
        assert p['render_source']['action_sha256']==p['action_sha256']
        assert p['checked_native_rgb']==9 and p['diagnostic_mae_max']<.5
        n=m['frames']
        for root,file in [('depth',cam+'_depth.stats.json'),('masks',cam+'_masks_meta.json')]:
            meta=load(DATA/root/TASK/'val'/case/file)
            assert meta['status']=='ok' and meta['frames_written']==n
        if not p['pose_changed']:
            registry=Path(selected_metadata()['initialization']['evaluation_root'])
            review=load(registry/'scene_reviews'/TASK/(case+'.json'))
            preview=verify_file(review['sim_first_frames'][view])
            reference=np.asarray(Image.open(preview).convert('RGB'))
        allowed=set(ID_NAMES)|{0}
        seen=set()
        valid=0
        for index,(rgb,z,ids) in enumerate(frames(path)):
            assert np.isfinite(z).all() and z.min()>=0 and z.max()>0
            assert not np.any((z==0)&(ids!=0))
            valid+=int(np.count_nonzero(z))
            seen.update(np.flatnonzero(np.bincount(ids.ravel())).tolist())
            if index==0 and not p['pose_changed']:
                assert np.array_equal(rgb,reference),(case,cam)
        assert n==index+1==len(m['sim_time_error_ms'])
        assert sorted(seen)==m['present'] and seen<=allowed
        assert np.isclose(valid*100/(n*640*480),m['valid_percent'])
        records.append((case,cam,n,not p['pose_changed'],max(map(abs,m['sim_time_error_ms'])),m['sha256']))
    return records


def verify_gravity(ledger):
    out=HERE.parents[1]/'results/physics/v1'/TASK
    report=load(out/'evidence.json')
    assert len(report['runs'])==len(ledger)
    assert report['fcl_test']['checked']
    for script in ('binding.py','gravity_guest.py','gravity.py'):
        assert digest(HERE/script)==report['software_sha256'][script]
    rows=[]
    for run in report['runs']:
        case=run['source']['case']
        sim=load(loc('v1',TASK,case,CAMS[0])/'meta.json')['provenance']
        assert set(r['render_id'] for r in run['rows'])=={2,3,4,5}
        for r in run['rows']:
            assert r['case']==case and ID_NAMES[r['render_id']]==r['object']
            assert r['action_sha256']==sim['action_sha256']==ledger[case]['source_action_sha256']
            assert r['trace_sha256']==sim['trajectory_sha256'] and r['scene_sha256']==sim['scene_sha256']
            assert r['steps']==1200 and r['physics_hz']==960
            assert r['stable']==int(r['displacement_m']<.01 and r['rotation_deg']<5.)
            assert np.isclose(
                r['penetration_score'],np.exp(-r['penetration_m']/.001),rtol=1e-12)
            for k,column in [('native_contact_pairs','penetration_m'),('fcl_overlaps','fcl_penetration_m')]:
                values=[pair['depth_m'] for pair in run[k] if '/World/env_000/'+r['object'] in pair['actors']]
                assert max(values,default=0.)==r[column]
            rows.append({k:('' if v is None else str(v)) for k,v in r.items()})
    with (out/'objects.csv').open() as stream:
        assert list(csv.DictReader(stream))==rows
    print('Gravity verified',len(rows),'object observations')


if __name__=='__main__':
    ledger=manifest()
    verify_gravity(ledger)
    with ProcessPoolExecutor(5) as pool:
        result=[rec for records in pool.map(inspect_case,sorted(ledger.items())) for rec in records]
    for row in result: print(*row)
    print('Verified streams, frames, exact unchanged first images, max clock hold (ms)',
          len(result),sum(r[2] for r in result),sum(r[3] for r in result),max(r[4] for r in result))

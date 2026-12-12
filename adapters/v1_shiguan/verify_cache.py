"""Independently check every native stream and its published RGB, motion and calibration binding."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from inspect_frozen import NAMES, V, run, gate
from eval_sink import frames,read_json,loc,DATA,CAMS
cv2.setNumThreads(1)
def audit(key):
    case,cam=key
    path=loc('v1','shiguan',case,cam)
    meta=read_json(path/'meta.json')
    info=meta['provenance']
    assert meta['ids']=={str(i):n for i,n in NAMES.items() if i<=10}
    assert (meta['task'],meta['case'],meta['cam'])==('shiguan',case,cam)
    assert info['physics_hz']==960 and info['liquid_hz']==12
    assert max(map(abs,meta['sim_time_error_ms']))==0.
    for kind,name in [('masks',cam+'_masks_meta.json'),('depth',cam+'_depth.stats.json')]:
        f=read_json(DATA/kind/'shiguan/val'/case/name)
        assert f['status']=='ok' and f['frames_written']==meta['frames']
    calibration=next((DATA/'hardware').glob('*/calibration.json'))
    intr=read_json(calibration)['cameras'][info['view']]['intrinsics']
    assert all(intr[k]==v for k,v in info['intrinsics'].items())
    review=read_json(Path(run.selected_metadata()['initialization']['evaluation_root'])/'scene_reviews/shiguan'/(case+'.json'))
    ref=cv2.imread(str(run.verify_file(review['sim_first_frames'][info['view']])))
    valid=0
    for i,(rgb,z,ids) in enumerate(frames(path)):
        assert rgb.shape==(480,640,3) and np.isfinite(z).all() and z.min()>=0
        assert ids.max()<=10 and not np.any((ids>0)&(z==0))
        if not i:
            diff=float(cv2.absdiff(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),ref).mean())
            assert diff==info['first_frame_abs_mae'] and diff<.15
        valid+=int(np.count_nonzero(z))
    assert meta['frames']==i+1 and np.isclose(meta['valid_percent'],100*valid/((i+1)*480*640))
    return case,cam,meta['frames'],meta['sha256'],info['first_frame_abs_mae']
if __name__=='__main__':
    cases=sorted(p.name for p in (DATA/'raw/shiguan/val').glob('P*'))
    assert len(cases)==20
    with ProcessPoolExecutor(5) as workers:
        rows=list(workers.map(audit,[(c,m) for c in cases for m in CAMS]))
    for row in rows:
        print(*row)
    print('verified',len(rows),sum(row[2] for row in rows),max(row[4] for row in rows))

"""Geometric cross-check of native optical z by a registered horizontal support plane."""
import sys
from pathlib import Path
import numpy as np
from inspect_frozen import DATA, run
from eval_sink import loc, read_json, frames

def verify():
    sel,cohort=run.read_selection('shiguan')
    sys.path.insert(0,str(Path(sel['v0_render_package'])/'renderer/calibration_pinned'))
    from lens import Calibration
    cal=next((DATA/'hardware').glob('*/calibration.json'))
    head=read_json(cal)['cameras']['head']
    optical=np.asarray(head['T_common_camera'])
    k=head['intrinsics']
    y,x=np.mgrid[:480,:640]
    uv=Calibration(k).rectify_pixels(np.column_stack((x.ravel(),y.ravel())))
    nearest=np.rint(uv.astype(np.float32))
    rays=np.column_stack(((nearest-[k['cx'],k['cy']])/[k['fx'],k['fy']],np.ones(y.size)))
    vertical=(rays@optical[2,:3]).reshape(y.shape)
    medians=[]
    for row in cohort:
        if row['role']!='validation':
            continue
        case=row['case']
        root=loc('v1','shiguan',case,'base_0')
        assert run.digest(cal)==read_json(root/'meta.json')['provenance']['calibration_sha256']
        cfg=run.load(run.verify_file(row['sealed_native_inputs']['initial_scene_recipe']))
        top=cfg['platform']['center_m'][2]+cfg['platform']['size_m'][2]/2
        # The board ID contains the vertical edge as well as the horizontal surface.
        with_frames=frames(root)
        _,depth,ids=next(with_frames)
        with_frames.close()
        world_z=optical[2,3]+depth[ids==1]*vertical[ids==1]
        err=np.abs(world_z-top)
        medians.append(float(np.median(err)))
        print(case,'ID1 pixels',len(err),'median abs vertical error m',medians[-1],
              'fraction within 0.1 mm',float(np.mean(err<.0001)))
    assert len(medians)==20 and max(medians)<.0001
    print('Verified',len(medians),'max of median absolute errors m',max(medians))
if __name__=='__main__':
    verify()

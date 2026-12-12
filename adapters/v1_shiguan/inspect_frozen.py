"""Offline diagnostic readout of sealed v1 replay traces. Never re-solve or change admission."""
import argparse
import ctypes as C
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
V = Path('/mnt/data/clw/scenes/policy_rollout_v1_20261211_whole_scene_native')
sys.path[:0] = [str(V), str(HERE.parents[1])]
import render_v1, run, v1_scene_acceptance as gate
from eval_sink import Sink, DATA, loc

OBJECTS = ['platform','white_rack','yellow_rack','cup','spout_bottle','white_bottle','orange_bottle',
           'tube_1','tube_2','tube_5','blue_beaker','graduated_cylinder']
NAMES = dict(enumerate(OBJECTS, 1))
def get_id(name,robot):
    if robot or name.startswith(('pad_', 'skin_')) or name in ('registered_mat','registered_wood','floor','registered_support','scale_base'):
        return 0
    if name=='registered_board':
        return 1
    return OBJECTS.index(name) + 1

class Extract:
    def __init__(self, gpu):
        lib=C.CDLL(str(HERE/'capture.so'))
        ptr=C.c_void_p
        lib.begin_capture.restype=ptr
        lib.capture_frame.argtypes=[ptr]*5+[C.c_int,ptr,ptr]
        lib.capture_frame.restype=C.c_int
        lib.end_capture.argtypes=[ptr]
        lib.end_capture.restype=None
        self.lib=lib
        self.scratch=lib.begin_capture()
        self.gpu=gpu
        self.draw=gpu.draw
        gpu.draw=self.wrap
        self.current={}
        self.lut=None
        self.intrinsics={}

    def wrap(self,view,basis,surface,cpu_render):
        ret=self.draw(view,basis,surface,cpu_render)
        g=self.gpu
        lens,k,_,_,d_glass,_,_,mapping=basis
        key=g.camera_ids[id(lens.k)]
        if self.lut is None:
            print('parts',sorted(set(name for name,robot in g.names if not robot)))
            self.lut=np.array([0]+[get_id(n,r) for n,r in g.names],np.uint16)
            self.included={int(i):NAMES[int(i)] for i in np.unique(self.lut) if i}
        z=np.empty((480,640),np.float32)
        index=np.empty((480,640),np.uint16)
        err=self.lib.capture_frame(self.scratch,g.mesh,g.water,d_glass,mapping.ctypes.data,len(g.names),
                                   z.ctypes.data,index.ctypes.data)
        if err or not np.isfinite(z).all() or z.min()<0 or z.max()<.01 or index.max()>=len(self.lut):
            raise RuntimeError(('invalid native z/ids',err,z.min(),z.max(),index.max(),len(self.lut)))
        self.current[key]=(z,self.lut[index])
        self.intrinsics[key]={x:lens.k[x] for x in ('fx','fy','cx','cy','coefficients')}
        return ret

    def close(self):
        self.gpu.draw=self.draw
        self.lib.end_capture(self.scratch)

def inspect_case(c):
    current=run.load(V.parent/'POLICY_ROLLOUT_CURRENT.json')
    item=current['tasks']['shiguan']
    merged=run.load(V.parent/item['fit_val_merged_receipts']['source'])
    assert Path(item['runtime'])==V/'run.py'
    assert run.digest(V/'RELEASE.json')==current['manifest_sha256']==merged['original_four_task_release_sha256']
    assert run.digest(V/'shiguan/SELECTION.json')==item['selection_sha256']
    log,=[r for r in merged['cases'] if r['task']=='shiguan' and r['role']=='validation' and r['case']==c]
    assert log['score_source']=='frozen_v1_receipt' and not log['pose_changed']
    selected,row,files=run.selected_case('shiguan',c,formal=False)
    assert row['role']=='validation'
    assert selected['parameter_sha256']==item['parameter_sha256']
    assert selected['initial_layout_rule']==current['initial_layout_rule']==merged['initial_layout_rule']
    meta=run.selected_metadata()
    receipt=gate.receipt_path(meta,row)
    review=run.load(receipt)
    status=gate.review_result(selected,row,files,review)
    assert status['solver_t0_status']=='pass' and not status['conflicts']
    if status['formal_replay_allowed']:
        gate.require_scene(meta,selected,row,files)
    print(c,'official review',status['visual_status'],'solver_t0',status['solver_t0_status'])
    raw=DATA/'raw/shiguan/val'/c
    src=row['observations']
    assert raw.resolve()==Path(src['source_episode']).resolve()
    assert run.digest(raw/'action_traces.pkl')==log['source_action_sha256']==src['original_recorded_action_sha256']
    assert run.digest(next((DATA/'hardware').glob('*/calibration.json')))==src['camera_calibration_sha256']
    proof=run.load(run.verify_file(review['render_receipt']))
    assert proof['initial_scene_sha256']==run.digest(files['physical_scene'])
    assert proof['trajectory_sha256']==run.digest(files['trajectory'])
    assert proof['solver_t0_sha256']==run.digest(files['solver_t0'])
    assert proof['parameter_sha256']==selected['parameter_sha256'] and proof['case']==c
    assert proof['output_mode']=='check' and proof['version']==selected['version']
    refs={v:cv2.imread(str(run.verify_file(f))) for v,f in review['sim_first_frames'].items()}
    assert set(refs)==set(gate.VIEWS)
    hashes={str(p):run.digest(p) for p in (V/'RELEASE.json',V.parent/item['fit_val_merged_receipts']['source'],receipt,
            V/'render_v1.py',HERE/'inspect_frozen.py',HERE/'capture.cu',HERE/'capture.so',
            *(Path(selected['v0_render_package'])/'render_v2'/name for name in
              ('tube_cuda.py','librender_cuda.so','libsurface_cuda.so','libshiguan_v2.so','renderer.cu','shiguan_v2.cu')))}
    prov=dict(scope='Offline diagnostic of existing sealed v1 states only. No new solver run or formal acceptance.',
              release=selected['version'],initial_layout_rule=selected['initial_layout_rule'],candidate=selected['candidate'],
              parameter_sha256=selected['parameter_sha256'],raw_action_path=str(raw/'action_traces.pkl'),
              action_sha256=log['source_action_sha256'],calibration_sha256=src['camera_calibration_sha256'],
              merged_receipt=log,review_status=status['visual_status'],formal_replay_allowed=status['formal_replay_allowed'],
              missing_evidence=status['missing_evidence'],sealed_inputs=row['sealed_native_inputs'],source_hashes=hashes,
              time_policy='Native per-camera capture clock, clipped to action/solver interval. Native interpolated Track state, liquid and motor targets. Error in ms = clipped sim minus capture.',
              depth='Metric optical z from nearest native opaque, transparent and liquid surface, warped with RGB sensor map using nearest samples. Invalid=0.',
              ids='Native mesh body, joining skins of one body. Raised platform = brown wooden top only. Pedestal uses ID 0. Robot, floor, desk, free liquid and no surface = 0.')
    return selected,row,files,refs,prov

def analyze(ctx,reader,row,refs,prov,smoke):
    track=ctx['track']
    case=row['case']
    per=ctx['per_view_union']
    camdata=ctx['camdata']
    union=ctx['union']
    groups=[[] for _ in union]
    offsets={}
    writers={}
    for view,d in camdata.items():
        camera=d['camera']
        assert d['epoch_ms'][0]==row['observations']['frames'][camera]['first_exposure_ms']
        assert d['source'].resolve()==(DATA/'raw/shiguan/val'/case/(camera+'_rgb.mp4')).resolve()
        offsets[view]=1000*(union[per[view]]-d['capture'])
        for j,i in enumerate(per[view]):
            groups[i].append((view,j))
    print('Clock',case,len(union),{v:(len(x),float(x.min()),float(x.max())) for v,x in offsets.items()})
    start=time.monotonic()
    total=0
    for ui,group in enumerate(groups):
        active=list(dict.fromkeys(v for v,j in group))
        reader.current.clear()
        images=dict(zip(active,track.rgb(ui,views=active),strict=True))
        assert set(reader.current)==set(images)
        for v,j in group:
            cam=camdata[v]['camera']
            frame=images[v]
            z,ids=reader.current[v]
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            if j==0:
                delta=cv2.absdiff(frame,refs[v])
                print(cam,'initial delta mean/max',float(delta.mean()),int(delta.max()),'coverage',round(np.mean(z>0),3),'depth',np.round(np.percentile(z[z>0],[1,50,99]),4),'pixels',np.bincount(ids.ravel()))
                if delta.mean()>.15:
                    raise ValueError(('official first RGB discrepancy',case,cam,float(delta.mean())))
                p=dict(prov,intrinsics=reader.intrinsics[v],view=v,source_rgb=str(camdata[v]['source']),
                      exposure_origin_s=ctx['origin_s'],first_frame_abs_mae=float(delta.mean()),
                      first_frame_max_abs=int(delta.max()),native_frames=len(per[v]),
                      gpu=reader.gpu.device,physics_hz=track.physics_hz,liquid_hz=track.liquid_hz)
                if smoke:
                    target=ctx['out']
                    cv2.imwrite(str(target/(cam+'.png')),frame)
                    np.savez(target/(cam+'.npz'),ids=ids,z=z)
                elif not (loc('v1','shiguan',case,cam)/'meta.json').exists():
                    writers[v]=Sink('v1','shiguan',case,cam,reader.included,p)
            if v in writers:
                writers[v].add(j,rgb,z,ids,sim_time_error_ms=offsets[v][j])
            total+=1
        if smoke and total>=smoke and all(v in reader.intrinsics for v in camdata):
            break
        if total%500==0: print(case,total,'frames',round(total/(time.monotonic()-start),2),'fps')
    for v,w in writers.items():
        payload=w.close()
        print('closed',case,v,payload['frames'],payload['valid_percent'],payload['sha256'])
    print('Readout',case,total,'frames',round(total/(time.monotonic()-start),2),'fps')
    if not smoke:
        assert total==sum(len(idx) for idx in per.values())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('--smoke',type=int,default=0)
    args=ap.parse_args()
    case=args.case
    selected,row,files,refs,prov=inspect_case(case)
    if not args.smoke and all((loc('v1','shiguan',case,cam)/'meta.json').exists() for cam in run.CAMERAS):
        print('already present',case)
        return
    original=render_v1.module
    # Use the released loader, adding a hook only at its movie-encoding boundary.
    def hook(path,name,source_edit):
        assert name=='v1_shiguan_renderer'
        def patch(src):
            src=source_edit(src)
            loader='    native = ModuleType("shiguan_render_delivery_v2")'
            encode='    enc_native, enc_10hz, tmp_native, tmp_10hz = {}, {}, {}, {}'
            ready='        gpu.install()'
            assert src.count(loader)==src.count(ready)==1
            src=src.replace(loader,'    assert delivery_src.count('+repr(encode)+') == 1\n    delivery_src = delivery_src.replace('+repr(encode)+', "    return diagnostic(locals())")\n'+loader)
            return src.replace(ready,ready+'\n        native.diagnostic = lambda context: inspect_trace(context,gpu)')
        result=original(path,name,patch)
        def inspect_trace(ctx,gpu):
            reader=Extract(gpu)
            try:
                analyze(ctx,reader,row,refs,prov,args.smoke)
            finally:
                reader.close()
        result.inspect_trace=inspect_trace
        return result
    render_v1.module=hook
    with tempfile.TemporaryDirectory(prefix='shiguan_diag_') as td:
        render_v1.tube(selected,row,files,Path(td),'native',0)
if __name__=='__main__':
    main()

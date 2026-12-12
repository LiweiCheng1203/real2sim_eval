"""Render the already recorded grind_solid validation traces as a read-only diagnostic.

Scope mirrors paired replay tools/render_changed_v1.py, including its original
versus corrected binding. This never authorizes re-simulation of pending layouts.
"""
import argparse
import ctypes
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from binding import ID_NAMES, manifest, prepare, TASK
from build import library
import render_v1
from eval_sink import CAMS, DATA, Sink, loc, read_json as load
import numpy as np
import cv2
cv2.setNumThreads(1)

def install():
    import torch
    import grind_cuda_backend as backend
    instrumented=library()
    original=backend.GrindCudaV2Backend
    class WithLabels(original):
        def __init__(self,**kw):
            assert kw['num_parts']<65535 and len(kw['cmap_bgr'])<32768
            assert (kw['part_ids']>=0).all() and (kw['color_ids']>=0).all()
            # Independent stock render of identical inputs for parity checks.
            self.control=original(**kw)
            kw['so_path']=instrumented
            super().__init__(**kw)
            self.capture=self.lib.capture_frame
            self.capture.restype=ctypes.c_int
            self.capture.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint64]
            self.depth=torch.empty((3,480,640),dtype=torch.float32,device=self.device)
            self.native_z=torch.empty_like(self.depth)
            self.parts=torch.empty((3,480,640),dtype=torch.int32,device=self.device)
            self.native_parts=torch.empty_like(self.parts)
            self.max_z_mismatches=0
            self.max_delta=0
            self.max_mae=0.
            self.checked=0
            self.order=[]
        def render(self,*args,**kw):
            k=self.order.pop(0)
            full,pol=super().render(*args,**kw)
            # Only the original stock .so supplies RGB. The second pass supplies geometry.
            control,_=self.control.render(*args,**kw)
            if self.compare:
                delta=(control[0,k].short()-full[0,k].short()).abs()
                m=int(delta.max())
                self.max_delta=max(m,self.max_delta)
                self.checked+=1
                self.max_mae=max(self.max_mae,float(delta.float().mean()))
                if self.max_mae>0.5:
                    raise RuntimeError(('instrumentation changed RGB',m,float(delta.float().mean())))
            code=self.capture(self.handle,k,self.depth[k].data_ptr(),self.parts[k].data_ptr(),
                torch.cuda.current_stream(self.device).cuda_stream)
            if code!=0:
                raise RuntimeError(('capture_frame',code))
            # Read the native post-occlusion z-buffer. IDs use the same views,
            # optical transform, interpolation and powder threshold as native RGB.
            code=self.capture(self.control.handle,k,self.native_z[k].data_ptr(),self.native_parts[k].data_ptr(),
                torch.cuda.current_stream(self.device).cuda_stream)
            if code!=0:
                raise RuntimeError(('native capture_frame',code))
            return control,pol
        def close(self):
            if hasattr(self,'control'):
                self.control.close()
            if hasattr(self,'handle'):
                super().close()
    backend.GrindCudaV2Backend=WithLabels

def render_stream(engine,output,clocks,indices,fps,t_grid=None,*,p,probe):
    case=p['case']
    assert t_grid is None and engine.source['physics_sha256']==p['trajectory_sha256']
    assert engine.source['action_sha256']==p['action_sha256']
    assert engine.powder_gap_starts_s is None
    p['render_source']=engine.source
    names=engine.base.part_names
    pid={name:i for i,name in ID_NAMES.items()}
    # work_surfaces.grind_surfaces produces bench, mat, raised board, support.
    assert names[:4]==['__static_'+str(i) for i in range(4)],names
    pid.update({'__static_0':0,'__static_1':0,'__static_2':1,'__static_3':0})
    print(case,'Scene parts:',[n for n in names if not n.startswith('__robot_')])
    key=np.array([0 if n.startswith('__robot_') else pid[n] for n in names]+[0],np.uint16)
    assert set(key)==set(ID_NAMES)|{0}
    p['part_names']=names
    times=[np.clip(t,engine.times[0],engine.times[-1]) for t in clocks]
    for raw,src,cam in zip(clocks,indices,CAMS):
        assert np.array_equal(src,np.arange(len(raw)))
        assert len(raw)==load(DATA/'masks'/TASK/'val'/case/(cam+'_masks_meta.json'))['frames_written']
    n=max(map(len,times))
    sys.stdout.flush()
    engine.clock={'exposure':np.column_stack([np.pad(t,(0,n-len(t)),mode='edge') for t in times])}
    backend=engine.base._v2_backend
    writers=[None if probe or (loc('v1',TASK,case,c)/'meta.json').exists()
        else Sink('v1',TASK,case,c,ID_NAMES,p) for c in CAMS]
    start=time.monotonic()
    marks={0,n//2,n-1}
    for i in (sorted(marks) if probe else range(n)):
        backend.order=list(np.argsort(engine.clock['exposure'][i]))
        backend.compare=i in marks
        bgr=engine.render(i)
        assert not backend.order
        z=backend.native_z.cpu().numpy()
        z_ids=backend.depth.cpu().numpy()
        mismatch=int((np.abs(z_ids-z)>1e-5).sum())
        backend.max_z_mismatches=max(backend.max_z_mismatches,mismatch)
        if mismatch>100:
            raise RuntimeError(('unexpected raster divergence vs native',mismatch))
        parts=backend.parts.cpu().numpy()
        parts[z==0]=-1
        assert parts.min()>=-1 and parts.max()<len(names)
        for k,cam in enumerate(CAMS):
            if i>=len(times[k]): continue
            ids=key[parts[k]]
            assert not np.any((z[k]==0)&(ids!=0))
            if probe:
                d=z[k][z[k]>0]
                print(case,i,cam,'m',np.percentile(d,[0,50,100]),'ID pixels',np.bincount(ids.ravel()))
                palette=np.random.default_rng(861).integers(30,244,(20,3),dtype=np.uint8)
                preview=np.concatenate([bgr[k],cv2.applyColorMap(np.uint8(np.minimum(255,z[k]*200)),cv2.COLORMAP_TURBO),
                    np.where((ids>0)[...,None],palette[ids],bgr[k]//3)],axis=1)
                assert cv2.imwrite(str(probe/f'{case}_{i}_{cam}.png'),preview)
            if writers[k]:
                writers[k].add(i,bgr[k][:,:,::-1].copy(),z[k],ids,1000*(times[k][i]-clocks[k][i]))
        if i%100==49:
            print(case,i+1,'/',n,round((i+1)*3/(time.monotonic()-start),1),'images/s')
    p.update(max_z_mismatches=backend.max_z_mismatches,rgb_source='stock render_v2 libgrind_cuda.so',checked_native_rgb=backend.checked,diagnostic_delta_max=backend.max_delta,diagnostic_mae_max=backend.max_mae)
    print(case,'native control comparison',backend.checked,backend.max_delta,backend.max_mae,'z disagreements',backend.max_z_mismatches,'elapsed',time.monotonic()-start)
    for k,w in enumerate(writers):
        if w:
            m=w.close()
            print(case,CAMS[k],m['frames'],round(m['valid_percent'],2),'max hold ms',max(map(abs,m['sim_time_error_ms'])))
    return list(map(len,times))

def main():
    from functools import partial
    ap=argparse.ArgumentParser()
    ap.add_argument('--probe',type=Path,help='Write first/middle/last visual checks only')
    ap.add_argument('--audit', action='store_true')
    ap.add_argument('cases',nargs='*')
    args=ap.parse_args()
    if args.probe: args.probe.mkdir(parents=True,exist_ok=True)
    release=manifest()
    if not args.audit: install()
    for c in args.cases or sorted(release):
        if not (args.probe or args.audit) and all((loc('v1',TASK,c,cam)/'meta.json').exists() for cam in CAMS):
            print(c,'already published')
            continue
        print('Preparing',c)
        sel,row,files,p=prepare(c,release[c])
        if args.audit:
            print(c,p['source'],p['trajectory_sha256'],p['initial_review'])
            continue
        with TemporaryDirectory(prefix='grind_v1_',dir='/dev/shm') as td:
            render_v1.ship_movies=partial(render_stream,p=p,probe=args.probe)
            render_v1.grind(sel,row,files,Path(td),'native',0)
        gc.collect()
if __name__=='__main__': main()

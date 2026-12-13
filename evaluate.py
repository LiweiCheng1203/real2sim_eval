"""Evaluate paired simulated streams on every recorded RGB exposure in VAL."""
import argparse,csv,gzip,os,sys,hashlib,time,pickle,itertools
from pathlib import Path
import numpy as np
import cv2,av,torch
from eval_sink import DATA,CAMS,H,W,read_json,atomic,loc,frames
from metrics import BASE,calibration,registered,objects,Surface,Visual,surface_stats
R2W=Path('/mnt/data/clw/project/real2worlds2real/real2sim/src')
sys.path.insert(0,str(R2W))
from calibrated_scene_reconstruction.core.geometry import mask_iou
cv2.setNumThreads(1)
torch.set_num_threads(1)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
VERSIONS=('v1','mujoco')
TASKS=('align','grind_solid','shiguan')
FIELDS=['frame','exposure_ms','sim_minus_rgb_ms','psnr_db','ssim','lpips_alex','n_ref','n_sim','tp','object_f1','depth_quality','position_quality','surface_precision','surface_recall','surface_f1_1cm','visible_voxel_iou_1cm','valid_ref','valid_pred_on_ref','recall_hits','precision_hits','voxels_ref','voxels_pred','voxels_common']
RESULT=Path(os.environ.get('R2S_LEDGER_ROOT', BASE/'results'))/'streams'
def cases():
    for task in TASKS:
        ids=sorted(p.name for p in (DATA/'raw'/task/'val').glob('*') if p.is_dir())
        assert len(ids)==20
        for case in ids:
            for cam in CAMS: yield task,case,cam
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def source(p,kind):
    with av.open(str(p)) as c:
        stream=c.streams.video[0]
        stream.thread_count=2
        for frame in c.decode(stream):
            if kind=='rgb': val=frame.to_ndarray(format='rgb24')
            else:
                assert frame.format.name==kind,(p,frame.format.name)
                val=frame.to_ndarray()
            assert val.shape[:2]==(H,W)
            yield np.ascontiguousarray(val)

def check_inputs(task,case,cam):
    rel=Path(task)/'val'/case
    raw=DATA/'raw'/rel
    mask=DATA/'masks'/rel
    depth=DATA/'depth'/rel
    mm=read_json(mask/(cam+'_masks_meta.json'))
    dm=read_json(depth/(cam+'_depth.stats.json'))
    md=read_json(depth/'depth_metadata.json')
    meta=md['streams'][cam+'_depth']
    assert md['depth_unit_m']==.0001 and md['invalid_value']==0 and md['source_episode']=='raw/'+str(rel)
    assert md['coordinate_frame']=='hardware-rectified ir_left pinhole frame'
    ca=read_json(DATA/'depth/camera_alignment.json')['cameras'][cam]
    for k in ('H_ir_rect_to_rgb_undist','R_rgb_from_ir_rect','baseline_m'):
        assert np.allclose(meta[k],ca[k])
    assert mm['status']==dm['status']=='ok' and mm['source_video']==str(Path('raw')/rel/(cam+'_rgb.mp4'))
    assert mm['cam']==dm['cam']==cam and mm['sub_rel']==dm['sub_rel']==str(rel)
    with open(raw/'image_timestamps.pkl','rb') as f: ct=pickle.load(f)
    ts=np.array(ct[cam+'_rgb'],dtype=np.int64)
    assert np.array_equal(ts,ct[cam+'_ir_left']) and np.array_equal(ts,ct[cam+'_ir_right'])
    assert np.all(np.diff(ts)>=0)
    assert len(ts)==mm['frames_written']==dm['frames_written']==meta['frames']==read_json(raw/'image_metadata.json')[cam+'_rgb']['frames']
    src=[raw/(cam+'_rgb.mp4'),depth/(cam+'_depth.mkv'),mask/(cam+'_masks.mkv')]
    assert src[1].stat().st_size==dm['file_bytes'] and src[2].stat().st_size==mm['file_bytes']
    action=sha(raw/'action_traces.pkl')
    sim={}
    for ver in VERSIONS:
        a=read_json(loc(ver,task,case,cam)/'meta.json')
        assert (a['version'],a['task'],a['case'],a['cam'],a['frames'])==(ver,task,case,cam,len(ts))
        p=a['provenance']
        assert p.get('action_sha256',p.get('recorded_actions_sha256'))==action,(task,case,cam,ver,'action mismatch')
        assert len(a['sim_time_error_ms'])==len(ts) and np.isfinite(a['sim_time_error_ms']).all()
        sim[ver]=a
    lut=np.zeros(256,'u1')
    known={0}
    for k,inst in mm['instances'].items():
        known.add(int(k))
        if inst['prompt']!='robot arm': lut[int(k)]=int(k)
    return src,ts,mm,sim,lut,known

def evaluate(task,case,cam,vis,surf,batch,limit=0):
    start=time.monotonic()
    dest=RESULT/task/case/cam
    if not limit and (dest/'verified.json').exists(): return
    src,ts,mm,sim,lut,known=check_inputs(task,case,cam)
    iters=[source(p,k) for p,k in zip(src,['rgb','gray16le','gray'])]
    iters.extend(frames(loc(v,task,case,cam)) for v in VERSIONS)
    xy=calibration(cam)[0]
    n=len(ts) if not limit else min(len(ts),limit)
    out={}
    for ver in VERSIONS:
        a=sim[ver]
        npmax=max(map(int,a['ids']))
        out[ver]=dict(scores=[],pairs=[],areas=[],npmax=npmax)
    for j in range(0,n,batch):
        k=min(batch,n-j)
        ims=np.empty((k,2,2,H,W,3),'u1')
        zs=np.empty((k,2,2,H,W),'f4')
        counts=np.empty((k,2,6),'f8')
        for h in range(k):
            i=j+h
            rgb,d16,graw,*pred=[next(it) for it in iters]
            if not set(np.flatnonzero(np.bincount(graw.ravel()))).issubset(known):raise ValueError('unknown SAM ID')
            g=cv2.LUT(graw,lut)
            zg=registered(cam,d16)
            for idx,(ver,(im,zp,p)) in enumerate(zip(VERSIONS,pred)):
                ims[h,idx,0]=rgb
                ims[h,idx,1]=im
                zs[h,idx,0]=zg
                zs[h,idx,1]=zp
                o=out[ver]
                row,pairs,areas=objects(xy,zg,zp,g,p,o['npmax'])
                if i in (0,n//2,n-1):
                    for pair in pairs:
                        assert abs(mask_iou(g==pair[0],p==pair[1])-pair[2])<1e-10
                counts[h,idx]=row
                o['pairs'].extend([i,*pair] for pair in pairs)
                o['areas'].append(areas)
        img_t=torch.from_numpy(ims.reshape(-1,2,H,W,3)).cuda(non_blocking=True)
        z_t=torch.from_numpy(zs.reshape(-1,2,H,W)).cuda(non_blocking=True)
        s=surf(cam,z_t)
        visual=vis(img_t).cpu().numpy().reshape(k,2,3)
        surface=s.cpu().numpy().reshape(k,2,8)
        assert np.isfinite(visual).all()
        for h in range(k):
            i=j+h
            for idx,ver in enumerate(VERSIONS):
                cnt=surface[h,idx]
                out[ver]['scores'].append([i,int(ts[i]),sim[ver]['sim_time_error_ms'][i],*visual[h,idx],
                    *counts[h,idx],*surface_stats(cnt),*cnt[:7]])
    if not limit:
        if any(next(it,None) is not None for it in iters): raise ValueError('extra frames')
        dest.mkdir(exist_ok=True,parents=True)
    for ver,o in out.items():
        rows=o['scores']
        assert len(rows)==n
        if not limit:
            with gzip.open(dest/(ver+'.csv.gz'),'wt',compresslevel=3,newline='') as f:
                w=csv.writer(f)
                w.writerow(FIELDS)
                w.writerows(rows)
            np.savez_compressed(dest/(ver+'_instances.npz'),areas=np.array(o['areas'],dtype='i4'),
                                pairs=np.array(o['pairs'],dtype='f8').reshape(-1,9))
        else: print(ver,'sample',dict(zip(FIELDS,map(float,rows[0]))))
    if not limit:
        atomic(dest/'verified.json',dict(task=task,case=case,cam=cam,n=n,first_ms=int(ts[0]),last_ms=int(ts[-1]),
            fps=mm['fps'],gaps_gt_1_5_period=int(np.sum(np.diff(ts)>1500/mm['fps'])),
            sam_labels={k:v['prompt'] for k,v in mm['instances'].items()},
            source_sha256={str(p):sha(p) for p in src},sim=sim,
            result_sha256={p.name:sha(p) for p in dest.glob('*') if p.name.endswith(('.npz','.csv.gz'))}))
    duration=time.monotonic()-start
    print('SCORED',task,case,cam,2*n,'frames',round(duration,2),'s',round(2*n/duration,2),'fps',flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--stride',type=int,default=1)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--batch',type=int,default=6)
    ap.add_argument('--only',nargs='+')
    args=ap.parse_args()
    jobs=[job for job in cases() if not args.only or '/'.join(job) in args.only]
    jobs=jobs[args.start::args.stride]
    if not jobs: raise ValueError('No jobs')
    with torch.inference_mode():
        vis=Visual()
        surf=Surface()
        for job in jobs:
            evaluate(*job,vis,surf,args.batch,args.limit)
if __name__=='__main__': main()

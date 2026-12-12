"""Read the three delivered native MuJoCo trajectories. Never rewrite scene files."""
from pathlib import Path
import os, sys, time, re, argparse, pickle, hashlib
from eval_sink import Sink,loc,CAMS,DATA,read_json,H,W
import cv2,numpy as np,mujoco as mj
from OpenGL import GL
cv2.setNumThreads(1)
M=Path('/mnt/data/clw/scenes_mujoco4')
PATHS={'shiguan':M/'shiguan/refinement_03/experiments/rack_pegs',
       'grind_solid':M/'grind_solid/iteration_01/runs','align':M/'align_v3/runs'}
REPORTS={'shiguan':'receipt.json','align':'score.json','grind_solid':'metrics.json'}

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def label(task,body,g):
    if body=='world':
        if g in ('platform','measuring_cylinder'): return g
        return ''
    if body.startswith(('left_','right_','grain')): return ''
    if body.startswith(('cell_','peg_','dowel_')): return 'sorting_board'
    if task=='grind_solid' and body=='rack' and g.startswith('tube'):
        return 'tube'+re.search(r'\d+$',g)[0]
    return body

def geometry(m,r,gt,check):
    # Same MuJoCo ID render as Renderer.render. Read the color and Z buffers
    # from one pass, so the IDs and optical depths refer to the same hit.
    sc=r.scene
    for g in sc.geoms[:sc.ngeom]:
        if g.rgba[3]>0: g.rgba[3]=1.
    flags=sc.flags.copy()
    sc.flags[mj.mjtRndFlag.mjRND_SEGMENT]=1
    sc.flags[mj.mjtRndFlag.mjRND_IDCOLOR]=1
    a=np.empty((H,W,3),np.uint8)
    b=np.empty((H,W),'f4')
    mj.mjr_render(r._rect,sc,r._mjr_context)
    mj.mjr_readPixels(a,b,r._rect,r._mjr_context)
    sc.flags[:]=flags
    lut=np.zeros(sc.ngeom+1,'u2')
    for g in sc.geoms[:sc.ngeom]:
        if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.segid!=-1: lut[g.segid+1]=gt[g.objid]
    assert sc.ngeom<65535
    idx=a[::-1,:,0].astype('u2')+(a[::-1,:,1].astype('u2')<<8)
    ids=lut[idx]
    near=np.float32(m.vis.map.znear*m.stat.extent)
    far=np.float32(m.vis.map.zfar*m.stat.extent)
    c=np.float32(-.5)*(-(far+near)/(far-near))-np.float32(.5)
    e=np.float32(-.5)*(-(np.float32(2)*far*near)/(far-near))
    z=(e/(b[::-1].astype('f8')+c)).astype('f4')
    if check:
        r.enable_depth_rendering()
        native=r.render()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        seg=r.render()
        r.disable_segmentation_rendering()
        assert np.max(np.abs(z-native))<1.e-5, np.max(np.abs(z-native))
        assert np.array_equal(ids,np.where(seg[:,:,1]==mj.mjtObj.mjOBJ_GEOM,gt[seg[:,:,0]],0))
    z[idx==0]=0.
    return z,ids

def render(task,case,cams,smoke):
    t=time.monotonic()
    src=PATHS[task]/case
    base=DATA/'raw'/task/'val'/case
    report=read_json(src/REPORTS[task])
    action=sha(base/'action_traces.pkl')
    assert action==report.get('action_sha256',report.get('source_sha256')) and case==report['case']
    with open(base/'image_timestamps.pkl','rb') as f: clocks=pickle.load(f)
    with np.load(src/'trajectory.npz') as z:
        times=z['wall_ns']
        q=z['qpos']
        assert len(times)==len(q) and np.isfinite(q).all() and np.all(np.diff(times)>0)
    if task=='shiguan':
        from draw import Painter
        from render import lens,nearest
        painter=Painter(case,'rack_pegs')
        m,d,r=painter.m,painter.d,painter.r
        assert np.array_equal(painter.q,q)
    else:
        if task=='align':
            from optics import lens,nearest
        else:
            from video_utils import lens,nearest
        m=mj.MjModel.from_xml_path(str(src/'scene.xml'))
        d=mj.MjData(m)
        r=mj.Renderer(m,H,W,max_geom=2000)
    assert m.nq==q.shape[1] and abs(m.opt.timestep*960-1)<1e-6
    labels=[label(task,m.body(m.geom_bodyid[k]).name,m.geom(k).name) for k in range(m.ngeom)]
    names={j+1:s for j,s in enumerate(sorted(set(labels)-{''}))}
    inverse={s:j for j,s in names.items()}
    gt=np.array([inverse.get(s,0) for s in labels],'u2')
    prov=dict(source=str(src),action_sha256=action,actions=report['actions'],xml_sha256=sha(src/'scene.xml'),
              trajectory_sha256=sha(src/'trajectory.npz'),steps=len(times)-1,mujoco=mj.__version__,
              gpu=GL.glGetString(GL.GL_RENDERER).decode(),timing='nearest recorded RGB exposure on 960 Hz timeline',
              depth='Z-buffer, front of visible geometry including glass, same RGB lens; 0 for no ray hit')
    try:
        for cam in cams:
            if not smoke and (loc('mujoco',task,case,cam)/'meta.json').exists(): continue
            j=CAMS.index(cam)
            ts=np.asarray(clocks[cam+'_rgb'],dtype=np.int64)*1000000
            steps=nearest(times,ts)
            errors=(times[steps]-ts)/1e6
            assert np.max(abs(errors))<=.521, (case,cam,errors.min(),errors.max())
            maps=lens(j)
            xy=cv2.convertMaps(*maps,cv2.CV_16SC2,nninterpolation=True)
            s=Sink('mujoco',task,case,cam,names,prov) if not smoke else None
            if s is not None: assert len(ts)==s.n
            start=time.monotonic()
            if smoke: print(case,cam,len(steps),names,prov['gpu'],flush=True)
            frames=range(len(ts)) if not smoke else sorted(set([0,len(ts)//2,len(ts)-1]+list(range(min(smoke,len(ts))))))
            for i in frames:
                k=int(steps[i])
                if task=='shiguan':
                    rgb=painter.frame(k,j)[:,:,::-1]
                    r.update_scene(d,camera=cam)
                else:
                    d.qpos[:]=q[k]
                    mj.mj_forward(m,d)
                    r.update_scene(d,camera=cam)
                    rgb=cv2.remap(r.render(),*maps,cv2.INTER_LINEAR)
                z,ids=geometry(m,r,gt,smoke or i==0)
                z=cv2.remap(z,*xy,cv2.INTER_NEAREST)
                ids=cv2.remap(ids,*xy,cv2.INTER_NEAREST)
                if s is not None: s.add(i,rgb,z,ids,errors[i])
                elif i==0:
                    print('id pixel counts',np.bincount(ids.ravel()),'valid',np.mean(z>0),'Z median',np.median(z[z>0]),flush=True)
                    cv2.imwrite('logs/'+task+'_'+case+'_'+cam+'.jpg',np.hstack([rgb[:,:,::-1],cv2.applyColorMap(np.uint8(np.clip(z*260,0,255)),cv2.COLORMAP_TURBO),cv2.applyColorMap(np.uint8(ids*19),cv2.COLORMAP_TURBO)]))
            if s is not None: s.close()
            print(task,case,cam,len(frames),'fps',round(len(frames)/(time.monotonic()-start),2),'total_s',round(time.monotonic()-t,1),flush=True)
    finally:
        r.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=PATHS)
    ap.add_argument('--cases',nargs='+')
    ap.add_argument('--cams',choices=CAMS,nargs='+',default=list(CAMS))
    ap.add_argument('--smoke',type=int,default=0)
    ap.add_argument('--stride',type=int,default=1)
    ap.add_argument('--start',type=int,default=0)
    args=ap.parse_args()
    sys.path.insert(0,str(M/{'align':'align_v3','shiguan':'shiguan/refinement_03','grind_solid':'grind_solid'}[args.task]/'src'))
    case_ids=sorted(p.name for p in (DATA/'raw'/args.task/'val').glob('*') if p.is_dir())
    assert len(case_ids)==20
    for case in (args.cases or case_ids)[args.start::args.stride]:
        assert case in case_ids
        render(args.task,case,args.cams,args.smoke)

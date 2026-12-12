"""Independent dense KD-tree, set, linear assignment and scalar metric checks on all tasks/views."""
import itertools,json,os
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
import numpy as np
import torch
from torchmetrics.image import StructuralSimilarityIndexMeasure,PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from evaluate import *

def reference(xy,zg,zp,g,p):
    # Deliberately independent of CUDA voxel indexing and the C++ medians.
    ray=np.dstack((xy,np.ones_like(zg)))
    cg=ray*zg[:,:,None]
    cp=ray*zp[:,:,None]
    G=cg[zg>0]; P=cp[(zp>0)&(zg>0)]
    def hits(a,b):
        return int((cKDTree(b).query(a,distance_upper_bound=0.01,workers=2)[0]<0.01).sum())
    def vox(a):
        return set(map(tuple,np.floor(a*100.).astype(np.int32)))
    vg,vp=vox(G),vox(P)
    expected=np.array([len(G),len(P),hits(G,P),hits(P,G),len(vg),len(vp),len(vp&vg),0])
    aa,bb=[np.unique(x[x>0]) for x in (g,p)]
    ious=np.zeros((len(aa),len(bb)))
    for i,a in enumerate(aa):
        for j,b in enumerate(bb): ious[i,j]=mask_iou(g==a,p==b)
    u,v=linear_sum_assignment(np.where(ious>=.5,1000.+ious,0.),maximize=True)
    depth=pos=0.
    tp=0
    for i,j in zip(u,v):
        if ious[i,j]<.5: continue
        tp+=1
        A=(g==aa[i])&(zg>0)
        B=(p==bb[j])&(zp>0)
        if A.any() and B.any():
            depth+=np.exp(-np.abs(zg[A&B].astype(float)-zp[A&B])/.05).sum()/A.sum()
            pos+=np.exp(-np.linalg.norm(np.median(cg[A],axis=0)-np.median(cp[B],axis=0))/.05)
    ng,ns=len(aa),len(bb)
    den=ng+ns-tp
    return expected,np.array([ng,ns,tp,2*tp/(ng+ns),depth/den,pos/den])

def synthetic(s):
    xy=calibration(CAMS[0])[0]
    g=np.zeros((H,W),'u1'); p=g.astype('u2')
    g[0:10,:10]=1; p[:10,:5]=1
    ones=np.ones_like(g,'f4')
    scores=objects(xy,ones,ones,g,p,1)[0]
    np.testing.assert_allclose(scores[[0,1,2,3,4]],[1,1,1,1,.5])
    p[0,0]=0
    np.testing.assert_allclose(objects(xy,ones,ones,g,p,1)[0],[1,1,0,0,0,0])
    p=g.astype('u2')
    p[10:20,:10]=3
    np.testing.assert_allclose(objects(xy,ones,ones,g,p,3)[0],[1,2,1,2/3,.5,.5])
    np.testing.assert_allclose(objects(xy,ones*0,ones,g,p,3)[0],[1,2,1,2/3,0,0])
    z=np.stack([np.stack([ones,ones]),np.stack([ones,ones*0]),np.stack([ones,ones*1.02])])
    vals=s(CAMS[0],torch.tensor(z,device='cuda')).cpu().numpy()
    assert surface_stats(vals[0])==(1.,1.,1.,1.) and surface_stats(vals[1])==(0.,0.,0.,0.) and surface_stats(vals[2])==(0.,0.,0.,0.)
    print('PASS synthetic: exact 0.5 threshold, FN/FP, missing depth, identical/empty/offset surfaces')
@torch.inference_mode()
def verify():
    s,v=Surface(),Visual()
    synthetic(s)
    m=[PeakSignalNoiseRatio(data_range=1.).cuda(),StructuralSimilarityIndexMeasure(data_range=1.).cuda(),
       LearnedPerceptualImagePatchSimilarity(net_type='alex',normalize=True).cuda().eval()]
    audit=[]
    for task,case in [('align','P001'),('shiguan','P010'),('grind_solid','G103')]:
        for cam in CAMS:
            src,ts,mm,sim,lut,known=check_inputs(task,case,cam)
            xy=calibration(cam)[0]
            streams=[source(p,k) for p,k in zip(src,['rgb','gray16le','gray'])]
            i={'base_0':0,'left_wrist_0':len(ts)//2,'right_wrist_0':len(ts)-1}[cam]
            real,d16,g0=[next(itertools.islice(it,i,None)) for it in streams]
            zg=registered(cam,d16)
            g=lut[g0]
            for ver in VERSIONS:
                pic,zp,p=next(itertools.islice(frames(loc(ver,task,case,cam)),i,None))
                z=np.stack([zg,zp])[None]
                c=s(cam,torch.from_numpy(z).cuda()).cpu().numpy()[0]
                counts=objects(xy,zg,zp,g,p,int(p.max()))[0]
                expected,stats=reference(xy,zg,zp,g,p)
                assert np.array_equal(c,expected),(ver,task,case,cam,c,expected)
                np.testing.assert_allclose(counts,stats,rtol=1e-9,atol=1e-10)
                rgb=torch.from_numpy(np.stack([real,pic])).cuda()
                actual=v(rgb[None]).cpu().numpy()[0]
                a,b=rgb.permute(0,3,1,2).float()/255.
                ref=np.array([float(metric(b[None],a[None])) for metric in m])
                for metric in m:metric.reset()
                np.testing.assert_allclose(actual,ref,rtol=3e-5,atol=1e-5)
                path=RESULT/task/case/cam/(ver+'.csv.gz')
                if path.is_file():
                    with gzip.open(path,'rt') as f: row=list(csv.DictReader(f))[i]
                    np.testing.assert_allclose([float(row[k]) for k in FIELDS[3:16]],np.r_[ref,stats,surface_stats(expected)],rtol=5e-5,atol=2e-5)
                audit.append(dict(task=task,case=case,cam=cam,version=ver,frame=i,counts=c.tolist(),
                           visual_abs_max=float(abs(actual-ref).max()),objects_abs_max=float(abs(counts-stats).max()),csv_checked=path.is_file()))
                print('PASS',task,case,cam,i,ver,'CSV',path.is_file())
    atomic(BASE/'results'/'independent_checks.json',audit)
if __name__=='__main__': verify()

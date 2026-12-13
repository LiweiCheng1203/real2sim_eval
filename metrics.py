"""Reference-camera geometry and full-resolution D.1 scores."""
from pathlib import Path
import ctypes as ct
import numpy as np
import cv2
from eval_sink import DATA,H,W,CAMS,read_json
from functools import lru_cache
BASE=Path(__file__).resolve().parent

@lru_cache
def calibration(cam):
    cal=read_json(next((DATA/'hardware').glob('*/calibration.json')))
    meta=read_json(DATA/'depth/camera_alignment.json')['cameras'][cam]
    k=cal['cameras'][meta['calibration_key']]['intrinsics']
    assert np.allclose([k['fx'],k['fy'],k['cx'],k['cy']],[meta['fx_used_for_depth'],meta['fy_rgb'],meta['cx_rgb'],meta['cy_rgb']])
    v,u=np.indices((H,W),dtype='f8')
    x=(u-k['cx'])/k['fx']
    y=(v-k['cy'])/k['fy']
    k1,k2,p1,p2,k3=k['coefficients']
    r2=x*x+y*y
    f=1+r2*(k1+r2*(k2+k3*r2))
    xy=np.stack((x*f+2*p1*x*y+p2*(r2+2*x*x),y*f+p1*(r2+2*y*y)+2*p2*x*y),axis=-1)
    # Inverse Brown-Conrady: RGB pixel -> undistorted optical ray.
    # H maps rectified IR pixels to *undistorted* RGB pixels. No fitted offsets.
    und=xy*[k['fx'],k['fy']]+[k['cx'],k['cy']]
    Hinv=np.linalg.inv(meta['H_ir_rect_to_rgb_undist'])
    uv=cv2.perspectiveTransform(und,Hinv).astype('f4')
    mapping=cv2.convertMaps(uv,None,cv2.CV_16SC2,nninterpolation=True)[0]
    R=np.array(meta['R_rgb_from_ir_rect'])
    # z_ir = z_rgb * (R.T @ ray_rgb)[2], metadata describes rotation only.
    scale=np.float32(1.e-4/(R[2,2]+xy@R[:2,2]))
    return np.ascontiguousarray(xy),mapping,scale

def registered(cam,d16):
    _,mapping,scale=calibration(cam)
    assert d16.dtype==np.uint16 and d16.shape==(H,W)
    return cv2.remap(d16,mapping,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)*scale

@lru_cache
def object_lib():
    lib=ct.CDLL(str(BASE/'build/objects.so'))
    lib.objects.argtypes=[ct.c_void_p]*5+[ct.c_int]*2+[ct.c_void_p]*3
    return lib
def objects(xy,zg,zp,g,p,max_id):
    assert xy.shape==(*g.shape,2) and g.shape==p.shape==zg.shape==zp.shape
    assert 0<=max_id<=65535 and xy.dtype==np.float64 and zg.dtype==zp.dtype==np.float32
    assert g.dtype==np.uint8 and p.dtype==np.uint16
    src=xy,zg,zp,g,p
    assert all(v.flags.c_contiguous for v in src)
    result=np.empty(6,'f8')
    pairs=np.empty((256,8),'f8')
    areas=np.zeros(257+max_id,'i4')
    n=object_lib().objects(*(a.ctypes.data for a in src),g.size,max_id,result.ctypes.data,pairs.ctypes.data,areas.ctypes.data)
    if n<0: raise ValueError('unexpected ID')
    return result,pairs[:n].copy(),areas

class Surface:
    def __init__(self):
        import torch
        self.lib=ct.CDLL(str(BASE/'build/surface.so'))
        self.lib.surface.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_void_p]
        self.xy={c:torch.as_tensor(calibration(c)[0],device='cuda') for c in CAMS}
    def __call__(self,cam,z):
        import torch
        assert z.dtype==torch.float32 and z.is_contiguous() and z.is_cuda and z.shape[1:]==(2,H,W)
        batch=len(z)
        cells=z.new_empty((batch,1<<20,4),dtype=torch.int32)
        links=torch.empty_like(z,dtype=torch.int32)
        counts=z.new_zeros((batch,8),dtype=torch.int32)
        rv=self.lib.surface(*(u.data_ptr() for u in (self.xy[cam],z,cells,links,counts)),batch,torch.cuda.current_stream().cuda_stream)
        if rv: raise RuntimeError('CUDA surface error '+str(rv))
        return counts
def surface_stats(counts):
    ng,npred,ghit,phit,vg,vp,vi,bad=map(int,counts)
    if bad or not ng or not (0<=ghit<=ng and 0<=phit<=npred and 0<=vi<=min(vg,vp)):
        raise ValueError(counts)
    pr=phit/npred if npred else 0.
    rec=ghit/ng
    f=2*pr*rec/(pr+rec) if pr+rec else 0.
    return pr,rec,f,vi/(vg+vp-vi)

class Visual:
    """Per-image TorchMetrics, following 3DGRUT, using D.1's AlexNet backbone."""
    def __init__(self,device='cuda'):
        from torchmetrics.functional.image.lpips import _NoTrainLpips
        self.alex=_NoTrainLpips(net='alex').to(device).eval()
    def __call__(self,imgs):
        import torch
        from torchmetrics.functional.image import peak_signal_noise_ratio,structural_similarity_index_measure
        assert imgs.shape[1:]==(2,H,W,3) and imgs.dtype==torch.uint8
        im=imgs.permute(0,1,4,2,3).to(dtype=torch.float32)/255.
        a,b=im[:,0].contiguous(),im[:,1].contiguous()
        psnr=peak_signal_noise_ratio(a,b,data_range=1.,dim=(1,2,3),reduction='none')
        ssim=structural_similarity_index_measure(a,b,data_range=1.,reduction='none')
        lp=self.alex(a,b,normalize=True)
        return torch.stack([v.reshape(-1) for v in (psnr,ssim,lp)],dim=1)

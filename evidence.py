"""Review actual input pixels and registered output at three time points per camera."""
import numpy as np,cv2
from concurrent.futures import ThreadPoolExecutor
from evaluate import check_inputs,calibration,registered,objects,frames,loc,CAMS,VERSIONS,source,BASE
cv2.setNumThreads(1)
dest=BASE/'results'/'examples'
def first(task,case,cam):
    src,ts,mm,sim,lut,known=check_inputs(task,case,cam)
    refs=[source(p,kind) for p,kind in zip(src,('rgb','gray16le','gray'))]
    sims=[frames(loc(v,task,case,cam)) for v in VERSIONS]
    colors=np.uint8([[(j*73)%180,160+(j*47)%90,235] for j in range(256)])
    colors=cv2.cvtColor(colors[:,None,:],cv2.COLOR_HSV2BGR).reshape(-1,3)
    colors[0]=[29,23,21]
    def show(rgb,z,ids,palette):
        depth=cv2.applyColorMap(np.clip(z*(255/1.25),0,255).astype('u1'),cv2.COLORMAP_TURBO)
        depth[z==0]=0
        return np.hstack([rgb[:,:,::-1],depth,palette[ids]])
    def write(pic,part):
        p=dest/f'{task}_{case}_{cam}_{part}.jpg'
        assert cv2.imwrite(str(p),cv2.resize(pic,(1440,1080),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,89])
    for i,(real,d16,raw,*simfr) in enumerate(zip(*refs,*sims,strict=True)):
        if i not in (0,len(ts)//2,len(ts)-1):continue
        g=lut[raw]
        zg=registered(cam,d16)
        panels=[show(real,zg,g,colors)]
        for rgb,zp,p in simfr:
            mx=int(p.max())
            a=np.tile(np.uint8([164,54,251]),(mx+1,1))
            a[0]=colors[0]
            _,pairs,_=objects(calibration(cam)[0],zg,zp,g,p,mx)
            for r,s,*_ in pairs:a[int(s)]=colors[int(r)]
            panels.append(show(rgb,zp,p,a))
        write(np.vstack(panels),0 if not i else (2 if i==len(ts)-1 else 1))
    assert i==len(ts)-1
    print(task,case,cam,len(ts),flush=True)
if __name__=='__main__':
    dest.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(first,t,c,v) for t,c in [('shiguan','P010'),('grind_solid','G103'),('align','P001')] for v in CAMS]
        for job in jobs:job.result()

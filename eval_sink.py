"""Lossless frame cache for the frozen native renderers. No pip dependency except NumPy."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import numpy as np

ROOT=Path(os.getenv("EVAL_CACHE", "/mnt/data/clw/inference/real2sim_eval_20261212/cache"))
DATA=Path("/mnt/data/clw/datasets/real2sim_5tasks")
CAMS=("base_0","left_wrist_0","right_wrist_0")
H,W=480,640
L=ct.CDLL("liblz4.so.1")
L.LZ4_compressBound.argtypes=[ct.c_int]
L.LZ4_compress_default.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
L.LZ4_decompress_safe.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
def read_json(path):
    return json.loads(Path(path).read_bytes())
def atomic(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n')
    tmp.replace(path)
def loc(version,task,case,cam):
    return ROOT/version/task/case/cam

class Sink:
    """Accept contiguous, exposure-ordered images. Publish only after all expected frames."""
    def __init__(self,version,task,case,cam,id_to_name,provenance):
        self.path=loc(version,task,case,cam)
        self.path.mkdir(exist_ok=True,parents=True)
        assert cam in CAMS and version in ('v1','mujoco')
        self.meta=dict(version=version,task=task,case=case,cam=cam,provenance=provenance)
        self.names=id_to_name
        self.n=read_json(DATA/'masks'/task/'val'/case/(cam+'_masks_meta.json'))['frames_written']
        self.file=(self.path/'frames.part').open("wb",buffering=4<<20)
        self.times=[]
        self.present=set()
        self.count=0
        self.digest=hashlib.sha256()
        self.buf=ct.create_string_buffer(L.LZ4_compressBound(H*W*4))
        if (self.path/'meta.json').exists():
            self.file.close()
            raise FileExistsError(str(self.path/'meta.json'))
    def add(self,index,rgb,depth,ids,sim_time_error_ms=0.):
        if index!=len(self.times) or index>=self.n:
            raise ValueError((self.path,index,len(self.times),self.n))
        assert rgb.shape==(H,W,3) and rgb.dtype==np.uint8 and depth.shape==ids.shape==(H,W)
        assert np.issubdtype(ids.dtype,np.integer) and ids.min()>=0 and ids.max()<=65535
        z=np.asarray(depth,dtype='<f4')
        if not np.isfinite(z).all() or z.min()<0: raise ValueError('Depth must be finite >=0, invalid=0')
        valid=z>0
        self.count+=int(np.count_nonzero(valid))
        u=ids.astype('<u2',copy=False)
        self.present.update(np.flatnonzero(np.bincount(u.ravel())).tolist())
        self.times.append(float(sim_time_error_ms))
        # Shuffle the bytes of float Z to compress constant backgrounds and smooth planes.
        for arr in (rgb,np.ascontiguousarray(z).view('u1').reshape(-1,4).T,u):
            a=np.ascontiguousarray(arr)
            size=L.LZ4_compress_default(a.ctypes.data,self.buf,a.nbytes,len(self.buf))
            if size<=0: raise IOError('LZ4 compression error')
            hdr=struct.pack("<I",size)
            block=memoryview(self.buf).cast('B')[:size]
            self.file.write(hdr)
            self.file.write(block)
            self.digest.update(hdr)
            self.digest.update(block)
    def close(self):
        self.file.close()
        names={int(k):str(v) for k,v in self.names.items()}
        missing=self.present-set(names)-{0}
        if len(self.times)!=self.n or missing or not self.count: raise ValueError((self.path,len(self.times),self.n,missing,self.count))
        self.meta.update(frames=self.n,ids=names,present=sorted(self.present),sim_time_error_ms=self.times,
                         sha256=self.digest.hexdigest(),valid_percent=100*self.count/(self.n*H*W),format='rgb8-z32le-id16le-lz4-v1')
        (self.path/'frames.part').replace(self.path/'frames.lz4')
        atomic(self.path/'meta.json',self.meta)
        return self.meta

def frames(path):
    """Read and verify all frames. Consumers must exhaust the iterator to validate the digest."""
    meta=read_json(path/'meta.json')
    digest=hashlib.sha256()
    with (path/'frames.lz4').open('rb',buffering=4<<20) as f:
        def unpack(shape,dt):
            a=np.empty(shape,dt)
            h=f.read(4)
            n,=struct.unpack('<I',h)
            if n>L.LZ4_compressBound(a.nbytes): raise IOError("Corrupt length")
            b=f.read(n)
            digest.update(h)
            digest.update(b)
            if len(b)!=n or L.LZ4_decompress_safe(b,a.ctypes.data,n,a.nbytes)!=a.nbytes: raise IOError(path)
            return a
        for _ in range(meta['frames']):
            rgb=unpack((H,W,3),'u1')
            z=unpack((4,H*W),'u1').T.copy().view('<f4').reshape(H,W)
            ids=unpack((H,W),'<u2')
            yield rgb,z,ids
        if f.read(1) or digest.hexdigest()!=meta['sha256']: raise IOError('Bad cache SHA256 '+str(path))

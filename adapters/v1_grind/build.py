"""Compile an evaluation-only variant of the released rasterizer outside the release tree."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
RENDER=Path('/mnt/data/clw/scenes/grind_solid/versions/2026-12-03_grind_solid_policy_rollout_render_v2/render_v2')
NVCC='/mnt/data/clw/inference/scene_render_v1_verification_20261201/cuda_build_12_8/toolkit/usr/local/cuda-12.8/bin/nvcc'
CUDA_SHA='943e9bfe38ac9f1778c1e349c2ec0abb8bfebbf83dee94baf97ae059df6cbe6b'

def variant():
    src=(RENDER/'renderer_grind.cu').read_bytes()
    if hashlib.sha256(src).hexdigest()!=CUDA_SHA:
        raise RuntimeError("Grind renderer changed. Inspect its z-buffer layout before rebuilding.")
    text=src.decode()
    # Preserve the high 32 depth bits and original color tie-break order. Use
    # previously unused low bits to recover each visible part even if two parts
    # have identical surface materials. Both shading reads restore the color ID.
    for needle,value in [
        ('int cid = color_ids[tid];', 'int cid = (color_ids[tid] << 16) | pid;'),
        ('int(o & 0xFFFFFFFFu)', 'int((o >> 16) & 0xffffu)'),
        ('int(g & 0xFFFFFFFFu)', 'int((g >> 16) & 0xffffu)')]:
        if text.count(needle)!=1:
            raise RuntimeError(needle)
        text=text.replace(needle,value)
    return text+'\n'+(HERE/'capture.cu').read_text()

def library():
    source=variant()
    root=Path(os.getenv("GRIND_BUILD", "/dev/shm/r2se_grind_build"))
    root.mkdir(exist_ok=True,parents=True)
    soname=root / ('grind_eval_'+hashlib.sha256(source.encode()).hexdigest()[:16]+'.so')
    if not soname.exists():
        with tempfile.TemporaryDirectory(dir=root) as build:
            work=Path(build)
            (work/'renderer_grind.cu').write_text(source)
            subprocess.run([os.getenv("GRIND_RENDER_NVCC",NVCC),'-O3','-std=c++17','--cudart=static',
                '-gencode','arch=compute_120,code=sm_120','-Xcompiler=-fPIC','-shared',
                'renderer_grind.cu','-o',soname.name],cwd=work,check=True)
            (work/soname.name).replace(soname)
    return soname

if __name__=='__main__':
    print(library())


// Appended to the frozen renderer in a temporary build by build.py.
// The renderer packs positive optical Z and a sort key in each raster buffer.
// Preserve its opaque-over-glass tie, powder occlusion, and inverse-lens map.
__global__ void gather_frame(const Key* opaque, const Key* clear, const float* odz,
                             const float2* map, int w, int h, int view,
                             float* depth, int* parts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w*h) return;
    depth[i] = 0.f;
    parts[i] = -1;
    const int base = view * w * h;
    const float2 uv = map[base+i];
    const int x = __float2int_rn(uv.x), y = __float2int_rn(uv.y);
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    const int j = base + y*w + x;
    const float z = odz[j]; // includes powder where its opacity passes the native threshold
    const float glass = __uint_as_float(unsigned(clear[j] >> 32));
    const float nearest = fminf(z,glass);
    if (!isfinite(nearest)) return;
    depth[i] = nearest;
    if (glass < z) parts[i] = int(clear[j] & 0xffffu);
    else if (z == __uint_as_float(unsigned(opaque[j] >> 32))) parts[i] = int(opaque[j] & 0xffffu);
    // If the powder itself occludes the object, it contributes depth but no rigid ID.
}
extern "C" int capture_frame(GrindContext* c, int view, float* depth, int* ids, uint64_t stream) {
    if (!c || view < 0 || view >= c->B || c->p.num_parts >= 65535 || c->p.num_colors >= 32768) return -1;
    gather_frame<<<int((c->HW+255)/256),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
        c->opaque_zbuf,c->clear_zbuf,c->odepth,c->remap_xy,c->p.width,c->p.height,view,depth,ids);
    return int(cudaGetLastError());
}

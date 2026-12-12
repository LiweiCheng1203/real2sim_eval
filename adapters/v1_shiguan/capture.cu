// Non-mutating readout of the native renderer's z-buffers and winning triangles.
#include "native.h"
struct Scratch {
    float *z;
    unsigned short *ids;
};
extern "C" Scratch* begin_capture() {
    Scratch* s = new Scratch();
    check(cudaMalloc(&s->z, 640*480*sizeof(float)));
    check(cudaMalloc(&s->ids, 640*480*sizeof(unsigned short)));
    return s;
}
extern "C" void end_capture(Scratch *s) {
    cudaFree(s->z); cudaFree(s->ids); delete s;
}
__global__ void nearest_surface(const Key *o, const Key *g, const int *groups, const float *depth, const float *fluid, const float2 *map, float *z, unsigned short *ids) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=640*480) return;
    // Same coordinate map as the native RGB warp, nearest sample for discrete instances.
    int x = __float2int_rn(map[i].x), y = __float2int_rn(map[i].y);
    z[i] = 0.f;
    ids[i] = 0;
    if (x<0 || y<0 || x>=640 || y>=480) return;
    int j = y*640+x;
    float d = depth[j]; // nearest opaque OR glass surface
    if (fluid[j] < d) {
        z[i] = fluid[j];
        return;
    }
    if (!isfinite(d)) return;
    Key key = (g[j]>>32) < (o[j]>>32) ? g[j] : o[j];
    if (key == ~Key(0) || __uint_as_float(unsigned(key >> 32)) != d) {
        z[i] = -1.f;
        return;
    }
    z[i] = d;
    ids[i] = 1+groups[unsigned(key)];
}
extern "C" int capture_frame(Scratch *s, Context *c, LayersV2 *l, float *check_depth, const float2 *mapping, int expected_groups, float *z, unsigned short *ids) {
    if (c->w!=640 || c->h!=480 || c->groups!=expected_groups || c->clear_depth!=check_depth || l->near_z.capacity<640*480) return -1;
    const float2 *map = nullptr;
    for (int i=0;i<8;++i)
        if (l->map_keys[i]==mapping && l->map_sizes[i]==640*480) map=l->camera_maps[i].ptr;
    if (!map) return -2;
    try {
        nearest_surface<<<1200,256,0,c->stream>>>(c->opaque,c->clear,c->groups_for_face,c->clear_depth,l->near_z.ptr,map,s->z,s->ids);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(z,s->z,640*480*sizeof(float),cudaMemcpyDeviceToHost,c->stream));
        check(cudaMemcpyAsync(ids,s->ids,640*480*sizeof(unsigned short),cudaMemcpyDeviceToHost,c->stream));
        check(cudaStreamSynchronize(c->stream));
        return 0;
    } catch (...) { return -3; }
}

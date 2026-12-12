// Extend the existing CUDA renderer in a separate compilation unit. No release files are edited.
// For a single camera recover optical Z and triangle-group ID from the same RGB visibility key.
#include "renderer.cu"

__global__ void eval_z_ids(const Key *buffer, const int *groups, const float2 *map,
                           int w, int h, float *z, unsigned short *group_ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w * h) return;
    const int x = __float2int_rn(map[i].x), y = __float2int_rn(map[i].y);
    const Key key = (0 <= x && x < w && 0 <= y && y < h) ? buffer[y * w + x] : ~Key(0);
    if (key == ~Key(0)) {
        z[i] = 0;
        group_ids[i] = 0;
    } else {
        z[i] = __uint_as_float(unsigned(key >> 32));
        group_ids[i] = static_cast<unsigned short>(groups[unsigned(key)] + 1);
    }
}

extern "C" int eval_view(Context *c, const float *matrices, const float *configs, unsigned border,
                         int view, unsigned char *rgb, float *z, unsigned short *groups) {
    try {
        if (view < 0 || view >= 3 || !c->camera_maps[view] || c->groups >= 65535)
            throw std::runtime_error("Camera map / group index range");
        const int n = c->w * c->h;
        launch_basis_f(c, matrices + size_t(view) * c->groups * 12, configs + view * 12, false, false);
        remap_to_panel_and_rgb<<<(n + 255) / 256, 256, 0, c->stream>>>(
            c->pixels, c->camera_maps[view], c->w, c->h, 0, border, nullptr, c->rgb_stack);
        eval_z_ids<<<(n + 255) / 256, 256, 0, c->stream>>>(
            c->opaque, c->groups_for_face, c->camera_maps[view], c->w, c->h, c->depth, c->clear_ids);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(rgb, c->rgb_stack, n * 3, cudaMemcpyDeviceToHost, c->stream));
        check(cudaMemcpyAsync(z, c->depth, n * sizeof(*z), cudaMemcpyDeviceToHost, c->stream));
        check(cudaMemcpyAsync(groups, c->clear_ids, n * sizeof(*groups), cudaMemcpyDeviceToHost, c->stream));
        check(cudaStreamSynchronize(c->stream));
        return 0;
    } FAIL(-1)
}

// Exact bidirectional 1 cm threshold query and visible voxel occupancy.
// Every valid pixel contributes a point. No point reduction before measuring P/R.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
using Key = unsigned long long;
constexpr int N=480*640, M=1<<20;
constexpr double T=0.01;
struct Cell {Key key; int head[2];};
__device__ Key encode(int x,int y,int z) {
    return (Key(x+524288)<<40)|(Key(y+524288)<<20)|Key(z+1);
}
__device__ int slot(Key key) {
    key^=key>>30; key*=0xbf58476d1ce4e5b9ULL;
    key^=key>>27; key*=0x94d049bb133111ebULL;
    return (key ^ (key>>31)) & (M-1);
}
__device__ double3 point(const double2 *xy,const float* zs,int i) {
    const double2 r=xy[i%N];
    const double z=zs[i];
    return make_double3(r.x*z,r.y*z,z);
}
__device__ int3 voxel(double3 p){
    return make_int3(__double2int_rd(p.x*100.),__double2int_rd(p.y*100.),__double2int_rd(p.z*100.));
}
__global__ void insert(const double2 *xy,const float* zs,Cell* cells,int *next,int *counts) {
    int s=blockIdx.y,b=s/2,v=s%2;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N||zs[2*b*N+i]<=0||zs[s*N+i]<=0) return;
    int3 u=voxel(point(xy,zs,s*N+i));
    if(abs(u.x)>=524288||abs(u.y)>=524288||u.z>=1048575){atomicAdd(&counts[b*8+7],1); return;}
    auto k=encode(u.x,u.y,u.z);
    auto table=cells+M*b;
    int pos=slot(k);
    for(;;) {
        Key old=atomicCAS(&table[pos].key,0ULL,k);
        if(old==0 ||old==k) break;
        pos=(pos+1)&(M-1);
    }
    int prior=atomicExch(&table[pos].head[v],i+1);
    next[s*N+i]=prior;
    if(prior==0) atomicAdd(&counts[b*8+4+v],1);
}
__device__ bool near_any(const double2 *xy,const float* zs,const Cell* table,const int *next,int i,int s) {
    int other=s^1;
    double3 p=point(xy,zs,s*N+i);
    double2 r=xy[i];
    double dz=zs[other*N+i]-p.z;
    if(dz*dz*(1.+r.x*r.x+r.y*r.y)<T*T && zs[other*N+i]>0) return true;
    int3 a=voxel(p);
    for(int z=0;z<3;z++)for(int y=0;y<3;y++)for(int x=0;x<3;x++){
        int k=a.z+(z==2?-1:z);
        if(k<0) continue;
        Key key=encode(a.x+(x==2?-1:x),a.y+(y==2?-1:y),k);
        int pos=slot(key);
        while(table[pos].key && table[pos].key!=key)pos=(pos+1)&(M-1);
        int j=table[pos].head[other%2];
        while(j){
            double3 q=point(xy,zs,other*N+j-1);
            double dx=p.x-q.x,dy=p.y-q.y,d=p.z-q.z;
            if(dx*dx+dy*dy+d*d<T*T)return true;
            j=next[other*N+j-1];
        }
    }
    return false;
}
__global__ void query(const double2* xy,const float* zs,const Cell* cells,const int* next,int* counts) {
    int s=blockIdx.y,b=s/2,v=s%2;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    bool valid=i<N && zs[b*2*N+i]>0 && zs[s*N+i]>0;
    bool hit=valid && near_any(xy,zs,cells+M*b,next,i,s);
    bool common=false;
    if(valid && !v && next[s*N+i]==0){
        int3 a=voxel(point(xy,zs,s*N+i));
        Key k=encode(a.x,a.y,a.z);
        int pos=slot(k);
        while(cells[b*M+pos].key!=k && cells[b*M+pos].key)pos=(pos+1)&(M-1);
        common=cells[b*M+pos].head[1]!=0;
    }
    int n=__popc(__ballot_sync(0xffffffff,valid));
    int f=__popc(__ballot_sync(0xffffffff,hit));
    int m=__popc(__ballot_sync(0xffffffff,common));
    if(threadIdx.x%32==0) {
        atomicAdd(&counts[b*8+v],n);
        atomicAdd(&counts[b*8+2+v],f);
        if(m) atomicAdd(&counts[b*8+6],m);
    }
}
extern "C" int surface(const double2 *xy,const float *zs,Cell* cells,int* next,int* counts,int batch,cudaStream_t stream){
    cudaError_t rc=cudaMemsetAsync(cells,0,sizeof(Cell)*M*batch,stream);
    if(rc!=cudaSuccess)return rc;
    dim3 grid((N+127)/128,batch*2);
    insert<<<grid,128,0,stream>>>(xy,zs,cells,next,counts);
    query<<<grid,128,0,stream>>>(xy,zs,cells,next,counts);
    return cudaGetLastError();
}

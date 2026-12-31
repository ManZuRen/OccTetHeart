#include <cuda_runtime.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

namespace occ_tet {
constexpr int NT = 128;

// Each row contains four (nx, ny, nz, intercept, height) planes.
__device__ __forceinline__ float evaluate(const float* row, const float* xyz,
        float alpha, float bias, float* s, float* h) {
    float p = 1.f;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const float* f = row + 5*j;
        h[j] = ((xyz[0]*f[0]+xyz[1]*f[1]+xyz[2]*f[2])+f[3])/f[4];
        s[j] = 1.f/(1.f+expf(-alpha*(h[j]+bias)));
        p *= s[j];
    }
    return p;
}

// One thread per (active tile, voxel). Preserve input order. The independent
// product-only variant also saves the product excluding zeros and zero count.
template<bool fused>
__global__ void forward_kernel(const float* rows, const float* xyz, const int64_t* ends,
        int pairs, int width, float alpha, float bias, float* state, int size) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=size) return;
    int tile = i/width, v = i%width;
    int64_t begin = tile ? ends[tile-1] : 0, end = ends[tile];
    if (begin<0 || begin>end || end>pairs) return;
    float prod=1.f;
    int zeros=0;
    for (int k=static_cast<int>(begin); k<end; ++k) {
        if constexpr (fused) {
            float s[4], h[4];
            prod *= 1.f-evaluate(rows+20LL*k, xyz+3LL*v, alpha,bias,s,h);
        } else {
            float f=rows[k*width+v];
            if (f==0.f) ++zeros;
            else prod*=f;
        }
    }
    state[i] = zeros ? 0.f : prod;
    if constexpr (!fused) {
        state[size+i]=prod;
        state[2LL*size+i]=static_cast<float>(zeros);
    }
}

// One CTA owns 32 consecutive voxels of one tile. Four warps evaluate
// independent candidates. The first warp multiplies in the original order.
__global__ void tile_kernel(const float* rows,const float* xyz,const int64_t* ends,
        int pairs,int width,float alpha,float bias,float* state) {
    int groups=(width-1)/32+1, tile=blockIdx.x/groups;
    int t=threadIdx.x, lane=t%32, warp=t/32;
    int v=(blockIdx.x%groups)*32+lane;
    int64_t begin=tile ? ends[tile-1] : 0, end=ends[tile];
    if (begin<0 || begin>end || end>pairs) return;
    __shared__ float planes[16*20];
    __shared__ float factors[16][32];
    float prod=1.f;
    for (int64_t k=begin;k<end;k+=16) {
        int len=static_cast<int>(end-k);
        if (len>16) len=16;
        for (int j=t;j<len*20;j+=NT) planes[j]=rows[20*k+j];
        __syncthreads();
        if (v<width) {
            #pragma unroll
            for (int j=0;j<16;j+=4) {
                if (j+warp<len) {
                    float s[4], h[4];
                    factors[j+warp][lane]=1.f-evaluate(planes+20*(j+warp),xyz+3LL*v,alpha,bias,s,h);
                }
            }
        }
        __syncthreads();
        if (warp==0 && v<width)
            for (int j=0;j<len;++j) prod*=factors[j][lane];
        __syncthreads();
    }
    if (warp==0 && v<width) state[tile*width+v]=prod;
}

__global__ void product_grad(const float* rows,const int64_t* owner,const float* state,
        const float* grad,int n,int size,int width,float* dx) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int64_t tile=owner[i/width];
    if (tile<0 || tile>=size/width) return;
    int j=tile*width+i%width;
    float f=rows[i], zeros=state[2LL*size+j];
    dx[i]=zeros==0.f ? (grad[j]*state[j])/f :
        ((zeros==1.f && f==0.f) ? grad[j]*state[size+j] : 0.f);
}

// One CTA per (tile,tetrahedron). Recompute the four sigmoid values in
// registers. Reduce over voxels locally, then let PyTorch gather backward
// accumulate plane gradients from all tiles sharing a tetrahedron.
__global__ void plane_grad(const float* rows,const float* xyz,const int64_t* owner,
        const float* state,const float* grad,int tiles,int width,float alpha,float bias,float* dx) {
    int k=blockIdx.x, t=threadIdx.x;
    int64_t tile=owner[k];
    if (tile<0 || tile>=tiles) return;
    float g[20]={};
    const float* row=rows+20LL*k;
    for (int v=t;v<width;v+=NT) {
        int i=tile*width+v;
        const float* x=xyz+3LL*v;
        float s[4], h[4];
        float p=evaluate(row,x,alpha,bias,s,h);
        // p==1 means all four sigmoid outputs are exactly 1. Their
        // derivatives vanish, as do other terms multiplied by (1-p).
        if (p==1.f || p==0.f) continue;
        float weight=-(grad[i]*state[i])/(1.f-p)*p*alpha;
        #pragma unroll
        for (int j=0;j<4;++j) {
            int m=5*j;
            float a=weight*(1.f-s[j])/row[m+4];
            g[m]+=a*x[0]; g[m+1]+=a*x[1]; g[m+2]+=a*x[2];
            g[m+3]+=a; g[m+4]-=a*h[j];
        }
    }
    __shared__ float partial[NT/32][20];
    #pragma unroll
    for (int j=0;j<20;++j) {
        float sum=g[j];
        #pragma unroll
        for (int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
        if (!(t%32)) partial[t/32][j]=sum;
    }
    __syncthreads();
    if (t<20) {
        float sum=0.f;
        for (int w=0;w<NT/32;++w) sum+=partial[w][t];
        dx[20LL*k+t]=sum;
    }
}

using at::Tensor;
void check(const Tensor& rows,const Tensor& xyz,const Tensor& index,bool fused) {
    TORCH_CHECK(rows.is_cuda() && xyz.device()==rows.device() && index.device()==rows.device()
        && rows.is_contiguous() && xyz.is_contiguous() && index.is_contiguous()
        && rows.scalar_type()==at::kFloat && xyz.scalar_type()==at::kFloat
        && index.scalar_type()==at::kLong,"Expected contiguous CUDA float32 values and int64 indices");
    TORCH_CHECK(rows.dim()==2 && xyz.dim()==2 && xyz.size(1)==3 && index.dim()==1
        && rows.size(1)==(fused ? 20 : xyz.size(0)) && rows.size(0)>0 && xyz.size(0)>0
        && rows.size(0)<=INT_MAX/xyz.size(0) && index.numel()>0 && index.numel()<=rows.size(0),
        "Invalid occupancy shapes or batch too large");
}

Tensor forward(const Tensor& rows,const Tensor& xyz,const Tensor& ends,double alpha,double bias,bool fused,bool tiled) {
    TORCH_CHECK(!tiled || fused, "Tiled kernel needs plane rows");
    check(rows,xyz,ends,fused);
    c10::cuda::CUDAGuard guard(rows.device());
    auto out=at::empty({fused ? 1 : 3,ends.numel(),xyz.size(0)},rows.options());
    int size=ends.numel()*xyz.size(0);
    auto stream=c10::cuda::getCurrentCUDAStream();
    auto grid=(size-1)/NT+1;
    if (tiled)
        tile_kernel<<<ends.numel()*((xyz.size(0)-1)/32+1),NT,0,stream>>>(rows.data_ptr<float>(),
            xyz.data_ptr<float>(),ends.data_ptr<int64_t>(),rows.size(0),xyz.size(0),alpha,bias,out.data_ptr<float>());
    else if (fused)
        forward_kernel<true><<<grid,NT,0,stream>>>(rows.data_ptr<float>(),xyz.data_ptr<float>(),
            ends.data_ptr<int64_t>(),rows.size(0),xyz.size(0),alpha,bias,out.data_ptr<float>(),size);
    else
        forward_kernel<false><<<grid,NT,0,stream>>>(rows.data_ptr<float>(),xyz.data_ptr<float>(),
            ends.data_ptr<int64_t>(),rows.size(0),xyz.size(0),alpha,bias,out.data_ptr<float>(),size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

Tensor backward(const Tensor& rows,const Tensor& xyz,const Tensor& owner,const Tensor& state,
                const Tensor& grad,double alpha,double bias,bool fused) {
    check(rows,xyz,owner,fused);
    TORCH_CHECK(owner.numel()==rows.size(0) && state.dim()==3 && grad.dim()==2 &&
        state.size(0)==(fused ? 1 : 3) && state.size(1)==grad.size(0) && grad.size(0)>0 &&
        grad.size(0)<=rows.size(0) && state.size(2)==xyz.size(0) && grad.size(1)==xyz.size(0),
        "Invalid occupancy gradient shape");
    for (auto t : {&state,&grad})
        TORCH_CHECK(t->device()==rows.device() && t->scalar_type()==at::kFloat && t->is_contiguous(),
            "Invalid occupancy gradient device or dtype");
    c10::cuda::CUDAGuard guard(rows.device());
    auto dx=at::empty(rows.sizes(),rows.options());
    auto stream=c10::cuda::getCurrentCUDAStream();
    if (fused)
        plane_grad<<<rows.size(0),NT,0,stream>>>(rows.data_ptr<float>(),xyz.data_ptr<float>(),
            owner.data_ptr<int64_t>(),state.data_ptr<float>(),grad.data_ptr<float>(),grad.size(0),
            xyz.size(0),alpha,bias,dx.data_ptr<float>());
    else
        product_grad<<<(rows.numel()-1)/NT+1,NT,0,stream>>>(rows.data_ptr<float>(),owner.data_ptr<int64_t>(),
            state.data_ptr<float>(),grad.data_ptr<float>(),rows.numel(),grad.numel(),xyz.size(0),dx.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}
}
TORCH_LIBRARY(occtet_occ,m) {
    m.def("forward(Tensor rows, Tensor xyz, Tensor ends, float alpha, float bias, bool fused, bool tiled) -> Tensor");
    m.def("backward(Tensor rows, Tensor xyz, Tensor owner, Tensor state, Tensor grad, float alpha, float bias, bool fused) -> Tensor");
    m.impl("forward",c10::DispatchKey::CUDA,&occ_tet::forward);
    m.impl("backward",c10::DispatchKey::CUDA,&occ_tet::backward);
}

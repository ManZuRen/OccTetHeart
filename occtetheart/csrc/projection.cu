#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>
#include <ATen/ops/empty.h>
#include <ATen/core/Tensor.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "closest_triangle.cuh"

namespace occ_projection {
constexpr unsigned FULL = 0xffffffffu;
constexpr int WARPS = 4;

// One warp per face center. A complete binary AABB tree has height <= 30.
// The warp stores its DFS stack in registers: lane k owns stack slot k.
__global__ void nearest_kernel(const double* points, const double* boxes,
                               const double* leaves, int leaf_count, int count, double* out) {
    int i=blockIdx.x*WARPS+threadIdx.x/32, lane=threadIdx.x%32;
    if (i>=count) return;
    Vec p={points[3*i],points[3*i+1],points[3*i+2]};
    double best=CUDART_INF, cutoff=CUDART_INF;
    int id=INT_MAX, node=1, slot=0, depth=0;
    Vec q={}, n={};
    while (true) {
        if (node<leaf_count) {
            int left=2*node, right=left+1;
            double a=lower_bound2(p,boxes+6LL*left), b=lower_bound2(p,boxes+6LL*right);
            if (fmin(a,b)<=cutoff) {
                if (fmax(a,b)<=cutoff) {
                    if (lane==depth) slot=a<=b ? right : left;
                    ++depth;
                }
                node=a<=b ? left : right;
                continue;
            }
        } else {
            const double* data=leaves+(node-leaf_count)*416LL+lane;
            int candidate=static_cast<int>(data[384]);
            if (candidate>=0) {
                Vec hit=project_lane(p,data);
                double d=norm2(hit-p);
                if (d<best || (d==best && candidate<id)) {
                    best=d; id=candidate; q=hit; n=read_vec(data+288);
                }
            }
            double dmin=best;
            for (int d=16;d;d>>=1) dmin=fmin(dmin,__shfl_xor_sync(FULL,dmin,d));
            // Conservative slack retains shared-edge ties at roundoff.
            cutoff=dmin+1.e-14*(1.+norm2(p)+dmin);
        }
        do {
            if (!depth) goto done;
            --depth;
            node=__shfl_sync(FULL,slot,depth);
        } while (lower_bound2(p,boxes+6LL*node)>cutoff);
    }
done:
    double dist=best;
    int winner=id;
    for (int d=16;d;d>>=1) {
        double alt=__shfl_xor_sync(FULL,dist,d);
        int other=__shfl_xor_sync(FULL,winner,d);
        if (alt<dist || (alt==dist && other<winner)) { dist=alt; winner=other; }
    }
    // Original triangle ids are unique. Propagate an invalid query as NaN.
    if (winner==INT_MAX) {
        if (!lane) for (int j=0;j<6;++j) out[6*i+j]=CUDART_NAN;
    } else if (winner==id) {
        out[6*i]=q.x; out[6*i+1]=q.y; out[6*i+2]=q.z;
        out[6*i+3]=n.x; out[6*i+4]=n.y; out[6*i+5]=n.z;
    }
}

at::Tensor nearest(const at::Tensor& points, const at::Tensor& boxes, const at::Tensor& leaves) {
    for (auto t : {&points,&boxes,&leaves}) {
        TORCH_CHECK(t->is_cuda() && t->device()==points.device() && t->is_contiguous()
                    && t->scalar_type()==at::kDouble,"Expected contiguous CUDA doubles on one GPU");
    }
    TORCH_CHECK(points.dim()==2 && points.size(1)==3 && points.size(0)<=INT_MAX/6,
                "Expected points [N,3]");
    TORCH_CHECK(leaves.dim()==3 && leaves.size(1)==13 && leaves.size(2)==32,"Expected [L,13,32]");
    auto l=leaves.size(0);
    TORCH_CHECK(l>0 && l<=(1LL<<30) && !(l&(l-1)) && boxes.dim()==2 &&
                boxes.size(0)==2*l && boxes.size(1)==6,"Invalid complete BVH");
    c10::cuda::CUDAGuard guard(points.device());
    auto out=at::empty({points.size(0),6},points.options());
    if (points.size(0)) {
        nearest_kernel<<<(points.size(0)+WARPS-1)/WARPS,32*WARPS,0,c10::cuda::getCurrentCUDAStream()>>>(
            points.data_ptr<double>(), boxes.data_ptr<double>(), leaves.data_ptr<double>(),
            static_cast<int>(l),static_cast<int>(points.size(0)),out.data_ptr<double>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
} // namespace occ_projection

TORCH_LIBRARY(occtet_projection, m) {
    m.def("nearest(Tensor points, Tensor boxes, Tensor leaves) -> Tensor");
    m.impl("nearest",c10::DispatchKey::CUDA,&occ_projection::nearest);
}

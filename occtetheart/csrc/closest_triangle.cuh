#pragma once
#include <cmath>
#ifdef __CUDACC__
#define OCC_INLINE __device__ __forceinline__
#else
#define OCC_INLINE inline
#endif

namespace occ_projection {
struct Vec { double x, y, z; };
OCC_INLINE Vec operator+(Vec a, Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
OCC_INLINE Vec operator-(Vec a, Vec b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
OCC_INLINE Vec operator*(Vec a, double s) { return {a.x*s,a.y*s,a.z*s}; }
OCC_INLINE double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
OCC_INLINE Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
OCC_INLINE double norm2(Vec a) { return dot(a,a); }
OCC_INLINE Vec segment(Vec p, Vec a, Vec b) {
    Vec e=b-a;
    double t=dot(p-a,e)/dot(e,e);
    return a+e*fmin(1.,fmax(0.,t));
}
// Same oriented edges, tie order and unit normals as SurfaceProjector.
OCC_INLINE Vec closest(Vec p, Vec a, Vec b, Vec c, Vec n) {
    Vec h=p-n*dot(p-a,n);
    if (dot(cross(b-a,h-a),n)>=0. && dot(cross(c-b,h-b),n)>=0. &&
        dot(cross(a-c,h-c),n)>=0.) return h;
    Vec u=segment(p,a,b), v=segment(p,b,c), w=segment(p,c,a);
    if (norm2(v-p)<norm2(u-p)) u=v;
    return norm2(w-p)<norm2(u-p) ? w : u;
}
OCC_INLINE double outside(double x, double lo, double hi) {
    return fmax(0.,fmax(lo-x,x-hi));
}
OCC_INLINE double lower_bound2(Vec p, const double* box) {
    return norm2({outside(p.x,box[0],box[3]),outside(p.y,box[1],box[4]),
                  outside(p.z,box[2],box[5])});
}
// SoA layout: one warp reads one leaf (32 triangles including padding).
OCC_INLINE Vec read_vec(const double* data) { return {data[0],data[32],data[64]}; }
OCC_INLINE Vec project_lane(Vec p, const double* data) {
    return closest(p,read_vec(data),read_vec(data+96),read_vec(data+192),read_vec(data+288));
}
} // namespace occ_projection
#undef OCC_INLINE

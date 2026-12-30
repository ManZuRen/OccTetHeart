"""Non-affine annular volume benchmark and exact voxel-center tetra rasterization."""
import numpy as np


def rasterize_tets(vertices, cells, shape, spacing):
    """Binary union of linear tets, sampled at voxel centers, in local XYZ."""
    shape=np.asarray(shape,dtype=int)
    origin=-(shape-1)*np.asarray(spacing)/2
    verts=(vertices-origin)/spacing
    mask=np.zeros(shape,dtype=bool)
    for t in verts[cells]:
        lo=np.maximum(0,np.ceil(t.min(0)-1e-8).astype(int))
        hi=np.minimum(shape-1,np.floor(t.max(0)+1e-8).astype(int))
        if np.any(lo>hi):
            continue
        mat=(t[1:]-t[0]).T
        if abs(np.linalg.det(mat))<1e-12:
            continue
        idx=np.stack(np.meshgrid(*[np.arange(l,h+1) for l,h in zip(lo,hi)],indexing='ij'),-1)
        b=(idx-t[0])@np.linalg.inv(mat).T
        inside=(b>=-1e-8).all(-1)&(b.sum(-1)<=1+1e-8)
        sl=tuple(slice(l,h+1) for l,h in zip(lo,hi))
        mask[sl]|=inside
    return mask


def tube():
    # Through-going inner cavity, shared periodic topology, two radial layers.
    ntheta,nr,nz=16,3,7
    theta,r,z=np.meshgrid(np.arange(ntheta)*2*np.pi/ntheta,np.linspace(.030,.066,nr),
                         np.linspace(-.081,.081,nz),indexing='ij')
    u=z/.081
    source=np.stack([r*np.cos(theta),r*np.sin(theta),z],-1)
    # Bend + height-varying ellipticity, twist, asymmetric wall thickness and local bulge.
    theta2=theta+.42*u
    bulge=.014*np.exp(-((u-.28)/.42)**2)*(1+np.cos(theta-1.0))/2
    r2=r+(r-.030)/(.066-.030)*bulge
    x=r2*np.cos(theta2)*(1+.13*np.sin(2*u))+.022*(u*u-.40)
    y=r2*np.sin(theta2)*(1-.16*np.sin(2*u))+.013*np.sin(np.pi*u)
    zz=z+.009*np.cos(theta)*np.cos(np.pi*u/2)
    target=np.stack([x,y,zz],-1)
    ids=np.arange(ntheta*nr*nz).reshape(ntheta,nr,nz)
    pattern=np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]])
    cells=[]
    for i,j,k in np.ndindex(ntheta,nr-1,nz-1):
        corners=ids[(i+np.array([0,1,1,0,0,1,1,0]))%ntheta,
                    j+np.array([0,0,1,1,0,0,1,1]),k+np.array([0,0,0,0,1,1,1,1])]
        cells.extend(corners[pattern])
    source,target=source.reshape(-1,3),target.reshape(-1,3)
    cells=np.asarray(cells)
    signed=lambda v:np.linalg.det(v[cells[:,1:]]-v[cells[:,0,None]])
    neg=signed(source)<0
    cells[neg]=cells[neg][:,[1,0,2,3]]
    if np.any(signed(source)<=0) or np.any(signed(target)<=0):
        raise ValueError("Invalid benchmark mesh")
    shape=(37,37,35)
    spacing=np.array([.006,.006,.006])
    labels=rasterize_tets(target,cells,shape,spacing)
    if not labels.any():
        raise ValueError("Empty benchmark")
    return source,target,cells,shape,spacing/.01,labels.astype(np.uint8)


# Reproducible analytic shape family. No fitting method sees the exact target
# mesh; the common input for fitting is source_local.msh + voxel mask.
BENCHMARK_CASES = ("tube", "ellipsoid", "torus", "concave", "thin_tube", "tube_aniso")


def _lattice_cells(shape, keep=None, periodic_first=False):
    ids = np.arange(np.prod(shape)).reshape(shape)
    pattern = np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]])
    offsets = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                        [0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    cells = []
    for i,j,k in np.ndindex(shape[0] if periodic_first else shape[0]-1, shape[1]-1, shape[2]-1):
        if keep is not None and not keep(i,j,k):
            continue
        idx = offsets + [i,j,k]
        if periodic_first:
            idx[:,0] %= shape[0]
        cells.extend(ids[tuple(idx.T)][pattern])
    return np.array(cells)


def _pack_shape(source, target, cells, spacing=(.006,.006,.006)):
    source = source.reshape(-1,3)
    target = target.reshape(-1,3)
    used, inverse = np.unique(cells, return_inverse=True)
    source, target, cells = source[used], target[used], inverse.reshape(-1,4)
    def determinants(v):
        return np.linalg.det(v[cells[:,1:]]-v[cells[:,0,None]])
    neg = determinants(source)<0
    cells[neg] = cells[neg][:,[1,0,2,3]]
    if np.any(determinants(source)<=0) or np.any(determinants(target)<=0):
        raise ValueError("Invalid synthetic deformation")
    # Fixed physical field of view per case, include at least 3 voxels of
    # background beyond the union of both meshes on each side.
    spacing = np.asarray(spacing)
    radius = np.maximum(np.abs(source).max(0), np.abs(target).max(0))
    shape = tuple(2*np.ceil(radius/spacing).astype(int)+7)
    mask = rasterize_tets(target,cells,shape,spacing)
    if not mask.any():
        raise ValueError("Empty synthetic target")
    return source,target,cells,shape,spacing/.01,mask.astype(np.uint8)


def benchmark_shape(case):
    if case == "tube":
        return tube()
    if case in ("thin_tube", "tube_aniso"):
        v,t,c,*_ = tube()
        if case == "thin_tube":
            # Compress radial thickness, keep the cavity and nonaffine target.
            radius = np.linalg.norm(v[:,:2],axis=1)
            rnew = .050 + (radius-.030)*(.066-.050)/(.066-.030)
            delta = (rnew/radius-1)[:,None]*v[:,:2]
            v = v.copy(); t = t.copy()
            v[:,:2] += delta
            t[:,:2] += delta
        return _pack_shape(v,t,c,(.006,.006,.012) if case=="tube_aniso" else (.006,.006,.006))
    if case == "torus":
        theta,u,v = np.meshgrid(np.arange(24)*2*np.pi/24,
                               np.linspace(-1,1,5),np.linspace(-1,1,5),indexing="ij")
        p = u*np.sqrt(1-v*v/2)
        q = v*np.sqrt(1-u*u/2)
        r = .055 + .023*p
        source = np.stack([r*np.cos(theta),r*np.sin(theta),.023*q],-1)
        rt = .055 + .023*p*(1+.23*np.cos(2*theta)) + .008*np.sin(theta)
        target = np.stack([1.05*rt*np.cos(theta)+.008, .95*rt*np.sin(theta)-.006,
                           .023*q*(1+.18*np.sin(theta))+.014*np.cos(2*theta)],-1)
        return _pack_shape(source,target,_lattice_cells(theta.shape,periodic_first=True))
    if case in ("ellipsoid","concave"):
        n = 7 if case=="ellipsoid" else 6
        x,y,z = np.meshgrid(*[np.linspace(-1,1,n)]*3,indexing="ij")
        if case=="ellipsoid":
            # Spherified cube: solid ball without singular polar elements.
            x,y,z = (x*(.3+.7*np.sqrt(1-y*y/2-z*z/2+y*y*z*z/3)),
                     y*(.3+.7*np.sqrt(1-x*x/2-z*z/2+x*x*z*z/3)),
                     z*(.3+.7*np.sqrt(1-x*x/2-y*y/2+x*x*y*y/3)))
            v = np.stack([.065*x,.056*y,.078*z],-1)
            t = np.stack([.065*x*(1+.22*z)+.018*z*z-.008,
                          .056*y*(1-.17*z)+.010*np.sin(np.pi*z),
                          .078*z+.012*x*y+.004],-1)
            cells = _lattice_cells(x.shape)
        else:
            # Extruded L domain with a concave reentrant corner and a smooth
            # nonaffine bend/stretch. Keep original connectivity.
            v = np.stack([.075*x,.065*y,.045*z],-1)
            t = np.stack([.075*x*(1+.13*y)+.012*z*z+.007,
                          .065*y+.017*np.sin(np.pi*x/2)+.007*z,
                          .045*z*(1+.23*x)+.012*x*y],-1)
            cells = _lattice_cells(x.shape, keep=lambda i,j,k:i<2 or j<2)
        return _pack_shape(v,t,cells)
    raise ValueError(f"Unknown benchmark case: {case}")

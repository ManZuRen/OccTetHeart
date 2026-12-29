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

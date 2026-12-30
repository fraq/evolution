"""Profile-normalised paired ray depths. All visible input comes through segment.js."""
from pathlib import Path
import numpy as np
from volume import slices, inside
from shape import N, IDS
from .projection import SCALE, CACHE, render_case, femur, align

# 33 sampling positions, dense near tangents. The front and rear meet at both edges.
U = (1 - np.cos(np.linspace(0, np.pi, 33))) / 2


def ray_bounds(segments, u):
    """Extrema on rays parallel to camera axis, filling *internal* missing rays linearly."""
    x = segments[:,:,0]
    xq = x.min() + (x.max()-x.min())*u
    delta = segments[:,1]-segments[:,0]
    idx, edge = np.nonzero((x[:,0]>xq[:,None])!=(x[:,1]>xq[:,None]))
    a = segments[edge,0]
    y = a[:,1]+(xq[idx]-a[:,0])*delta[edge,1]/delta[edge,0]
    lo = np.full(len(u),np.inf)
    hi = -lo.copy()
    np.minimum.at(lo,idx,y)
    np.maximum.at(hi,idx,y)
    for k,i in [(0,x.argmin()),(-1,x.argmax())]:
        lo[k] = hi[k] = segments.reshape(-1,2)[i,1]
    good = np.isfinite(lo)
    return np.column_stack([np.interp(u,u[good],side[good]) for side in (lo,hi)])


def flip(profile, xf, yf):
    if xf:
        profile = -profile[:, ::-1]
    if yf:
        profile = profile[::-1]
    return profile


def orient(front, reference):
    """Resolve the four PCA sign combinations only from visible data."""
    options = [(np.linalg.norm(flip(front,x,y)-reference),x,y)
               for x in [False,True] for y in [False,True]]
    first,second,*_ = sorted(options)
    return dict(x=first[1], y=first[2], margin=1-first[0]/max(second[0],1e-12))


def cache_scan(key):
    obs,mesh = render_case(key)
    if mesh is None:
        raise ValueError(f'{key}: {obs["error"]}')
    length = obs['heightPx']/SCALE
    raw = np.array(obs['front'])/obs['heightPx']
    A = np.array(obs['orientation']['matrix'])
    xf,yf = A[0,0]<0, A[1,1]<0
    # Training labels are oriented using acquisition metadata; at test time
    # these signs are for scoring/diagnostics only and never passed to orient().
    mesh['vertices'] *= [-1 if xf else 1, 1, -1 if yf else 1]
    cuts = slices(mesh)
    y = np.array([[s[:,:,1].min(),s[:,:,1].max()] for s in cuts])
    rays = np.array([ray_bounds(s,U) for s in cuts])
    cache = dict(raw=raw, xflip=xf, yflip=yf, length=length, axis=A,
                 front=flip(raw,xf,yf), side=y/length, rays=rays/length)
    CACHE.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(CACHE/(key+'.npz'),**cache)
    return cache


def read(key):
    with np.load(CACHE/(key+'.npz'),allow_pickle=False) as data:
        return {k:v for k,v in data.items()}


def model(train):
    """Dual ridge. A single set of weights predicts all hidden surface coordinates."""
    X = np.stack([r['front'] for r in train])
    center = X.mean(0)
    z = (X-center).reshape(len(X),-1)
    scale = np.linalg.norm(z)/np.sqrt(len(X))
    z /= scale
    W = np.linalg.solve(z@z.T+np.eye(len(X)), z)/scale
    return center, W


def predict(raw, center, W, train):
    choice = orient(raw,center)
    front = flip(raw,choice['x'],choice['y'])
    w = W @ (front-center).ravel()
    w += (1-w.sum())/len(w)
    side = np.tensordot(w,np.stack([r['side'] for r in train]),axes=1)
    rays = np.tensordot(w,np.stack([r['rays'] for r in train]),axes=1)
    # Negative radii are possible with linear extrapolation. Prevent inverted faces.
    invalid = rays[:,:,1] < rays[:,:,0]
    rays[invalid] = rays[invalid].mean(1,keepdims=True)
    return front,side,rays,choice


def score_surface(key, test, pred):
    """1 mm transverse grid; 80 equally spaced planes. Measured depth offset unknown."""
    front,side,rays,choice = pred
    ok_x = bool(test['xflip']) == choice['x']
    ok_y = bool(test['yflip']) == choice['y']
    mesh = femur(key)
    aligned = align(mesh,dict(orientation=dict(matrix=test['axis'])))
    aligned['vertices'] *= [-1 if choice['x'] else 1,1,-1 if choice['y'] else 1]
    cuts = slices(aligned)
    length = float(test['length'])
    front,side,rays = front*length,side*length,rays*length
    grid = np.arange(-140,140)+.5
    xy = grid[:,None]
    counts = {k:np.zeros(2) for k in ('ellipse','rays','oracle_rays')}
    truth = test['rays']*length
    if not ok_y:
        truth = truth[::-1]
    if not ok_x:
        truth = truth[:,::-1]
    oracle = test['side']*length
    if not ok_y:
        oracle = oracle[::-1]
    for i, segments in enumerate(cuts):
        a,b = front[i]
        c,d = side[i]
        assert a<b and c<d and abs(segments).max()<139
        actual = inside(segments,grid,grid)
        ellipse = ((2*grid-a-b)/(b-a))**2+((2*xy-c-d)/(d-c))**2<=1
        obs = {'ellipse':ellipse}
        for name,plane in [('rays',rays[i]),('oracle_rays',truth[i])]:
            lo,hi = [np.interp(grid,a+(b-a)*U,v) for v in plane.T]
            obs[name] = (xy>lo)&(xy<hi)
        for k,raster in obs.items():
            counts[k] += [(actual&raster).sum(),(actual|raster).sum()]
    return dict(id=key,auto_orientation=ok_x and ok_y,confidence=choice['margin'],
                corrected=bool(choice['x'] or choice['y']),
                side_mae_mm=np.mean(abs(oracle-side)),
                height_error_mm=length-np.ptp(aligned['vertices'][:,2]),
                **{k:inter/union for k,(inter,union) in counts.items()})


if __name__ == '__main__':
    from external import icl
    for key in list(IDS)+list(icl.IDS):
        cache_scan(key)
        print(key,flush=True)

"""Synchronised ideal projections, one view vs two. See PROTOCOL.md."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from anatomy.model import SOURCE
from experiments.transfer import REFERENCE
from external import icl
from photos.cross_section import U, ray_bounds
from shape import ROOT, N, IDS
from volume import inside, slices

HERE = Path(__file__).resolve().parent
TRAIN = ROOT/'.local/biplanar/vsd.npz'
GRID = np.arange(-140.,140.)+.5
FROZEN = (HERE/'study.py', HERE/'PROTOCOL.md', ROOT/'volume.py', ROOT/'shape.py',
          ROOT/'photos/cross_section.py', ROOT/'external/icl.py')


def load(key):
    if key in IDS:
        items = loadmat(ROOT/'.local/vsd/Bones'/(key+'.mat'),simplify_cells=True)['B']
        return next(b['mesh'] for b in items if b['name']=='Femur_R')
    return icl.load(key)[0]


def extract(mesh):
    cuts = slices(mesh)
    height = float(np.ptp(mesh['vertices'][:,2]))
    bounds = np.array([[s.min((0,1)),s.max((0,1))] for s in cuts])
    front,side = bounds.transpose(2,0,1)
    if not (np.diff(bounds,axis=1)>0).all() or abs(bounds).max()>=139:
        raise ValueError('Degenerate profile or cropped reference')
    rays = np.stack([ray_bounds(s,U) for s in cuts])
    shape = (rays-side[:,None,:1]) / np.diff(side,axis=1)[:,None,:]
    return cuts, height, front/height, side/height, shape, rays


def weights(features, query):
    """Centred linear KRR in the dual, including an unpenalised intercept."""
    x = features.reshape(len(features),-1)
    dx = x-x.mean(0)
    scale = np.linalg.norm(dx)/np.sqrt(len(x))
    z = dx/scale
    q = (query.ravel()-x.mean(0))/scale
    w = np.linalg.solve(z@z.T + np.eye(len(x)), z@q)
    return w+(1-w.sum())/len(x)


def decode(template, side):
    lower, upper = template[:,:,0], template[:,:,1]
    midpoint = (lower+upper)/2
    corrected = np.stack([np.minimum(lower,midpoint), np.maximum(upper,midpoint)], axis=2)
    lo = corrected.min(axis=(1,2),keepdims=True)
    span = corrected.max(axis=(1,2),keepdims=True)-lo
    if np.any(span<=0) or np.any(np.diff(side,axis=1)<=0):
        raise ValueError('Degenerate predicted slice')
    return side[:,None,:1]+(corrected-lo)/span*np.diff(side,axis=1)[:,None,:]


def predict(train, front, side=None):
    """One view receives exactly one query array. No access to held-out ray depths."""
    f, s, shapes = train
    if side is None:
        w = weights(f,front)
        krr_side = np.tensordot(w,s,axes=1)
        mean_side = s.mean(0)
    else:
        w = weights(np.concatenate([f,s],axis=2),np.concatenate([front,side],axis=1))
        krr_side = mean_side = side
    return dict(ellipse=krr_side, mean=decode(shapes.mean(0),mean_side),
                krr=decode(np.tensordot(w,shapes,axes=1),krr_side))


def raster(profile, x_bounds, grid=GRID):
    a,b = x_bounds
    x,y = grid,grid[:,None]
    if profile.ndim==1:
        c,d = profile
        return ((2*x-a-b)/(b-a))**2 + ((2*y-c-d)/(d-c))**2 <= 1
    lo,hi = [np.interp(grid,a+(b-a)*U,v) for v in profile.T]
    return (x>=a)&(x<=b)&(y>lo)&(y<hi)


def evaluate(key, item, train):
    cuts,height,front,side,_,rays = item
    methods = {}
    for prefix,result in [('one',predict(train,front)),('two',predict(train,front,side))]:
        for model,value in result.items():
            methods[prefix+'_'+model] = value*height
    methods['oracle'] = rays
    if not all(np.isfinite(v).all() and abs(v).max()<139 for v in methods.values()):
        raise ValueError(f'Invalid geometry for {key}')
    counts = {name:np.zeros(2) for name in methods}
    for i,segments in enumerate(cuts):
        truth = inside(segments,GRID,GRID)
        for k, surfaces in methods.items():
            mask = raster(surfaces[i], front[i]*height)
            counts[k] += [(truth&mask).sum(), (truth|mask).sum()]
    return dict(id=key,iou={k:x/y for k,(x,y) in counts.items()})


def summarise(rows):
    x = {name:np.array([r['iou'][name] for r in rows]) for name in rows[0]['iou']}
    idx = np.random.default_rng(3401).integers(len(rows),size=(10000,len(rows)))
    comparisons = {}
    for better,base in [('two_krr','one_krr'),('two_krr','two_ellipse'),
                        ('two_krr','two_mean'),('oracle','two_krr')]:
        diff = x[better]-x[base]
        comparisons[better+'-minus-'+base] = dict(
            gain=diff.mean(),wins=int((diff>0).sum()),
            percentile95=np.quantile(diff[idx].mean(1),[.025,.975]).tolist())
    return dict(n=len(rows),iou={k:v.mean() for k,v in x.items()},pairs=comparisons,cases=rows)


def digest():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in FROZEN}


def freeze():
    if N != 80 or len(U)!=33:
        raise ValueError('Sampling rule changed')
    items = [extract(load(key)) for key in IDS]
    train = tuple(np.stack([v[j] for v in items]) for j in [2,3,4])
    rows = []
    for i,key in enumerate(IDS):
        mask = np.arange(len(IDS))!=i
        rows.append(evaluate(key,items[i],tuple(x[mask] for x in train)))
    TRAIN.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(TRAIN,front=train[0],side=train[1],shape=train[2])
    return dict(source=SOURCE,sha256=digest(),training_sha256=train_hash(train),**summarise(rows))


def train_hash(train):
    # Quantisation for reproducibility across BLAS implementations.
    h = hashlib.sha256()
    for x in train:
        h.update(np.rint(x*1e9).astype('<i8').tobytes())
    return h.hexdigest()


def external():
    fixed = json.loads((HERE/'vsd.json').read_text())
    with np.load(TRAIN,allow_pickle=False) as data:
        train = tuple(data[k] for k in ('front','side','shape'))
    if fixed['sha256']!=digest() or train_hash(train)!=fixed['training_sha256']:
        raise ValueError('Protocol, code or training features changed since freeze')
    if set(IDS).intersection(icl.IDS):
        raise ValueError('Overlapping IDs')
    rows = [evaluate(key,extract(load(key)),train) for key in icl.IDS]
    return dict(sources=[SOURCE,REFERENCE],sha256=digest(),
                training_sha256=train_hash(train),**summarise(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['vsd','icl'])
    stage = parser.parse_args().stage
    result = freeze() if stage=='vsd' else external()
    (HERE/(stage+'.json')).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(stage,result['iou'],result['pairs'])

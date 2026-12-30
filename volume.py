"""Approximate overlap of reconstructed elliptical slices with the actual CT mesh."""
import json
import numpy as np
from scipy.io import loadmat
from shape import ROOT, N
from mask import load_cases


def slices(mesh, return_origin=False):
    v = mesh['vertices']
    triangles = v[mesh['faces'].astype(int)-1]
    low, high = triangles[:,:,2].min(1), triangles[:,:,2].max(1)
    cuts = []
    for z in v[:,2].max()-(np.arange(N)+0.5)*np.ptp(v[:,2])/N:
        t = triangles[(low<=z)&(high>z)]
        a,b = t,np.roll(t,-1,axis=1)
        keep = (a[:,:,2]>z)!=(b[:,:,2]>z)
        a,b = a[keep],b[keep]
        d = b-a
        xy = a[:,:2]+d[:,:2]*((z-a[:,2])/d[:,2])[:,None]
        cuts.append(xy.reshape(-1,2,2))
    bounds = np.array([[s.min((0,1)),s.max((0,1))] for s in cuts])
    origin = bounds.mean((0,1))
    result = [s-origin for s in cuts]
    return (result, origin) if return_origin else result


def inside(segments,x,y):
    # Odd-even rule for each horizontal ray. Half-open intervals avoid vertex duplicates.
    a,b = segments[:,0],segments[:,1]
    rows,idx = np.nonzero((a[:,1]>y[:,None])!=(b[:,1]>y[:,None]))
    delta = b[idx]-a[idx]
    crossings = a[idx,0]+delta[:,0]*(y[rows]-a[idx,1])/delta[:,1]
    assert np.all(np.bincount(rows)%2==0)
    hits = np.zeros((len(y),len(x)+1),dtype=np.int32)
    np.add.at(hits,(rows,np.searchsorted(x,crossings)),1)
    return hits[:,:-1].cumsum(axis=1)%2==1


def compare(case,mesh,step=1.0):
    cuts = slices(mesh)
    grid = np.arange(-140+step/2,140,step)
    counts = {k:np.zeros(2) for k in ('base','pred','truth')}
    for i, segments in enumerate(cuts):
        a,b = case['front'][i]
        assert abs(segments[:,:,0].min()-a)<0.001 and abs(segments[:,:,0].max()-b)<0.001
        assert np.max(np.abs(segments))<139
        actual = inside(segments,grid,grid)
        x2 = ((2*grid-a-b)/(b-a))**2
        for key in counts:
            c,d = case[key][i]
            assert -139<c<d<139
            ellipse = x2+((2*grid[:,None]-c-d)/(d-c))**2<=1
            counts[key] += [(actual&ellipse).sum(),(actual|ellipse).sum()]
    return {key:inter/union for key,(inter,union) in counts.items()}


if __name__=='__main__':
    rows = []
    for case in load_cases():
        bones = loadmat(ROOT/'.local/vsd/Bones'/(case['id']+'.mat'),simplify_cells=True)['B']
        mesh = next(x['mesh'] for x in bones if x['name']=='Femur_R')
        rows.append(dict(id=case['id'],**compare(case,mesh)))
    means = {k:np.mean([r[k] for r in rows]) for k in ('base','pred','truth')}
    print(means,'wins',sum(r['pred']>r['base'] for r in rows))
    (ROOT/'volume-results.json').write_text(json.dumps(dict(mean_iou=means,subjects=rows),indent=2)+'\n')
    (ROOT/'overlap.js').write_text('// Fischer VSD, CC BY-NC-SA 4.0, see VSD.md\nconst overlap = '+json.dumps({r['id']:r for r in rows})+';\n')

"""One-view reconstruction experiment. See VSD.md for attribution and limits."""
from pathlib import Path
import json
import argparse
import numpy as np
from scipy.io import loadmat

IDS = '002 006 010 014 015 016 017 019 023 z001 z004 z009 z019 z023 z027 z035 z042 z046 z056 z062'.split()
N = 80
ROOT = Path(__file__).resolve().parent


def center(bounds):
    return bounds - bounds.mean()


def sections(mesh):
    """Intersect triangles with horizontal planes via their crossing edges."""
    v = mesh['vertices'].astype(float)
    f = mesh['faces'].astype(int) - 1
    assert f.min() == 0 and f.max() == len(v)-1
    edges = np.vstack([f[:, [0,1]], f[:, [1,2]], f[:, [2,0]]])
    a, b = v[edges[:,0]], v[edges[:,1]]
    length = np.ptp(v[:,2])
    profiles = []
    for z in v[:,2].max() - (np.arange(N)+0.5)*length/N:
        keep = (a[:,2] > z) != (b[:,2] > z)
        start = a[keep]
        d = b[keep]-start
        xy = start[:,:2] + d[:,:2]*((z-start[:,2])/d[:,2])[:,None]
        assert len(xy)
        x,y = xy.T
        angles = np.radians([10,-10])
        coords = np.column_stack([x,y,x[:,None]*np.cos(angles)+y[:,None]*np.sin(angles)])
        profiles.append(np.stack([coords.min(0),coords.max(0)]))
    return length, [center(p) for p in np.array(profiles).transpose(2,0,1)]


def dataset(folder):
    rows = []
    for key in IDS:
        items = loadmat(folder / (key+'.mat'), simplify_cells=True)['B']
        bones = {b['name']:b['mesh'] for b in items}
        femur, tibia = bones['Femur_R'], bones['Tibia_R']
        assert femur['vertices'][:,2].mean() > tibia['vertices'][:,2].mean()
        length, contours = sections(femur)
        rows.append((length,np.ptp(tibia['vertices'][:,2]),*contours))
    return [np.array(x) for x in zip(*rows)]


def fit(front, side, length, tibia):
    # All normalisation is learned on the outer training fold.
    features = (front/length[:,None,None]).reshape(len(front),-1)
    target = np.column_stack([side.reshape(len(side),-1),tibia])/length[:,None]
    x0, y0 = features.mean(0),target.mean(0)
    x = features-x0
    scale = np.linalg.norm(x)/np.sqrt(len(x))
    x /= scale
    y = target-y0
    weights = x.T @ np.linalg.solve(x@x.T+np.eye(len(x)),y)
    # A small tanh network predicting deviations from the scaled template.
    # Same fixed seeds, steps, and regularisation in every fold.
    networks = []
    ys = np.sqrt(np.mean(y*y))
    for seed in range(3):
        rng = np.random.default_rng(seed)
        w = rng.normal(0,0.2,(x.shape[1],16))
        u = np.zeros((16,y.shape[1]))
        for _ in range(160):
            h = np.tanh(x@w)
            err = (h@u-y/ys)/len(x)
            dw = x.T@((err@u.T)*(1-h*h))/y.shape[1]
            w -= 0.4*(dw+0.001*w)
            u -= 0.25*(h.T@err+0.05*u)
        networks.append((w,u))

    def predict(profile, size):
        z = (profile.ravel()/size-x0)/scale
        residual = np.mean([np.tanh(z@w)@u for w,u in networks],axis=0)*ys
        return {name: size*(y0+delta) for name,delta in
                [('size',0),('ridge',z@weights),('mlp',residual)]}
    return predict


def score(pred, truth, tibia):
    side = pred[:-1].reshape(N,2)
    assert np.all(side[:,1]>side[:,0])
    overlap = np.maximum(0,np.minimum(side[:,1],truth[:,1])-np.maximum(side[:,0],truth[:,0]))
    return dict(boundary_mae_mm=np.abs(side-truth).mean(),
                width_mae_mm=np.abs(np.diff(side)-np.diff(truth)).mean(),
                dice=2*overlap.sum()/(np.diff(side).sum()+np.diff(truth).sum()),
                tibia_ae_mm=abs(pred[-1]-tibia))


def evaluate(data):
    lengths,tibias,fronts,sides,plus,minus = data
    cases, metrics = [], []
    for i, subject in enumerate(IDS):
        train = np.arange(len(IDS)) != i
        predict = fit(fronts[train],sides[train],lengths[train],tibias[train])
        length = lengths[i]
        models = predict(fronts[i],length)
        for label, inputs in [('plus10',plus),('minus10',minus)]:
            models[label] = predict(inputs[i],length)['ridge']
        truth = sides[i]
        scores = {k:score(v,truth,tibias[i]) for k,v in models.items()}
        scores['mean'] = dict(tibia_ae_mm=abs(tibias[train].mean()-tibias[i]))
        metrics.append(dict(id=subject, scores=scores))
        def contour(x):
            return x.reshape(N,2).round(4).tolist()
        cases.append(dict(id=subject,length=length, tibia=tibias[i],tibiaPred=models['ridge'][-1],
                          front=contour(fronts[i]),truth=contour(truth),
                          pred=contour(models['ridge'][:-1]),base=contour(models['size'][:-1])))
    summary = {k:{m:np.mean([r['scores'][k][m] for r in metrics])
                  for m in methods} for k,methods in metrics[0]['scores'].items()}
    return cases,dict(summary=summary,subjects=metrics)


def save(data):
    cases, report = evaluate(data)
    note = 'Derived from M.C.M. Fischer VSD v3, doi:10.5281/zenodo.8316730, CC BY-NC-SA 4.0. See VSD.md.'
    (ROOT/'shape-data.js').write_text('// '+note+'\nconst experiment = '+json.dumps(dict(cases=cases),separators=(',',':'))+';\n')
    (ROOT/'shape-results.json').write_text(json.dumps(dict(source=note,**report),indent=2)+'\n')
    print(json.dumps(report['summary'],indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bones',type=Path,default=ROOT/'.local/vsd/Bones')
    args = parser.parse_args()
    save(dataset(args.bones))

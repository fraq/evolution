"""External transfer of frozen VSD regressions to ICL. See PROTOCOL.md."""
import hashlib
import json
from pathlib import Path
import numpy as np
from anatomy import KEYS
from anatomy.geometry import diameter
from anatomy.model import SOURCE, fit, intervals, warnings_for
from anatomy.study import swapped
from external import icl
from mask import load_cases
from shape import IDS, ROOT, N, sections, fit as fit_depth
from volume import compare

HERE = Path(__file__).parent
TRAIN = ROOT/'anatomy/training/all.json'
REFERENCE = ('C. K. Tsang, K. Y. Zhang, D. Nolte, A. E. Kedgley, A. M. J. Bull. '
             'Imperial College London, https://doi.org/10.5281/zenodo.167808 CC BY 4.0. '
             'Right-side projections and derived dimensions. See external/README.md.')
TARGETS = ('tibia_r','fibula_r','femur_l')


def describe(point, draws, truth):
    draws = np.asarray(draws)
    crps = np.mean(abs(draws-truth)) - .5*np.mean(abs(draws[:, None]-draws[None, :]))
    l90,l50,h50,h90 = intervals(draws)
    return dict(point=point, median=np.median(draws), truth=truth, crps=crps,
                lo50=l50, hi50=h50, lo90=l90, hi90=h90)


def aggregate(values):
    def arr(key):
        return np.array([v[key] for v in values])
    true = arr('truth')
    error = arr('point') - true
    out = dict(n=len(true), mae=np.mean(abs(error)), bias=np.mean(error),
               rmse=np.sqrt(np.mean(error**2)), median_mae=np.mean(abs(arr('median')-true)),
               crps=arr('crps').mean())
    for name in ('50','90'):
        lo,hi = arr('lo'+name),arr('hi'+name)
        out['coverage'+name] = np.mean((lo<=true)&(true<=hi))
        out['width'+name] = np.mean(hi-lo)
    return out


def contrast(pairs):
    rng = np.random.default_rng(4327)
    delta = np.array([b['crps']-pred['crps'] for b,pred in pairs])
    idx = rng.integers(len(delta), size=(10000,len(delta)))
    return dict(gain=delta.mean(), wins=int(sum(delta>0)),
                percentile95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist())


def depth_model():
    data = load_cases()
    assert [r['id'] for r in data] == IDS
    return fit_depth(*(np.array([r[k] for r in data]) for k in ('front','truth','length','tibia')))


def infer(front, length, models):
    out = models['mm'](front,length)
    for factor in [.95,1.05]:
        out[f'scale{int(factor*100)}'] = models['mm'](front*factor,length*factor)['contour']
    out['permuted'] = models['permuted'](front,length)['contour']
    for name, result in models['relative'](front,length).items():
        out['relative_'+name] = result
    return out


def run():
    rows = json.loads(TRAIN.read_text())['rows']
    assert [r['id'] for r in rows] == IDS and not set(IDS).intersection(icl.IDS)
    models = dict(mm=fit(rows), relative=fit(rows,False), permuted=fit(swapped(rows)))
    depth = depth_model()
    results = []
    for key in icl.IDS:
        femur, shank = icl.load(key)
        size,(front,side,_,_) = sections(femur)
        pred = infer(front, size, models)
        rejected = not all(np.isfinite(val).all() for p in pred.values() for val in p)
        if rejected:
            pred = {name: pred['relative_mean' if name.startswith('relative') else 'mean']
                    for name in pred}
        entry = dict(id=key, height_mm=size, flags=warnings_for(rows,front,size,True),
                     rejected=rejected)
        depth_pred = depth(front,size)
        base = depth_pred['size'][:-1].reshape(N,2)
        ridge = depth_pred['ridge'][:-1].reshape(N,2)
        entry['depth'] = dict(mae_size=np.mean(abs(side-base)), mae_ridge=np.mean(abs(side-ridge)),
                              iou=compare(dict(front=front,truth=side,base=base,pred=ridge),femur))
        # Neither the contralateral femur nor the shank is read by the predictors.
        tibia, fibula = icl.components(shank)
        opposite,_ = icl.load(key, 'L')
        for target,mesh in zip(TARGETS,(tibia,fibula,opposite),strict=True):
            i = KEYS.index(target)
            y = diameter(mesh['vertices'])
            entry[target] = {k:describe(p[i],s[:,i],y/size if k.startswith('relative') else y)
                             for k,(p,s) in pred.items()}
        results.append(entry)
    assert [r['id'] for r in results]==list(icl.IDS)
    agg,contrasts = {},{}
    for t in TARGETS:
        agg[t] = {k:aggregate([r[t][k] for r in results]) for k in results[0][t]}
        contrasts[t] = {k:contrast([(r[t][k],r[t]['contour']) for r in results])
                        for k in ('linear','ratio','mean','permuted')}
    depths = {k:np.mean([r['depth'][k] for r in results]) for k in ('mae_size','mae_ridge')}
    depths['iou'] = {k:np.mean([r['depth']['iou'][k] for r in results])
                     for k in results[0]['depth']['iou']}
    report = dict(sources=[SOURCE, REFERENCE], protocol='7191fc1', n=len(results),
                  train_sha256=hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
                  train_range_mm=np.quantile([r['length'] for r in rows],[0,1]).tolist(),
                  test_range_mm=np.quantile([r['height_mm'] for r in results],[0,1]).tolist(),
                  rejected=sum(r['rejected'] for r in results), flags={
                      key:sum(key in r['flags'] for r in results)
                      for key in sorted({k for r in results for k in r['flags']})},
                  summary=agg, comparisons=contrasts, depth=depths)
    for name, content in [('transfer-summary',report),('transfer-cases',results)]:
        (HERE/(name+'.json')).write_text(json.dumps(content,allow_nan=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('comparisons','summary')}))
    print('Tibia CRPS, MAE, RMSE, bias, coverage90, width90')
    for key,s in agg['tibia_r'].items():
        print(key,*(round(s[k],4) for k in ('crps','mae','rmse','bias','coverage90','width90')))
    print(contrasts['tibia_r'])


if __name__ == '__main__':
    run()

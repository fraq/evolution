"""From calibrated pixels to a surface and hidden dimensions. Run after cross_section."""
import json
import numpy as np
from scipy.io import loadmat
from anatomy import KEYS, landmarks
from anatomy.geometry import diameter
from anatomy.model import SOURCE, fit
from external import icl
from experiments.transfer import REFERENCE, aggregate, describe as scored
from shape import ROOT, IDS
from .cross_section import read, model, predict, score_surface
from .projection import SCALE, HERE


def training_rows(data):
    labels = json.loads((ROOT/'anatomy/training/all.json').read_text())['rows']
    return [dict(id=r['id'],front=data[r['id']]['front']*data[r['id']]['length'],
                 length=float(data[r['id']]['length']),truth=r['truth']) for r in labels]


def run():
    data = {k:read(k) for k in IDS}
    rows = training_rows(data)
    scores = []
    for key in list(IDS)+list(icl.IDS):
        test = read(key)
        subset = [r for r in rows if r['id']!=key]
        train = [data[r['id']] for r in subset]
        pred = predict(test['raw'],*model(train),train)
        score = score_surface(key,test,pred)
        length = float(test['length'])
        est = fit(subset)(pred[0]*length,length)
        if key in data:
            y = next(r['truth']['tibia_r'] for r in rows if r['id']==key)
        else:
            _,shank = icl.load(key)
            y = diameter(next(icl.components(shank))['vertices'])
        j = KEYS.index('tibia_r')
        score['tibia'] = {name:scored(p[j],s[:,j],y) for name,(p,s) in est.items()}
        scores.append(score)
    out = dict(sources=[SOURCE,REFERENCE],camera='1.6 px/mm; upright, orthographic; calibrated',
               cohorts={},scores=scores)
    for name,ids in [('VSD',IDS),('ICL',icl.IDS)]:
        group = [s for s in scores if s['id'] in ids]
        old = [s['ellipse'] for s in group]
        new = [s['rays'] for s in group]
        gain = np.subtract(new,old)
        idx = np.random.default_rng(4327).integers(len(group),size=(10000,len(group)))
        report = {k:np.mean([s[k] for s in group]) for k in
                  ('ellipse','rays','oracle_rays','side_mae_mm','auto_orientation')}
        report.update(n=len(group),height_mae_mm=np.mean([abs(s['height_error_mm']) for s in group]),
                      wins=int(sum(gain>0)),gain=np.mean(gain),
                      gain95=np.quantile(gain[idx].mean(1),[.025,.975]).tolist(),
                      tibia={k:aggregate([s['tibia'][k] for s in group]) for k in est})
        out['cohorts'][name]=report
        print(name,{k:v for k,v in report.items() if k!='tibia'})
        print('Tibia MAE', {k:round(v['mae'],2) for k,v in report['tibia'].items()})
    (HERE/'scores.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    export(data,rows)


def local_landmarks(key,r):
    bones={b['name']:b['mesh'] for b in loadmat(ROOT/'.local/vsd/Bones'/(key+'.mat'),simplify_cells=True)['B']}
    lm = landmarks(bones)
    v = bones['Femur_R']['vertices']
    points = np.vstack((v,lm['hip'],lm['knee']))
    points[:,[0,2]] = (points[:,[0,2]]*[1,-1]) @ r['axis'].T * [1,-1]
    points *= [-1 if r['xflip'] else 1,1,-1 if r['yflip'] else 1]
    v = points[:-2]
    # Geometric location expressed in the output coordinate system of the learned mesh.
    from volume import slices
    _, origin = slices(dict(vertices=v,faces=bones['Femur_R']['faces']), return_origin=True)
    return (points[-2:]-[*origin,v[:,2].max()])/r['length']


def export(data,rows):
    """Export a compact offline study atlas; no ICL rows in the browser model."""
    records = []
    for row in rows:
        key = row['id']
        r = data[key]
        records.append(dict(id=key,height=row['length'],
            profile=r['front'].round(8).ravel().tolist(),
            ray=np.rint(r['rays']*1e5).astype(int).ravel().tolist(),
            joints=local_landmarks(key,r).round(7).tolist(),targets=row['truth']))
    out = dict(source=SOURCE,keys=KEYS,rayScale=1e5,records=records)
    (ROOT/'lab/atlas.js').write_text('window.femurAtlas = '+json.dumps(out,separators=(',',':'),allow_nan=False)+';\n')


if __name__ == '__main__':
    run()

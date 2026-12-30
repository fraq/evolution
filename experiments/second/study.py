"""Exploratory recalculation. Fit only on VSD. See README.md."""
from pathlib import Path
import json
import numpy as np
from external import icl
from shape import ROOT, IDS


HERE = Path(__file__).resolve().parent
MODELS = {
    'front': ('front',),
    'direct': ('direct',),
    'front_direct': ('front','direct'),
    'front_side': ('front','side'),
    'max_view': ('max_view',),
    'max_direct': ('max_view','direct'),
}
ANGLES = ('0','15','-15')
NOISE_MM = 3.


def features(rows, angle, names):
    def one(row):
        f, s = row[angle]['front'], row[angle]['side']
        values = dict(front=f, side=s, direct=row['direct'], max_view=max(f,s))
        return [1., *(values[name] for name in names)]
    return np.array([one(row) for row in rows])


def train_and_apply(train, train_y, test):
    weights, predictions = {}, {angle:{} for angle in ANGLES}
    for model,names in MODELS.items():
        x = features(train, '0', names)
        coef, _, rank, _ = np.linalg.lstsq(x, train_y, rcond=None)
        if rank != x.shape[1]:
            raise ValueError(f'Rank deficient model {model}')
        weights[model] = dict(zip(('intercept', *names), coef, strict=True))
        for angle in ANGLES:
            predictions[angle][model] = features(test, angle, names) @ coef
    return weights, predictions


def uniform_mae(error, radius):
    """E|error + Uniform(-radius, radius)| integrated exactly for each subject."""
    a = np.abs(error)
    if radius == 0:
        return a
    return np.where(a >= radius, a, (a*a+radius*radius)/(2*radius))


def score(y, estimates, weights):
    rng = np.random.default_rng(1405)
    idx = rng.integers(len(y), size=(10000,len(y)))
    base = abs(estimates['front']-y)
    metrics = {}
    for model, p in estimates.items():
        error = p-y
        gain = base-abs(error)
        s = dict(mae=np.mean(abs(error)), bias=error.mean(), rmse=np.sqrt(np.mean(error**2)),
                 gain_vs_front=gain.mean(),wins=int((gain>0).sum()),
                 gain95=np.quantile(gain[idx].mean(1),[.025,.975]).tolist())
        if 'direct' in weights[model]:
            delta = NOISE_MM*weights[model]['direct']
            s.update(mae_minus3=np.mean(abs(error-delta)),mae_plus3=np.mean(abs(error+delta)),
                     mae_uniform3=np.mean(uniform_mae(error,abs(delta))))
        metrics[model] = s
    return metrics


def run(observations):
    train = [r for r in observations if r['id'] in IDS]
    test = [r for r in observations if r['id'] in icl.IDS]
    assert [r['id'] for r in train] == IDS and [r['id'] for r in test] == list(icl.IDS)
    assert not set(IDS).intersection(icl.IDS) and len(observations)==55
    truth = json.loads((ROOT/'anatomy/training/all.json').read_text())['rows']
    by_id = {r['id']:r['truth']['tibia_r'] for r in truth}
    train_y = np.array([by_id[r['id']] for r in train])
    weights, predictions = train_and_apply(train, train_y, test)

    # Reuse the reference maximum tibial chords from the earlier transfer study.
    reference = json.loads((ROOT/'experiments/transfer-cases.json').read_text())
    assert [r['id'] for r in reference] == list(icl.IDS)
    y = np.array([r['tibia_r']['linear']['truth'] for r in reference])
    results = {}
    for angle in ANGLES:
        discrepancy = {}
        for name in ['front','side','max_view']:
            diff = features(test,angle,[name])[:,1] - np.array([r['direct'] for r in test])
            discrepancy[name] = dict(mae=np.mean(abs(diff)),bias=np.mean(diff))
        results[angle] = dict(tibia=score(y,predictions[angle],weights),
                              femur_discrepancy=discrepancy)
    cases = [dict(id=r['id'],truth=y[i],
                  predicted={angle:{k:v[i] for k,v in pred.items()}
                             for angle,pred in predictions.items()})
             for i,r in enumerate(test)]
    return dict(n_train=len(train),n_test=len(test),weights=weights,results=results,cases=cases)


if __name__ == '__main__':
    data = json.loads((HERE/'observations.json').read_text())
    output = dict(sources=data['sources'], **run(data['rows']))
    (HERE/'report.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('Angle, model, MAE, gain, 95% resampling bounds, MAE with random direct error')
    for angle, values in output['results'].items():
        for name,s in values['tibia'].items():
            print(angle,name,np.round([s['mae'],s['gain_vs_front'],*s['gain95'],
                                       s.get('mae_uniform3',np.nan)],3))

"""Run from repository root with python -m anatomy.study."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from numpy.linalg import norm
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from shape import IDS, sections
from .geometry import KEYS, measurements, landmarks, sphere
from .model import HERE, SOURCE, describe, fit, intervals, record, warnings_for


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = dict(indent=2) if path.name == 'report.json' else dict(separators=(',', ':'))
    path.write_text(json.dumps(dict(source=SOURCE, **data), ensure_ascii=False,
                               allow_nan=False, **options)+'\n')


def manual(folder):
    annotations = defaultdict(list)
    for path in sorted(folder.glob('Rater*.mat')):
        for row in loadmat(path, simplify_cells=True)['Results']:
            key, side = row[4:]
            if key not in IDS:
                continue
            for trial in row[:4]:
                pairs = {str(t).split('(')[-1].rstrip(')'): point for t, point, _ in trial}
                hip, _ = sphere(np.stack([pairs[k] for k in ('SFH','AFH','LFH','PFH','MFH','IFH')]))
                annotations[key, side].append(dict(
                    hip=hip, knee=(pairs['LEC']+pairs['MEC'])/2,
                    epicondyle_lateral=pairs['LEC'], epicondyle_medial=pairs['MEC']))
    return annotations


def extract(folder):
    annotations = manual(folder.parent/'ManualLandmarks'/'Femur')
    rows, stress, checks = [], {}, []
    for key in IDS:
        items = loadmat(folder / (key+'.mat'), simplify_cells=True)['B']
        bones = {b['name']:b['mesh'] for b in items}
        # Only this section of the right femur enters the image model.
        length, (front, _, plus, minus) = sections(bones['Femur_R'])
        truth = measurements(bones)
        rows.append(dict(id=key, length=length, front=front.tolist(), truth=truth))
        stress[key] = [('plus10', plus, length), ('minus10', minus, length)]
        for angle in [10, -10]:
            mesh = bones['Femur_R']
            tilted = Rotation.from_euler('x', angle, degrees=True).apply(mesh['vertices'])
            span, outlines = sections(dict(mesh, vertices=tilted))
            stress[key].append((f'tilt{angle}', outlines[0], span))
        for side in ['R','L']:
            repeats = annotations.get((key, side))
            if not repeats:
                continue
            lm = landmarks(bones, side)
            errors, spread = {}, {}
            for name in repeats[0]:
                a = np.stack([r[name] for r in repeats])
                center = a.mean(0)
                errors[name] = norm(lm[name]-center)
                spread[name] = np.median(norm(a-center, axis=1))
            checks.append(dict(id=key, side=side, n=len(repeats), errors=errors,
                               median_manual_distance=spread))
    return rows, stress, checks


def scores(pred, truth):
    point, draws = pred
    lo90, lo50, hi50, hi90 = intervals(draws)
    old_lo, old_hi = np.quantile(draws, [.05, .95], axis=0)
    # Calculate CRPS for each output coordinate without normality assumptions.
    crps = (abs(draws-truth).mean(0)
            - .5*abs(draws[:, None, :]-draws[None, :, :]).mean((0, 1)))
    return np.stack([abs(point-truth), (point-truth)**2, point-truth, crps,
                     (lo50 <= truth)&(truth <= hi50), hi50-lo50,
                     (lo90 <= truth)&(truth <= hi90), hi90-lo90,
                     (old_lo <= truth)&(truth <= old_hi), old_hi-old_lo])


def summary(per_subject):
    a = np.mean(per_subject, axis=0)
    a[1] = np.sqrt(a[1])
    fields = ['mae','rmse','bias','crps','coverage50','width50','coverage90','width90',
              'linearQuantileCoverage90','linearQuantileWidth90']
    return {key: dict(zip(fields, vals, strict=True)) for key, vals in zip(KEYS, a.T, strict=True)}


def perturb(test, stress, i):
    front, size = np.array(test['front']), test['length']
    yield from stress[test['id']]
    for factor in [.95, 1.05]:
        yield f'scale{int(factor*100)}', front*factor, size*factor
    rng = np.random.default_rng(2026+i)
    # Jitter the centreline and log width, retaining a positive silhouette.
    mid = front.mean(1) + rng.normal(0, .003*size, len(front))
    half = .5*(front[:, 1]-front[:, 0])*np.exp(rng.normal(0, .05, len(front)))
    yield 'jitter', np.column_stack([mid-half, mid+half]), size


def swapped(train):
    """Negative control. Swap profiles of adjacent lengths inside training only."""
    ordered = sorted(train, key=lambda row: row['length'])
    indices = list(range(len(ordered)))
    stop = len(indices) if len(indices)%2 == 0 else len(indices)-3
    for j in range(0, stop, 2):
        indices[j:j+2] = [j+1, j]
    if stop < len(indices):
        indices[-3:] = [stop+1, stop+2, stop]
    return [dict(row, front=(np.array(ordered[j]['front']) *
                             (row['length']/ordered[j]['length'])).tolist())
            for row, j in zip(ordered, indices, strict=True)]


def energy(draws, truth, scale):
    z = (draws-truth)/scale
    return norm(z, axis=1).mean() - .5*norm(z[:, None]-z[None, :], axis=2).mean()


def compare(per_subject, baseline, rng):
    # Conditional descriptive resampling of saved errors, not an external validation.
    delta = np.stack(per_subject[baseline])-np.stack(per_subject['contour'])
    idx = rng.integers(len(delta), size=(5000, len(delta)))
    result = {}
    for j in range(len(KEYS)):
        x = delta[:, 3, j]
        result[KEYS[j]] = dict(gain=x.mean(), wins=int((x>0).sum()),
            resample95=np.quantile(x[idx].mean(1), [.025,.975]).tolist())
    return result


def evaluate(rows, stress, checks):
    write(HERE/'training'/'all.json', dict(exclude=None, rows=rows))
    scores_by_mode = {mode: defaultdict(list) for mode in ('mm','ratio')}
    joint = {mode: defaultdict(list) for mode in scores_by_mode}
    for i, test in enumerate(rows):
        key = test['id']
        train = [r for r in rows if r['id'] != key]
        write(HERE/'training'/(key+'.json'), dict(exclude=key, rows=train))
        case = dict(**test)
        for mode, stats in scores_by_mode.items():
            scaled = mode == 'mm'
            truth = np.array([test['truth'][k] for k in KEYS])
            if not scaled:
                truth /= test['length']
            apply = fit(train, scaled)
            results = apply(test['front'], test['length'])
            scale = np.std([[r['truth'][k]/(1 if scaled else r['length'])
                             for k in KEYS] for r in train], axis=0)
            for name, pred in results.items():
                stats[name].append(scores(pred, truth))
                joint[mode][name].append(energy(pred[1], truth, scale))
            swapped_prediction = fit(swapped(train), scaled)(test['front'], test['length'])
            stats['swapped'].append(scores(swapped_prediction['contour'], truth))
            for name, outline, size in perturb(test, stress, i):
                # With unknown scale, a changed view also changes the reference span.
                observed = truth * test['length']/size if name.startswith('tilt') and not scaled else truth
                stats[name].append(scores(apply(outline, size)['contour'], observed))
            prediction = describe(results, scaled)
            prediction['warnings'] = warnings_for(train, test['front'], test['length'], scaled)
            if scaled:
                case['prediction'] = prediction
                case['baselines'] = {k: record(v[0]) for k,v in results.items() if k != 'contour'}
            else:
                case['unscaled'] = prediction
                case['truth_ratio'] = record(truth)
        write(HERE/'cases'/(key+'.json'), case)
    report = dict(n=len(rows), ids=[r['id'] for r in rows], keys=KEYS,
                  landmarks=checks, crps_gain={},
                  energy={mode: {k:np.mean(v) for k,v in out.items()} for mode,out in joint.items()})
    for mode, stats in scores_by_mode.items():
        report[mode] = {k: summary(v) for k,v in stats.items()}
        baseline = 'linear' if mode=='mm' else 'mean'
        report['crps_gain'][mode] = compare(stats, baseline, np.random.default_rng(303))
    write(HERE/'report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bones', type=Path, default=HERE.parent/'.local/vsd/Bones')
    result = evaluate(*extract(parser.parse_args().bones))
    print('Target             MAE in mm (mean, ratio, linear, contour), CRPS, coverage90')
    for key in KEYS:
        values = [result['mm'][m][key]['mae'] for m in ['mean','ratio','linear','contour']]
        print(f'{key:17}', *(f'{x:6.2f}' for x in [*values,
              result['mm']['contour'][key]['crps'], result['mm']['contour'][key]['coverage90']]))

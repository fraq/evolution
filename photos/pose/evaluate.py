"""Estimate camera sensitivity without refitting on any external participant."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from anatomy import KEYS
from anatomy.model import SOURCE, fit
from experiments.transfer import REFERENCE
from external import icl
from photos.cross_section import flip, orient, read
from photos.projection import SCALE
from photos.study import training_rows
from shape import IDS
from .capture import CACHE, POSES

HERE = Path(__file__).resolve().parent
SCALES = {'scale-5': .95, 'scale+5': 1.05}
CONDITIONS = (*POSES, *SCALES)
INDEX = KEYS.index('tibia_r')


def train():
    data = {key: read(key) for key in IDS}
    rows = training_rows(data)
    if {r['id'] for r in rows} != set(IDS) or set(icl.IDS) & set(IDS):
        raise ValueError('Invalid training split')
    center = np.mean([r['front'] for r in data.values()], axis=0)
    absolute, relative = fit(rows), fit(rows, scaled=False)

    def estimate(view, factor):
        raw = np.array(view['raw'])
        choice = orient(raw, center)
        front = flip(raw, choice['x'], choice['y'])
        h = view['height_mm'] * factor
        points = absolute(front*h, h)
        ratios = relative(front, 1.)
        return dict(height_mm=h, linear_mm=points['linear'][0][INDEX],
                    contour_mm=points['contour'][0][INDEX],
                    contour_ratio=ratios['contour'][0][INDEX],
                    mean_ratio=ratios['mean'][0][INDEX])
    return estimate


def score(row, estimate):
    views = row['views']
    if set(views) != set(POSES) or 'error' in views['front']:
        raise ValueError(f"Missing views or baseline for {row['id']}")
    out = {}
    for name in CONDITIONS:
        view = views['front' if name in SCALES else name]
        if 'error' in view:
            out[name] = dict(error=view['error'])
        else:
            out[name] = estimate(view, SCALES.get(name, 1.))
    return dict(id=row['id'], tibia_r_mm=row['tibia_r_mm'], predictions=out)


def mae(values):
    return float(np.mean(np.abs(values)))


def summarize(rows, name):
    """Compare only matched subjects. A failed view is recorded, never imputed."""
    failures = Counter(r['predictions'][name]['error'] for r in rows
                       if 'error' in r['predictions'][name])
    group = [r for r in rows if 'error' not in r['predictions'][name]]
    n = len(group)
    result = dict(accepted=n, total=len(rows), fraction=n/len(rows), rejected=failures)
    if not n:
        return result

    def values(metric, condition=name):
        return np.array([r['predictions'][condition][metric] for r in group])

    truth = np.array([r['tibia_r_mm'] for r in group])
    h0 = values('height_mm', 'front')
    delta = values('height_mm') - h0
    result.update(height_mae_mm=mae(delta), height_bias_mm=delta.mean(),
                  relative_contour_mae_pp=100*mae(values('contour_ratio')-truth/h0),
                  relative_mean_mae_pp=100*mae(values('mean_ratio')-truth/h0))
    idx = np.random.default_rng(4327).integers(n, size=(10000, n))
    for method in ('linear', 'contour'):
        current = values(method+'_mm')
        base = values(method+'_mm', 'front')
        error = current-truth
        change = np.abs(error)-np.abs(base-truth)
        result[method] = dict(mae_mm=mae(error), bias_mm=error.mean(),
                              shift_mae_mm=mae(current-base), delta_mae_mm=change.mean(),
                              delta95_mm=np.quantile(change[idx].mean(1), [.025, .975]).tolist())
    return result


def main():
    estimate = train()
    participants = []
    for key in icl.IDS:
        row = json.loads((CACHE/(key+'.json')).read_text())
        if row['id'] != key:
            raise ValueError(f'ID mismatch: {key}')
        participants.append(score(row, estimate))
    summary = {k: summarize(participants, k) for k in CONDITIONS}
    report = dict(sources=[SOURCE, REFERENCE], training_ids=IDS, pixels_per_mm=SCALE,
                  poses=POSES, mm_per_pixel_factors=SCALES, summary=summary, subjects=participants)
    (HERE/'scores.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for name, r in summary.items():
        print(name, r['accepted'], 'of', r['total'])
        if r['accepted']:
            print('  H, linear, contour, relative:', np.round([
                r['height_mae_mm'], r['linear']['mae_mm'],
                r['contour']['mae_mm'], r['relative_contour_mae_pp']], 3))


if __name__ == '__main__':
    main()

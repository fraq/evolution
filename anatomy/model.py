"""Small-sample shape regression. No mesh, landmarks or metadata at prediction time."""
from pathlib import Path
import json
import numpy as np
from .geometry import KEYS

HERE = Path(__file__).resolve().parent
SOURCE = ('Adapted outlines and dimensions from Maximilian C. M. Fischer, '
          'VSDFullBodyBoneModels https://doi.org/10.5281/zenodo.8316730 '
          'CC BY-NC-SA 4.0 https://creativecommons.org/licenses/by-nc-sa/4.0/')


def profile(front, length):
    """The same unit (px or mm) must be used for both arguments."""
    a = np.asarray(front, float)
    if a.shape != (80, 2) or not np.isfinite(a).all() or np.any(a[:, 1] <= a[:, 0]):
        raise ValueError('front must contain 80 ordered pairs of finite boundaries')
    if not np.isscalar(length) or not np.isfinite(length) or length <= 0:
        raise ValueError('length must be finite and positive')
    return ((a-a.mean())/length).reshape(-1)


def predictor(x, size, y, scaled):
    """Fit once, using matrix coefficients for all targets simultaneously."""
    y0 = y.mean(0)
    x0 = x.mean(0)
    z = x-x0
    if scaled:
        s0 = size.mean()
        slope = (size-s0) @ (y-y0) / np.sum((size-s0)**2)
        ratio = (y/size[:, None]).mean(0)
        # Partial out the intercept and unpenalised length before fitting ridge.
        x_slope = (size-s0) @ z / np.sum((size-s0)**2)
        z -= np.outer(size-s0, x_slope)
    scale = np.linalg.norm(z)/np.sqrt(len(z))
    z /= scale
    weights = z.T @ np.linalg.solve(z@z.T + np.eye(len(z)), y-y0)

    def estimate(q, length):
        out = {'mean': y0}
        dx = q-x0
        base = y0
        if scaled:
            out['ratio'] = length*ratio
            base = out['linear'] = y0 + (length-s0)*slope
            dx = dx-(length-s0)*x_slope
        out['contour'] = base + (dx/scale) @ weights
        return out
    return estimate


def fit(rows, scaled=True):
    """Nested leave-one-person-out residual vectors; rows contain only training people."""
    if len(rows) < 4 or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Require at least four distinct people')
    x = np.stack([profile(r['front'], r['length']) for r in rows])
    lengths = np.array([r['length'] for r in rows])
    y = np.array([[r['truth'][key] for key in KEYS] for r in rows])
    if not scaled:
        y /= lengths[:, None]
    estimate = predictor(x, lengths, y, scaled)
    inner = []
    for i in range(len(rows)):
        keep = np.arange(len(rows)) != i
        f = predictor(x[keep], lengths[keep], y[keep], scaled)
        residual = {name: y[i]-p for name, p in f(x[i], lengths[i]).items()}
        inner.append((f, residual))

    def apply(front, length):
        q = profile(front, length)
        points = estimate(q, length)
        draws = {name: [] for name in points}
        for f, residual in inner:
            for name, p in f(q, length).items():
                draws[name].append(p + residual[name])
        return {name: (p, np.stack(draws[name])) for name, p in points.items()}
    return apply


def intervals(samples):
    # Rank k corresponds to k/(n+1). The ordinary interpolation is audited separately.
    return np.quantile(samples, [.05, .25, .75, .95], axis=0, method='weibull')


def record(values):
    return dict(zip(KEYS, map(float, values), strict=True))


def describe(result, scaled, model='contour'):
    points, samples = result[model]
    fields = ['point', 'lo90', 'lo50', 'hi50', 'hi90']
    cols = np.vstack((points, intervals(samples)))
    targets = {key: dict(zip(fields, map(float, a), strict=True))
               for key, a in zip(KEYS, cols.T, strict=True)}
    return dict(unit='mm' if scaled else 'ratio', n=len(samples), model=model,
                targets=targets, samples=[record(row) for row in samples])


def warnings_for(rows, front, length, scaled):
    """Flags for extrapolation only; do not silently clamp predictions."""
    sizes = [r['length'] for r in rows]
    flags = []
    if scaled and not min(sizes) <= length <= max(sizes):
        flags.append('length_outside_training_range')
    x = np.stack([profile(r['front'], r['length']) for r in rows])
    center = x.mean(axis=0)
    if np.linalg.norm(profile(front, length)-center) > np.linalg.norm(x-center, axis=1).max():
        flags.append('outline_outside_training_radius')
    return flags


def predict(front, length, *, scaled=True, exclude=None, model='contour'):
    """Use exclude='002' etc when applying to a VSD study case, else all 20."""
    if exclude is not None and (not isinstance(exclude, str) or not exclude.isalnum()
                                or exclude == 'all'):
        raise ValueError('exclude must be an exact VSD case ID')
    path = HERE / 'training' / ((exclude or 'all')+'.json')
    if not path.is_file():
        raise ValueError('Unknown VSD subject or missing training export')
    data = json.loads(path.read_text())
    if data['exclude'] != exclude or any(r['id'] == exclude for r in data['rows']):
        raise ValueError('Inconsistent training split')
    predictions = fit(data['rows'], scaled)(front, length)
    if model not in predictions:
        raise ValueError(f'Available models: {list(predictions)}')
    return dict(**describe(predictions, scaled, model),
                warnings=warnings_for(data['rows'], front, length, scaled))

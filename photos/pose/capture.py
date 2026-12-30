"""Render held-out ICL views with the project's browser segmentation path."""
from concurrent.futures import ThreadPoolExecutor
import json
import tempfile

import cv2
import numpy as np

from anatomy.geometry import diameter
from external import icl
from photos.cross_section import read
from photos.projection import SCALE, observe, render
from shape import ROOT

CACHE = ROOT / '.local/pose'
POSES = {
    'front': {},
    'roll45': {'roll': 45},
    'yaw-20': {'yaw': -20},
    'yaw+20': {'yaw': 20},
    'yaw-40': {'yaw': -40},
    'yaw+40': {'yaw': 40},
    'tilt-15': {'tilt': -15},
    'tilt+15': {'tilt': 15},
    'perspective': {'distance': 1000},
}


def capture(subject):
    femur, shank = icl.load(subject)
    base = read(subject)
    views = {}
    for name, config in POSES.items():
        try:
            image, _ = render(femur, **config)
        except ValueError as exc:
            if str(exc) != 'Synthetic object outside sensor':
                raise
            views[name] = dict(error=str(exc))
            continue
        obs = observe(image)
        if 'error' in obs:
            views[name] = dict(error=obs['error'])
            continue
        height = obs['heightPx'] / SCALE
        raw = np.asarray(obs['front']) / obs['heightPx']
        if name == 'front':
            np.testing.assert_allclose(height, float(base['length']), rtol=1e-10)
            np.testing.assert_allclose(raw, base['raw'], atol=1e-10)
        views[name] = dict(height_mm=height, raw=raw.tolist())
    tibia, _ = icl.components(shank)
    return dict(id=subject, tibia_r_mm=diameter(tibia['vertices']), views=views)


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    tempfile.tempdir = str(CACHE)
    cv2.setNumThreads(1)
    # One Python process, up to two concurrent calls to the project's Node reader.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for record in pool.map(capture, icl.IDS):
            key = record['id']
            failed = [k for k, v in record['views'].items() if 'error' in v]
            print(key, 'rejected', failed, flush=True)
            out = CACHE / (key + '.json')
            out.write_text(json.dumps(record, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

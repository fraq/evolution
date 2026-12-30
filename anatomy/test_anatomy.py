"""Run from the root with .venv/bin/python -m unittest anatomy.test_anatomy."""
import json
import unittest
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import pdist
from shape import IDS
from . import KEYS, landmarks, measurements, predict
from .geometry import diameter
from .model import HERE, intervals, profile
from .study import scores


def read(path):
    return json.loads((HERE / path).read_text())


class Study(unittest.TestCase):
    def test_splits_predictions_and_report(self):
        rows = read('training/all.json')['rows']
        self.assertEqual([r['id'] for r in rows], IDS)
        report = read('report.json')
        for scaled, mode in [(True, 'mm'), (False, 'ratio')]:
            values = []
            for key in IDS:
                data = read(f'training/{key}.json')
                self.assertEqual(data['exclude'], key)
                self.assertEqual(data['rows'], [r for r in rows if r['id'] != key])
                case = read(f'cases/{key}.json')
                pred = predict(case['front'], case['length'], exclude=key, scaled=scaled)
                self.assertEqual(pred['n'], 19)
                saved = case['prediction' if scaled else 'unscaled']
                self.assertEqual(saved['unit'], mode)
                for k in KEYS:
                    for field, p in pred['targets'][k].items():
                        self.assertAlmostEqual(p, saved['targets'][k][field], places=7)
                samples = np.array([[s[k] for k in KEYS] for s in pred['samples']])
                self.assertTrue(np.all(samples>0))
                truth = np.array([case['truth'][k] for k in KEYS]) / (1 if scaled else case['length'])
                points = np.array([pred['targets'][k]['point'] for k in KEYS])
                values.append(scores((points, samples), truth))
            for idx, field in [(0,'mae'), (3,'crps'), (6,'coverage90')]:
                expected = [report[mode]['contour'][k][field] for k in KEYS]
                np.testing.assert_allclose(np.mean(values, axis=0)[idx], expected, atol=1e-8)

    def test_input_units_and_invalid_data(self):
        case = read('cases/002.json')
        a, h = np.array(case['front']), case['length']
        ref = predict(a, h, scaled=False)
        query = predict(a*3+100, h*3, scaled=False)
        self.assertEqual(ref['n'], 20)
        for k in KEYS:
            self.assertAlmostEqual(ref['targets'][k]['point'], query['targets'][k]['point'])
        for bad, length in [(a[:-1],h),(a[:,::-1],h),(a,0),(a,np.inf),(a * np.nan,h)]:
            with self.assertRaises(ValueError):
                profile(bad, length)
        with self.assertRaises(ValueError):
            predict(a, h, exclude='2')

    def test_statistics(self):
        draws = np.arange(1.,20.)[:,None]
        np.testing.assert_allclose(intervals(draws).ravel(), [1.,5.,15.,19.])
        p = np.array([1.])
        self.assertAlmostEqual(scores((p,np.array([[0.],[2.]])),p)[3,0],.5)
        v = np.random.default_rng(42).normal(size=(50,3))
        self.assertAlmostEqual(diameter(v),pdist(v).max())

    @unittest.skipUnless((HERE.parent/'.local/vsd/Bones/002.mat').exists(), 'requires VSD')
    def test_rigid_pose_and_mirroring(self):
        items = loadmat(HERE.parent/'.local/vsd/Bones/002.mat', simplify_cells=True)['B']
        bones = {b['name']:b['mesh'] for b in items}
        mat = np.array([[0.,0.,1.],[0.,-1.,0.],[-1.,0.,0.]])
        shift = [133., -212., 90.]
        moved = {k:dict(m, vertices=m['vertices']@mat+shift) for k,m in bones.items()}
        for side in ['R','L']:
            after = landmarks(moved, side)
            for k,v in landmarks(bones, side).items():
                np.testing.assert_allclose(v@mat+shift,after[k],atol=1e-6)
        ref = read('cases/002.json')['truth']
        for k, v in measurements(moved).items():
            self.assertAlmostEqual(ref[k],v,places=5)


if __name__ == '__main__':
    unittest.main()

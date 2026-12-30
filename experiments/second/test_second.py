"""Run from the repository root with python -m unittest experiments.second.test_second."""
import json
import unittest
import numpy as np
from experiments.second import study
from shape import ROOT, IDS
from external import icl


class SecondMeasurement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((study.HERE/'observations.json').read_text())['rows']
        cls.r = study.run(cls.rows)

    def test_paired_people_and_baseline(self):
        scores = json.loads((ROOT/'photos/scores.json').read_text())['scores']
        old = {r['id']:r['tibia']['linear'] for r in scores}
        self.assertEqual(self.r['n_train'],20)
        self.assertEqual([x['id'] for x in self.r['cases']],list(icl.IDS))
        for x in self.r['cases']:
            self.assertAlmostEqual(x['truth'],old[x['id']]['truth'],places=6)
            self.assertAlmostEqual(x['predicted']['0']['front'],old[x['id']]['point'],places=6)

    def test_feature_isolation(self):
        train = [r for r in self.rows if r['id'] in IDS]
        test = [r for r in self.rows if r['id'] in icl.IDS]
        y = np.arange(len(train))
        _,p = study.train_and_apply(train,y,test)
        changed = [dict(row,direct=1000.,truth=999.) for row in test]
        _,q = study.train_and_apply(train,y,changed)
        for angle in study.ANGLES:
            np.testing.assert_array_equal(p[angle]['direct'],p['0']['direct'])
            for k in ['front','max_view','front_side']:
                np.testing.assert_array_equal(p[angle][k],q[angle][k])

    def test_noise_formula(self):
        noise = np.linspace(-3.,3.,100001)
        for error in [-6,-3,-1,0,1.3,4]:
            expected = np.mean(abs(noise+error))
            self.assertAlmostEqual(expected,study.uniform_mae(error,3.),delta=2e-5)

    def test_reproducibility(self):
        report = json.loads((study.HERE/'report.json').read_text())
        for angle in study.ANGLES:
            for model in study.MODELS:
                saved = report['results'][angle]['tibia'][model]
                current = self.r['results'][angle]['tibia'][model]
                for k, v in current.items():
                    np.testing.assert_allclose(v,saved[k],atol=1e-8)

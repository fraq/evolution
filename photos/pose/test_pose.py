"""Regression tests. Requires the committed scores, not the original meshes."""
import json
import unittest

import numpy as np

from external import icl
from shape import IDS
from .evaluate import CONDITIONS, HERE, SCALES, summarize


class PoseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((HERE/'scores.json').read_text())
        cls.rows = cls.report['subjects']

    def test_external_split(self):
        self.assertEqual(self.report['training_ids'], IDS)
        self.assertTrue(set(IDS).isdisjoint(icl.IDS))
        self.assertEqual([r['id'] for r in self.rows], list(icl.IDS))
        for row in self.rows:
            self.assertEqual(tuple(row['predictions']), CONDITIONS)

    def test_front_matches_independent_study(self):
        base = json.loads((HERE.parent/'scores.json').read_text())
        by_id = {r['id']: r['tibia'] for r in base['scores']}
        for row in self.rows:
            front = row['predictions']['front']
            for model in ('linear', 'contour'):
                old = by_id[row['id']][model]
                self.assertAlmostEqual(row['tibia_r_mm'], old['truth'], places=7)
                self.assertAlmostEqual(front[model+'_mm'], old['point'], places=7)
        self.assertEqual(self.report['summary']['front']['height_mae_mm'], 0.)

    def test_calibration_only(self):
        for row in self.rows:
            pred = row['predictions']
            front = pred['front']
            for name, factor in SCALES.items():
                self.assertAlmostEqual(pred[name]['height_mm'], front['height_mm']*factor)
                self.assertEqual(pred[name]['contour_ratio'], front['contour_ratio'])
            for metric in ('linear_mm', 'contour_mm'):
                mid = (pred['scale-5'][metric]+pred['scale+5'][metric])/2
                self.assertAlmostEqual(mid, front[metric], places=7)

    def test_aggregate_and_denominator(self):
        for name in CONDITIONS:
            result = self.report['summary'][name]
            self.assertEqual(result['total'], 35)
            self.assertEqual(result['accepted'] + sum(result['rejected'].values()), 35)
            accepted = [r for r in self.rows if 'error' not in r['predictions'][name]]
            self.assertEqual(len(accepted), result['accepted'])
            if accepted:
                errors = [abs(r['predictions'][name]['contour_ratio'] -
                              r['tibia_r_mm']/r['predictions']['front']['height_mm'])
                          for r in accepted]
                self.assertAlmostEqual(result['relative_contour_mae_pp'], np.mean(errors)*100)
            self.assertEqual(result, summarize(self.rows, name))

    def test_rejections_do_not_bias_pairing(self):
        def view(h, p):
            return dict(height_mm=h, linear_mm=p, contour_mm=p, contour_ratio=.8, mean_ratio=.8)
        bad = dict(error='test')
        a = dict(tibia_r_mm=360., predictions={'front': view(450., 355.), 'x': view(460., 369.)})
        b = dict(tibia_r_mm=380., predictions={'front': view(470., 410.), 'x': bad})
        summary = summarize([a, b], 'x')
        self.assertEqual(summary['fraction'], .5)
        self.assertEqual(summary['height_mae_mm'], 10.)
        self.assertEqual(summary['contour']['delta_mae_mm'], 4.)
        self.assertEqual(summary['linear']['shift_mae_mm'], 14.)
        self.assertNotIn('contour', summarize([b], 'x'))


if __name__ == '__main__':
    unittest.main()

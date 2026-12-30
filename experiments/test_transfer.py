"""Audit stored external results without another download."""
import hashlib
import json
import unittest
import numpy as np
from experiments.transfer import HERE, TRAIN, TARGETS, describe, aggregate, contrast
from external.icl import IDS


class TestTransfer(unittest.TestCase):
    def test_scoring(self):
        # Empirical distribution {0, 2}, observed 1. CRPS = 1 - 0.5.
        self.assertAlmostEqual(describe(1, [0,2], 1)['crps'], .5)
        self.assertAlmostEqual(describe(2, [2,2,2], 2)['crps'], 0)

    def test_report(self):
        report = json.loads((HERE/'transfer-summary.json').read_text())
        rows = json.loads((HERE/'transfer-cases.json').read_text())
        self.assertEqual(report['train_sha256'],hashlib.sha256(TRAIN.read_bytes()).hexdigest())
        self.assertEqual([r['id'] for r in rows],list(IDS))
        self.assertEqual(report['rejected'],0)
        for t in TARGETS:
            for k, expected in report['summary'][t].items():
                actual = aggregate([r[t][k] for r in rows])
                for name, value in expected.items():
                    self.assertAlmostEqual(actual[name],value)
            for k, expected in report['comparisons'][t].items():
                actual = contrast([(r[t][k],r[t]['contour']) for r in rows])
                for name, value in expected.items():
                    np.testing.assert_allclose(actual[name],value)
            for row in rows:
                y = row[t]['mean']['truth']
                for k,s in row[t].items():
                    self.assertAlmostEqual(s['truth'], y/row['height_mm'] if k.startswith('relative') else y)
                    self.assertTrue(s['lo90'] <= s['lo50'] <= s['median'] <= s['hi50'] <= s['hi90'])
                    self.assertGreaterEqual(s['crps'],0)


if __name__ == '__main__':
    unittest.main()

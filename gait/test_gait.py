import json
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import torch

from benchmark import comparison, matched_unpaired_input
from data import Trial, aligned_times, canonical_xyz, extract_cycles
from download import DIRECTORY, SOURCE
from models import leave_one_person_out, mirror, subject_weights, train


CONFIG = json.loads((DIRECTORY / 'config.json').read_text(encoding='utf-8'))


class ClockTests(unittest.TestCase):
    def test_exact_matlab_crop_reconciles_real_sample_counts(self):
        angle, force = aligned_times(34517, 41939, 120, 1200)
        self.assertEqual(len(angle), 743)
        self.assertEqual(len(force), 7423)
        self.assertAlmostEqual(angle[0], 4 / 1200)
        self.assertAlmostEqual(angle[-1], 7424 / 1200)
        np.testing.assert_allclose(np.diff(angle), 1 / 120)

    def test_axis_mapping(self):
        np.testing.assert_array_equal(canonical_xyz(np.array([[1, 2, 3]])), [[-2, 1, 3]])

    def test_hidden_force_and_angles_cannot_anchor_visible_phase(self):
        force_time = np.arange(6000) / 1200
        angle_time = np.arange(600) / 120
        force = np.zeros((6000, 2, 3))
        force[:, 0, 2] = 100 * ((force_time % 1) < 0.6)
        force[:, 1, 2] = 100 * (((force_time + 0.5) % 1) < 0.6)
        angles = np.broadcast_to(angle_time[:, None, None], (600, 2, 3)).copy()
        original = Trial(1, 1, 1.25, angle_time, force_time, angles, force,
                         np.zeros((600, 3)), np.zeros((600, 2, 6, 3)))
        counterfactual = replace(original, angles=angles.copy(), force=force.copy())
        counterfactual.angles[:, 1] += 500
        counterfactual.force[:, 1] = -100
        clean = list(extract_cycles(original, 0, CONFIG))
        altered = list(extract_cycles(counterfactual, 0, CONFIG))
        self.assertEqual(len(clean), 3)
        for before, after in zip(clean, altered, strict=True):
            self.assertEqual(before.start_s, after.start_s)
            self.assertAlmostEqual(before.duration_s, 1.0)
            self.assertEqual(before.duration_s, after.duration_s)
            np.testing.assert_allclose(before.angles[:, 0], after.angles[:, 0])
            np.testing.assert_allclose(after.angles[:, 1], before.angles[:, 1] + 500)
            np.testing.assert_allclose(before.angles[:, 0], before.angles[:, 1])


class ModelTests(unittest.TestCase):
    def test_split_and_weights_keep_people_and_directions_together(self):
        people = np.array([3, 5, 3, 1, 5, 1, 5, 1, 5])
        sides = np.array([0, 0, 1, 0, 1, 0, 0, 1, 0])
        weights = subject_weights(people, sides)
        for train_mask, test_mask in leave_one_person_out(people):
            self.assertEqual(len(set(people[test_mask])), 1)
            self.assertTrue(set(people[train_mask]).isdisjoint(people[test_mask]))
            for side in (0, 1):
                self.assertAlmostEqual(weights[test_mask & (sides == side)].sum(), 1 / 6)

    def test_half_cycle_preserves_sagittal_sign_and_wraps(self):
        observed = np.arange(24).reshape(1, 8, 3)
        np.testing.assert_array_equal(mirror(observed)[:, :4], observed[:, 4:])
        np.testing.assert_array_equal(mirror(mirror(observed)), observed)

    def test_mismatch_control_always_uses_a_training_observer(self):
        x = np.arange(4).reshape(-1, 1, 1)
        sides = np.array([0, 1, 0, 1])
        speeds = np.full(4, 1.25)
        train_mask = np.array([True, True, False, False])
        mismatched = matched_unpaired_input(x, sides, speeds, train_mask, ~train_mask, np.random.default_rng(42))
        np.testing.assert_array_equal(mismatched, x[:2])

    def test_models_use_training_mean_or_visible_input_and_return_all_angles(self):
        torch.set_num_threads(1)
        cfg = {**CONFIG, 'neural_batch_size': 4, 'neural_updates': 3}
        people = np.repeat([1, 2, 3], 4)
        sides = np.tile([0, 1], 6)
        x = np.random.default_rng(7).normal(size=(12, 20, 3))
        y = mirror(x) + 2
        train_mask, test_mask = list(leave_one_person_out(people))[-1]
        fitted = train(x[train_mask], y[train_mask], sides[train_mask], people[train_mask], cfg)
        before = fitted.predict(x[test_mask], sides[test_mask])
        y[test_mask] = 9999
        after = fitted.predict(x[test_mask], sides[test_mask])
        for name, predicted in before.items():
            self.assertEqual(predicted.shape, (4, 20, 3))
            self.assertTrue(np.isfinite(predicted).all())
            np.testing.assert_array_equal(predicted, after[name])
        np.testing.assert_allclose(comparison(before['half_cycle_mirror'], mirror(x[test_mask]) + 2, sides[test_mask])['mae_deg'], 2)


class ExportTests(unittest.TestCase):
    def test_example_and_mechanics_share_the_same_cycles_and_frame(self):
        example = json.loads((DIRECTORY / 'example.json').read_text(encoding='utf-8'))
        mechanics = json.loads((DIRECTORY / 'mechanics.json').read_text(encoding='utf-8'))
        for key in ('schema_version', 'sample_size', 'phase', 'speed_mps', 'phase_reference', 'cycles'):
            self.assertEqual(example[key], mechanics[key])
        self.assertEqual(example['source']['license'], SOURCE['license']['url'])
        self.assertEqual(len(example['phase']), 100)
        self.assertEqual(example['phase'][-1], 0.99)
        self.assertEqual(example['contact_fraction']['right'][0], 1)
        self.assertEqual(np.array(example['angle_mean_deg']['left']).shape, (100, 3))
        self.assertLess(np.min(example['angle_mean_deg']['right'], axis=0)[2], 0)
        self.assertGreater(np.max(example['angle_mean_deg']['right'], axis=0)[1], 45)
        self.assertEqual(mechanics['pelvis_displacement_m']['mean'][0], [0, 0, 0])
        left_hip = np.array(mechanics['landmark_position_m']['left']['hip']['mean'])
        right_hip = np.array(mechanics['landmark_position_m']['right']['hip']['mean'])
        np.testing.assert_allclose(left_hip, -right_hip, atol=1e-5)
        self.assertGreater(np.mean(left_hip[:, 1]), 0.02)
        self.assertLess(np.mean(mechanics['landmark_position_m']['right']['ankle']['mean'], axis=0)[2], -0.5)


if __name__ == '__main__':
    unittest.main()

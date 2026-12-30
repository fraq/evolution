import json
from pathlib import Path
import unittest
from dataclasses import replace

import numpy as np

from mechanics.forces.force_check import (
    AXES, BODY_WEIGHT_FORCE, CENTER_SCENARIOS, DEFAULT_HARMONICS, DEFAULT_INPUT,
    GRAVITY_MPS2, HARMONICS, MASS_SCENARIOS, POINTS, SIDES, UPPER_CENTER_OFFSET_M,
    evaluate, force_error, periodic_derivative, reaction_force, read_cycle, segmental_com,
)


class DifferentiationTests(unittest.TestCase):
    def test_derivatives_and_removal_of_high_harmonics(self):
        period = 1.24
        phase = np.arange(100) / 100
        omega = 2 * np.pi * 3 / period
        wave = np.cos(2 * np.pi * 3 * phase)
        position = 0.02 * wave + 0.1 * np.sin(2 * np.pi * 11 * phase) + 10
        retained = periodic_derivative(position[:, None], period, 6, 0).ravel()
        velocity = periodic_derivative(position[:, None], period, 6, 1).ravel()
        acceleration = periodic_derivative(position[:, None], period, 6, 2).ravel()
        np.testing.assert_allclose(retained, 10 + 0.02 * wave, atol=1e-12)
        np.testing.assert_allclose(velocity, -0.02 * omega * np.sin(2 * np.pi * 3 * phase), atol=1e-12)
        np.testing.assert_allclose(acceleration, -0.02 * omega**2 * wave, atol=1e-11)
        np.testing.assert_allclose(acceleration.mean(), 0, atol=1e-12)

    def test_reaction_has_correct_orientation_and_weight_normalization(self):
        values = np.array([[0, 0, 0], [1, -2, -3], [0, 0, -1]]) * GRAVITY_MPS2
        force = reaction_force(values)
        np.testing.assert_allclose(force, [[0, 0, 1], [1, -2, -2], [0, 0, 0]])

    def test_vector_rmse_is_norm_of_component_rmse(self):
        measured = np.zeros((2, 3))
        force = np.array([[1, 0, -2], [-1, 0, 2]])
        result = force_error(force, measured)
        self.assertEqual(list(result['rmse_bw']), list(AXES))
        np.testing.assert_allclose(list(result['rmse_bw'].values()), [1, 0, 2])
        self.assertAlmostEqual(result['vector_rmse_bw'], np.sqrt(5))
        self.assertEqual(list(result['mean_error_bw'].values()), [0, 0, 0])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = json.loads(DEFAULT_INPUT.read_text(encoding='utf-8'))
        cls.cycle = read_cycle(cls.source)

    def test_global_landmarks_follow_pelvis_and_grf_is_bilateral_sum(self):
        cycle = self.cycle
        for side in SIDES:
            for point in POINTS:
                relative = self.source['landmark_position_m'][side][point]['mean']
                np.testing.assert_allclose(cycle.landmarks[side][point] - cycle.pelvis, relative)
        total = np.sum([self.source['grf_mean_bw'][side] for side in SIDES], axis=0)
        np.testing.assert_allclose(cycle.measured_grf, total)
        np.testing.assert_allclose((cycle.landmarks['left']['hip'] + cycle.landmarks['right']['hip']) / 2,
                                   cycle.pelvis, atol=1e-5)

    def test_rigidly_translating_legs_have_same_acceleration_as_pelvis(self):
        cycle = self.cycle
        landmarks = {
            side: {point: cycle.pelvis + values[0] - cycle.pelvis[0]
                   for point, values in cycle.landmarks[side].items()}
            for side in SIDES
        }
        rigid = replace(cycle, landmarks=landmarks)
        fixed_offset = np.array([4.1, -1.8, 2.4])
        moved_landmarks = {side: {point: value + fixed_offset for point, value in points.items()}
                           for side, points in landmarks.items()}
        moved = replace(rigid, pelvis=cycle.pelvis + fixed_offset, landmarks=moved_landmarks)
        centers = CENTER_SCENARIOS['nominal']
        for variant in MASS_SCENARIOS.values():
            self.assertAlmostEqual(variant.upper + 2 * (variant.thigh + variant.shank + variant.foot), 1)
            original = segmental_com(rigid, variant, centers)
            np.testing.assert_allclose(segmental_com(moved, variant, centers) - original,
                                       np.broadcast_to(fixed_offset, original.shape))
            np.testing.assert_allclose(periodic_derivative(original, rigid.period_s, DEFAULT_HARMONICS, 2),
                                       periodic_derivative(cycle.pelvis, rigid.period_s, DEFAULT_HARMONICS, 2), atol=1e-12)
        upper_only = replace(MASS_SCENARIOS['nominal'], thigh=0, shank=0, foot=0)
        np.testing.assert_allclose(segmental_com(rigid, upper_only, centers), rigid.pelvis + UPPER_CENTER_OFFSET_M)

    def test_incomplete_or_reordered_input_is_rejected(self):
        with self.assertRaises(ValueError):
            read_cycle({**self.source, 'phase': list(np.linspace(0, 1, len(self.cycle.phase)))})
        with self.assertRaises(ValueError):
            read_cycle({**self.source, 'axis_order': ['up', 'forward', 'left']})

    def test_results_match_input_force_balance_and_report_all_scenarios(self):
        result = evaluate(self.cycle, self.source)
        curves = result['series']['predicted_grf_bw']
        for name, curve in curves.items():
            np.testing.assert_allclose(np.mean(curve, axis=0), BODY_WEIGHT_FORCE, atol=1e-12)
            self.assertEqual(result['scores'][name], force_error(np.asarray(curve), self.cycle.measured_grf))
        self.assertEqual(len(result['smoothing_and_anthropometry_sensitivity']),
                         len(HARMONICS) * len(MASS_SCENARIOS) * len(CENTER_SCENARIOS))
        primary = [row for row in result['smoothing_and_anthropometry_sensitivity']
                   if row['harmonics'] == DEFAULT_HARMONICS and row['mass_scenario'] == row['center_scenario'] == 'nominal']
        self.assertEqual(primary[0]['segmental'], result['scores']['segmental'])
        recorded = json.loads(Path(__file__).with_name('results.json').read_text(encoding='utf-8'))
        np.testing.assert_allclose([score['vector_rmse_bw'] for score in result['scores'].values()],
                                   [score['vector_rmse_bw'] for score in recorded['scores'].values()], rtol=1e-9)


if __name__ == '__main__':
    unittest.main()

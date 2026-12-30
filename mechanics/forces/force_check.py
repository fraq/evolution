"""Compare total ground reaction predicted from kinematics with belt forces."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parent
DEFAULT_INPUT = DIRECTORY.parents[1] / 'gait' / 'mechanics.json'
AXES = ('forward', 'left', 'up')
SIDES = ('left', 'right')
POINTS = ('hip', 'knee', 'ankle', 'heel_marker', 'foot_distal')
GRAVITY_MPS2 = 9.80665
BODY_WEIGHT_FORCE = np.array([0.0, 0.0, 1.0])
UPPER_CENTER_OFFSET_M = np.array([0.0, 0.0, 0.30])
DEFAULT_HARMONICS = 6
HARMONICS = (3, 4, 5, 6, 8, 10, 12)


@dataclass(frozen=True)
class LimbMass:
    thigh: float
    shank: float
    foot: float

    @property
    def upper(self):
        return 1 - 2 * (self.thigh + self.shank + self.foot)


@dataclass(frozen=True)
class CenterFractions:
    thigh: float
    shank: float
    foot: float


MASS_SCENARIOS = {
    'lighter_legs': LimbMass(0.085, 0.040, 0.0125),
    'nominal': LimbMass(0.100, 0.0465, 0.0145),
    'heavier_legs': LimbMass(0.130, 0.055, 0.0180),
}
CENTER_SCENARIOS = {
    'more_proximal': CenterFractions(0.380, 0.380, 0.35),
    'nominal': CenterFractions(0.433, 0.433, 0.50),
    'more_distal': CenterFractions(0.480, 0.480, 0.65),
}


@dataclass(frozen=True)
class RecordedCycle:
    phase: np.ndarray
    period_s: float
    period_sd_s: float
    pelvis: np.ndarray
    landmarks: dict
    measured_grf: np.ndarray


def read_cycle(data):
    if data['schema_version'] != 1 or tuple(data['axis_order']) != AXES:
        raise ValueError('Ожидается версия 1 и порядок осей forward, left, up.')
    phase = np.asarray(data['phase'], dtype=float)
    if phase.ndim != 1 or len(phase) <= 2 * max(HARMONICS):
        raise ValueError('Недостаточно равноотстоящих отсчётов для проверки.')
    if not np.allclose(phase, np.arange(len(phase)) / len(phase), rtol=0, atol=1e-5):
        raise ValueError('Фаза должна быть равномерной, от 0 до 1 без дублирования конца.')
    period_s = float(data['cycle_duration_s']['mean'])
    period_sd_s = float(data['cycle_duration_s']['sd'])
    if not np.isfinite([period_s, period_sd_s]).all() or not 0 <= period_sd_s < period_s:
        raise ValueError('Некорректная длительность цикла или её разброс.')

    def curve(values):
        array = np.asarray(values, dtype=float)
        if array.shape != (len(phase), 3) or not np.isfinite(array).all():
            raise ValueError('Каждая кривая должна содержать по три конечных координаты на фазу.')
        return array

    pelvis = curve(data['pelvis_displacement_m']['mean'])
    landmarks = {
        side: {point: pelvis + curve(data['landmark_position_m'][side][point]['mean']) for point in POINTS}
        for side in SIDES
    }
    measured = sum(curve(data['grf_mean_bw'][side]) for side in SIDES)
    return RecordedCycle(phase, period_s, period_sd_s, pelvis, landmarks, measured)


def segmental_com(cycle, masses, centers):
    if min(masses.thigh, masses.shank, masses.foot, masses.upper) < 0:
        raise ValueError('Доли массы не могут быть отрицательными.')
    if not all(0 <= value <= 1 for value in (centers.thigh, centers.shank, centers.foot)):
        raise ValueError('Положение центра сегмента должно лежать между его опорными точками.')
    com = masses.upper * (cycle.pelvis + UPPER_CENTER_OFFSET_M)
    for side in SIDES:
        points = cycle.landmarks[side]
        hip, knee, ankle, heel, forefoot = (points[point] for point in POINTS)
        thigh_center = hip + (knee - hip) * centers.thigh
        shank_center = knee + (ankle - knee) * centers.shank
        foot_center = heel + (forefoot - heel) * centers.foot
        com += masses.thigh * thigh_center + masses.shank * shank_center + masses.foot * foot_center
    return com


def periodic_derivative(samples, period_s, harmonics, order):
    """Differentiate (phase sample, component) positions over one complete cycle."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or not np.isfinite(samples).all():
        raise ValueError('Ожидается конечная матрица координат цикла.')
    count = len(samples)
    if not 0 <= harmonics <= (count - 1) // 2 or order not in (0, 1, 2):
        raise ValueError('Недопустимое число гармоник или порядок производной.')
    if not np.isfinite(period_s) or period_s <= 0:
        raise ValueError('Длительность цикла должна быть положительной.')
    spectrum = np.fft.rfft(samples, axis=0)
    spectrum[harmonics + 1:] = 0
    angular_frequency = 2 * np.pi * np.fft.rfftfreq(count, d=period_s / count)
    spectrum *= (1j * angular_frequency[:, None]) ** order
    return np.fft.irfft(spectrum, n=count, axis=0)


def reaction_force(acceleration):
    return acceleration / GRAVITY_MPS2 + BODY_WEIGHT_FORCE


def force_error(predicted, measured):
    error = predicted - measured
    per_axis = np.sqrt(np.mean(error**2, axis=0))
    return {
        'rmse_bw': {axis: float(value) for axis, value in zip(AXES, per_axis, strict=True)},
        'vector_rmse_bw': float(np.linalg.norm(per_axis)),
        'mean_error_bw': {axis: float(value) for axis, value in zip(AXES, error.mean(axis=0), strict=True)},
    }


def evaluate(cycle, source):
    nominal_com = segmental_com(cycle, MASS_SCENARIOS['nominal'], CENTER_SCENARIOS['nominal'])
    acceleration = periodic_derivative(nominal_com, cycle.period_s, DEFAULT_HARMONICS, 2)
    pelvis_acceleration = periodic_derivative(cycle.pelvis, cycle.period_s, DEFAULT_HARMONICS, 2)
    predictions = {
        'segmental': reaction_force(acceleration),
        'pelvis_only': reaction_force(pelvis_acceleration),
        'constant': np.broadcast_to(BODY_WEIGHT_FORCE, cycle.measured_grf.shape),
    }
    sweeps = []
    for harmonic in HARMONICS:
        pelvis_force = reaction_force(periodic_derivative(cycle.pelvis, cycle.period_s, harmonic, 2))
        for mass_name, masses in MASS_SCENARIOS.items():
            for center_name, centers in CENTER_SCENARIOS.items():
                com = segmental_com(cycle, masses, centers)
                force = reaction_force(periodic_derivative(com, cycle.period_s, harmonic, 2))
                sweeps.append({
                    'harmonics': harmonic, 'cutoff_hz': harmonic / cycle.period_s,
                    'mass_scenario': mass_name, 'center_scenario': center_name,
                    'segmental': force_error(force, cycle.measured_grf),
                    'pelvis_only': force_error(pelvis_force, cycle.measured_grf),
                })
    period_sensitivity = []
    for period in (cycle.period_s - cycle.period_sd_s, cycle.period_s, cycle.period_s + cycle.period_sd_s):
        force = reaction_force(periodic_derivative(nominal_com, period, DEFAULT_HARMONICS, 2))
        period_sensitivity.append({'period_s': period, 'segmental': force_error(force, cycle.measured_grf)})

    return {
        'schema_version': 1,
        'source': source['source'],
        'participants': source['sample_size'], 'cycles': source['cycles'], 'speed_mps': source['speed_mps'],
        'phase_reference': source['phase_reference'], 'axis_order': list(AXES),
        'phase': cycle.phase.tolist(), 'period_s': cycle.period_s,
        'force_units': 'fraction of body weight', 'gravity_mps2': GRAVITY_MPS2,
        'measured_grf_normalization': source['force_normalization'],
        'primary_harmonics': DEFAULT_HARMONICS, 'primary_cutoff_hz': DEFAULT_HARMONICS / cycle.period_s,
        'upper_com_offset_m': UPPER_CENTER_OFFSET_M.tolist(),
        'mass_fraction_scenarios': {name: {**asdict(masses), 'upper': masses.upper}
                                    for name, masses in MASS_SCENARIOS.items()},
        'mass_fraction_convention': 'Each listed leg segment fraction applies separately to the left and right leg.',
        'center_fraction_scenarios': {name: asdict(centers) for name, centers in CENTER_SCENARIOS.items()},
        'center_fraction_convention': 'Fractions along hip to knee, knee to ankle, heel skin marker to modeled distal foot.',
        'scores': {name: force_error(force, cycle.measured_grf) for name, force in predictions.items()},
        'smoothing_and_anthropometry_sensitivity': sweeps,
        'period_sensitivity': period_sensitivity,
        'series': {
            'measured_grf_bw': cycle.measured_grf.tolist(),
            'predicted_grf_bw': {name: force.tolist() for name, force in predictions.items()},
            'pelvis_world_position_m': cycle.pelvis.tolist(),
            'landmark_world_position_m': {side: {name: points.tolist() for name, points in cycle.landmarks[side].items()}
                                          for side in SIDES},
            'segmental_com_world_position_m': nominal_com.tolist(),
            'segmental_com_periodic_fit_m': periodic_derivative(nominal_com, cycle.period_s, DEFAULT_HARMONICS, 0).tolist(),
            'segmental_com_acceleration_mps2': acceleration.tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path, default=DIRECTORY / 'results.json')
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding='utf-8'))
    result = evaluate(read_cycle(source), source)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for name, score in result['scores'].items():
        numbers = ' '.join(f'{axis}={rmse:.4f}' for axis, rmse in score['rmse_bw'].items())
        print(f"{name} {numbers} vector={score['vector_rmse_bw']:.4f} BW")


if __name__ == '__main__':
    main()

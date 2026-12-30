"""Create synchronous cycles using only the observed leg as a clock."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat

from download import SOURCE, checked_inputs

SIDES = ('left', 'right')
JOINTS = ('hip_flexion', 'knee_flexion', 'ankle_dorsiflexion')
AXES = ('forward', 'left', 'up')
LANDMARKS = ('hip', 'knee', 'ankle', 'foot_distal', 'heel_marker', 'fifth_metatarsal_marker')


@dataclass(frozen=True)
class Trial:
    subject: int
    trial: int
    speed_mps: float
    angle_t: np.ndarray
    force_t: np.ndarray
    angles: np.ndarray
    force: np.ndarray
    pelvis: np.ndarray
    landmarks: np.ndarray


@dataclass(frozen=True)
class Cycle:
    subject: int
    trial: int
    speed_mps: float
    side: int
    start_s: float
    duration_s: float
    angles: np.ndarray
    contact: np.ndarray
    force: np.ndarray
    pelvis: np.ndarray
    pelvis_velocity: np.ndarray
    landmarks: np.ndarray


def aligned_times(start_grf, end_grf, angle_rate, force_rate):
    ratio, remainder = divmod(force_rate, angle_rate)
    if remainder or not (0 < start_grf < end_grf):
        raise ValueError('Некорректные индексы границ или частоты записи')
    # The authors use 1-based inclusive indices and MATLAB round for MoCap.
    start_frame = (2 * start_grf + ratio) // (2 * ratio)
    end_frame = (2 * end_grf + ratio) // (2 * ratio)
    force_t = np.arange(end_grf - start_grf + 1) / force_rate
    angle_t = (np.arange(start_frame, end_frame + 1) * ratio - (start_grf - 1)) / force_rate
    return angle_t, force_t


def canonical_xyz(vectors):
    return vectors[..., [1, 0, 2]] * np.array([-1, 1, 1])


def read_trial(raw, subject, number, speed, start, end, cfg):
    if not isinstance(raw, dict) or not isinstance(raw.get('Link_Model_Based'), dict):
        raise ValueError(f'Нет опубликованной кинематики для записи {subject}:{number}')
    angle_t, force_t = aligned_times(start, end, cfg['angle_rate_hz'], cfg['force_rate_hz'])
    joint_data = raw['Link_Model_Based']
    angles = np.stack([
        np.column_stack([sign * joint_data[f'{side}_{joint}_angle'][:, 0]
                         for joint, sign in [('hip', 1), ('kne', -1), ('ank', 1)]])
        for side in ('l', 'r')
    ], axis=1)
    forces = canonical_xyz(np.stack([raw['Force']['force1'], raw['Force']['force2']], axis=1))
    left_hip = raw['Landmark']['HHL']
    right_hip = raw['Landmark']['HHR']
    pelvis = canonical_xyz((left_hip + right_hip) / 2)
    if angles.shape != (len(angle_t), 2, 3) or forces.shape != (len(force_t), 2, 3):
        raise ValueError(f'Число отсчётов расходится с метками авторов для {subject}:{number}')
    if pelvis.shape != (len(angle_t), 3):
        raise ValueError(f'Не совпали отсчёты центров тазобедренных суставов для {subject}:{number}')
    # Cross-check the lab axes using the geometry of the measured markers.
    markers = raw['TargetData']
    segments = raw['Kinetic_Kinematic']
    individual_landmarks = []
    for side, hip, shank in [('l', left_hip, 'lSk'), ('r', right_hip, 'rSh')]:
        heel = markers[f'{side.upper()}CAL_pos_proc'][:, :3]
        forefoot = markers[f'{side.upper()}5TH_pos_proc'][:, :3]
        foot = forefoot - heel
        if not np.nanmedian(canonical_xyz(foot)[:, 0]) > 0.05:
            raise ValueError(f'Маркер носка не подтверждает направление вперёд для {subject}:{number}')
        individual_landmarks.append(np.stack([
            hip, segments[f'{side}ThDistEndPos'], segments[f'{shank}DistEndPos'],
            segments[f'{side}FtDistEndPos'], heel, forefoot,
        ], axis=1))
    if not np.nanmedian(canonical_xyz(left_hip - right_hip)[:, 1]) > 0.05:
        raise ValueError(f'Центры суставов не подтверждают ось влево для {subject}:{number}')
    landmarks = canonical_xyz(np.stack(individual_landmarks, axis=1)) - pelvis[:, None, None, :]
    return Trial(subject, number, speed, angle_t, force_t, angles, forces, pelvis, landmarks)


def phase_windows(vertical, time, cfg):
    """Return visible-leg phase anchors and stance fraction for full strides."""
    threshold = cfg['contact_threshold_n']
    above = vertical >= threshold
    switches = np.flatnonzero(above[1:] != above[:-1]) + 1
    bounds = np.r_[0, switches, len(above)]
    strikes = []
    for i, index in enumerate(bounds[1:-1], 1):
        if not above[index]:
            continue
        swing_s = time[index] - time[bounds[i - 1]]
        support_s = time[bounds[i + 1] - 1] - time[index]
        if swing_s >= cfg['min_swing_s'] and support_s >= cfg['min_contact_s']:
            lower, upper = vertical[index - 1:index + 1]
            fraction = (threshold - lower) / (upper - lower)
            strikes.append(time[index - 1] + fraction * (time[index] - time[index - 1]))
    minimum, maximum = cfg['cycle_duration_range_s']
    min_stance, max_stance = cfg['visible_contact_fraction_range']
    for first, last in zip(strikes, strikes[1:]):
        duration = last - first
        selection = (time >= first) & (time < last)
        stance = float(above[selection].mean())
        if minimum <= duration <= maximum and min_stance <= stance <= max_stance:
            yield first, last


def interpolate(time, values, requested):
    flattened = values.reshape(len(time), -1)
    samples = np.stack([np.interp(requested, time, column) for column in flattened.T], axis=1)
    return samples.reshape(len(requested), *values.shape[1:])


def extract_cycles(trial, side, cfg):
    visible_force = trial.force[:, side, 2]
    if not np.isfinite(visible_force).all():
        raise ValueError(f'Неконечные значения вертикальной силы {trial.subject}:{trial.trial}, {SIDES[side]}')
    phase = np.arange(cfg['phase_samples']) / cfg['phase_samples']
    pelvis_velocity = np.gradient(trial.pelvis, 1 / cfg['angle_rate_hz'], axis=0, edge_order=2)
    for start, finish in phase_windows(visible_force, trial.force_t, cfg):
        grid = start + (finish - start) * phase
        if grid[0] < trial.angle_t[0] or grid[-1] > trial.angle_t[-1]:
            continue
        angles = interpolate(trial.angle_t, trial.angles, grid)
        if not np.isfinite(angles).all():
            continue
        force = interpolate(trial.force_t, trial.force, grid)
        pelvis = interpolate(trial.angle_t, trial.pelvis, grid)
        velocity = interpolate(trial.angle_t, pelvis_velocity, grid)
        landmarks = interpolate(trial.angle_t, trial.landmarks, grid)
        contact = force[..., 2] >= cfg['contact_threshold_n'] - 1e-8
        yield Cycle(trial.subject, trial.trial, trial.speed_mps, side, start, finish - start,
                    angles, contact, force, pelvis, velocity, landmarks)


def load_cycles(directory, cfg):
    paths = checked_inputs(directory)
    events = loadmat(directory / SOURCE['alignment_file']['name'], simplify_cells=True)
    cycles = []
    trial_count = Counter()
    direction_count = Counter()
    synchronized_offsets = []
    first_left_force = []
    last_right_force = []
    for subject, path in enumerate(paths, 1):
        trials = loadmat(path, variable_names=['data'], simplify_cells=True)['data']
        for number, speed in cfg['analysis_trial_speed_mps'].items():
            if f'{subject}:{number}' in cfg['excluded_trials']:
                continue
            number = int(number)
            start = int(events['hsl_grf'][subject - 1, number - 1])
            end = int(events['hsr_grf'][subject - 1, number - 1])
            trial = read_trial(trials[number - 1], subject, number, speed, start, end, cfg)
            first_left_force.append(float(trial.force[0, 0, 2]))
            last_right_force.append(float(trial.force[-1, 1, 2]))
            synchronized_offsets.append(float(trial.angle_t[0]))
            trial_count[speed] += 1
            for side, name in enumerate(SIDES):
                extracted = list(extract_cycles(trial, side, cfg))
                direction_count[name] += len(extracted)
                cycles.extend(extracted)
    if len({c.subject for c in cycles}) != len(paths):
        raise ValueError('После проверки циклы должны оставаться у каждого участника')
    opposite_contacts = {}
    for side, name in enumerate(SIDES):
        phases = []
        for cycle in cycles:
            if cycle.side != side:
                continue
            contact = cycle.contact[:, 1 - side]
            rising = np.flatnonzero(contact[1:] & ~contact[:-1]) + 1
            if len(rising) == 1:
                phases.append(rising[0] / len(contact))
        opposite_contacts[name] = {
            'cycles_with_one_opposite_contact_onset': len(phases),
            'opposite_onset_phase_mean': float(np.mean(phases)) if phases else None,
            'opposite_onset_phase_sd': float(np.std(phases, ddof=1)) if len(phases) > 1 else None,
        }
    diagnostics = {
        'synchronized_trials': sum(trial_count.values()),
        'trials_by_speed_mps': dict(trial_count),
        'cycles_by_observed_side': dict(direction_count),
        'video_first_sample_offset_ms_range': [1000 * min(synchronized_offsets), 1000 * max(synchronized_offsets)],
        'mean_first_left_grf_n': float(np.mean(first_left_force)),
        'mean_last_right_grf_n': float(np.mean(last_right_force)),
        'clock_source': 'Only force under the observed leg; both legs sampled on that physical time grid.',
        'opposite_contact_diagnostic_only': opposite_contacts,
    }
    return cycles, diagnostics

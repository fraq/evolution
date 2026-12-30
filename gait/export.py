"""Build aggregate files without individual trajectories or measured attributes."""

from collections import defaultdict

import numpy as np

from data import AXES, JOINTS, LANDMARKS, SIDES
from download import SOURCE


def distribution(values, precision=5):
    array = np.asarray(values)
    return {'mean': np.round(array.mean(axis=0), precision).tolist(),
            'sd': np.round(array.std(axis=0, ddof=1), precision).tolist()}


def angles_by_side(values):
    return {side: values[:, i].tolist() for i, side in enumerate(SIDES)}


def build_exports(cycles, cfg):
    speed = cfg['example_speed_mps']
    by_subject = defaultdict(list)
    for cycle in cycles:
        if cycle.side == 1 and cycle.speed_mps == speed:
            by_subject[cycle.subject].append(cycle)
    if len(by_subject) < 3:
        raise ValueError('Недостаточно участников для агрегированного примера')

    angles, contacts, duration, cadence = [], [], [], []
    force, position, velocity, landmarks = [], [], [], []
    for person in by_subject.values():
        durations = np.array([cycle.duration_s for cycle in person])
        angles.append(np.mean([cycle.angles for cycle in person], axis=0))
        contacts.append(np.mean([cycle.contact for cycle in person], axis=0))
        duration.append(np.mean(durations))
        cadence.append(np.mean(120 / durations))
        person_force = np.array([cycle.force for cycle in person])
        # Time-average of the sum of vertical belt forces estimates static weight.
        reference = np.average(person_force[..., 2].sum(axis=2).mean(axis=1), weights=durations)
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError('Некорректная вертикальная сила для нормировки')
        force.append(person_force.mean(axis=0) / reference)
        position.append(np.mean([cycle.pelvis - cycle.pelvis[0] for cycle in person], axis=0))
        velocity.append(np.mean([cycle.pelvis_velocity for cycle in person], axis=0))
        landmarks.append(np.mean([cycle.landmarks for cycle in person], axis=0))

    provenance = {
        'title': SOURCE['title'], 'authors': SOURCE['authors'],
        'dataset': 'https://doi.org/' + SOURCE['doi'],
        'paper': 'https://doi.org/' + SOURCE['paper_doi'],
        'license': SOURCE['license']['url'],
        'changes': 'Synchronized, resampled, converted to documented signs, and aggregated across participants.',
    }
    phase = (np.arange(cfg['phase_samples']) / cfg['phase_samples']).round(5).tolist()
    common = {
        'schema_version': 1, 'source': provenance, 'sample_size': len(by_subject),
        'cycles': sum(map(len, by_subject.values())), 'speed_mps': speed,
        'phase_reference': 'right_heel_strike_to_next_right_heel_strike',
        'phase': phase, 'cycle_duration_s': distribution(duration),
        'cadence_steps_per_min': distribution(cadence),
    }
    angle_stats = distribution(angles)
    example = {
        **common, 'joint_order': list(JOINTS), 'units': 'degrees',
        'angle_mean_deg': angles_by_side(np.asarray(angle_stats['mean'])),
        'angle_sd_deg': angles_by_side(np.asarray(angle_stats['sd'])),
        'contact_fraction': angles_by_side(np.round(np.mean(contacts, axis=0), 5)),
        'contact_threshold_n': cfg['contact_threshold_n'],
    }
    force_stats = distribution(force)
    landmark_stats = distribution(landmarks)
    landmark_mean = np.asarray(landmark_stats['mean'])
    landmark_sd = np.asarray(landmark_stats['sd'])
    mechanics = {
        **common, 'axis_order': list(AXES),
        'force_normalization': 'Per-person time-average of summed vertical belt force over selected complete right cycles, as a proxy for body weight.',
        'grf_mean_bw': angles_by_side(np.asarray(force_stats['mean'])),
        'grf_sd_bw': angles_by_side(np.asarray(force_stats['sd'])),
        'pelvis_reference': 'Midpoint of left and right hip joint centers (model-derived landmarks). Position is relative to the midpoint at phase zero in each cycle.',
        'pelvis_displacement_m': distribution(position),
        'pelvis_velocity_mps': distribution(velocity),
        'landmark_reference': 'Origin is the current midpoint of HHL/HHR. Visual3D modeled knee, ankle and distal foot, plus filtered optical heel and fifth metatarsal markers.',
        'landmark_position_m': {
            side: {landmark: {'mean': landmark_mean[:, i, j].tolist(), 'sd': landmark_sd[:, i, j].tolist()}
                   for j, landmark in enumerate(LANDMARKS)}
            for i, side in enumerate(SIDES)
        },
    }
    return example, mechanics

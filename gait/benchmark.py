"""Fit and evaluate gait models and export aggregate examples."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import torch

from data import JOINTS, SIDES, load_cycles
from download import DEFAULT_DATA, DIRECTORY, SOURCE
from export import build_exports
from models import leave_one_person_out, train


def angular_dataset(cycles):
    observations = np.stack([cycle.angles[:, cycle.side] for cycle in cycles])
    labels = np.stack([cycle.angles[:, 1 - cycle.side] for cycle in cycles])
    sides = np.array([cycle.side for cycle in cycles])
    subjects = np.array([cycle.subject for cycle in cycles])
    speeds = np.array([cycle.speed_mps for cycle in cycles])
    return observations, labels, sides, subjects, speeds


def matched_unpaired_input(x, sides, speeds, train_mask, test_mask, rng):
    donors = []
    for side, speed in zip(sides[test_mask], speeds[test_mask]):
        pool = np.flatnonzero(train_mask & (sides == side) & (speeds == speed))
        if not len(pool):
            raise ValueError('Нет контрольного входа с той же опорной ногой и скоростью')
        donors.append(rng.choice(pool))
    return x[donors]


def comparison(predictions, labels, sides):
    residual = predictions - labels
    absolute = np.abs(residual)
    result = np.stack([absolute[sides == side].mean(axis=(0, 1)) for side in (0, 1)])
    return {
        'mae_deg': float(result.mean()),
        'rmse_deg': float(np.sqrt(np.mean([np.mean(residual[sides == side] ** 2) for side in (0, 1)]))),
        'mae_by_joint_deg': result.mean(axis=0).tolist(),
        'mae_by_observed_side_deg': result.mean(axis=1).tolist(),
    }


def summary(measures):
    return {key: np.mean([measure[key] for measure in measures], axis=0).tolist()
            for key in measures[0]}


def benchmark(cycles, cfg):
    x, y, side, subject, speed = angular_dataset(cycles)
    primary, phase_audit, mismatch_audit = (defaultdict(list) for _ in range(3))
    rng = np.random.default_rng(cfg['seed'])
    shift = round(x.shape[1] * cfg['phase_shift_audit_fraction'])
    for fold, (train_mask, test_mask) in enumerate(leave_one_person_out(subject), 1):
        print(f'Проверка участника {fold}/{len(np.unique(subject))}', flush=True)
        fitted = train(x[train_mask], y[train_mask], side[train_mask], subject[train_mask], cfg)
        test_side = side[test_mask]
        observed, hidden = x[test_mask], y[test_mask]
        predictions = fitted.predict(observed, test_side)
        shifted = fitted.predict(np.roll(observed, shift, axis=1), test_side)
        shuffled = matched_unpaired_input(x, side, speed, train_mask, test_mask, rng)
        mismatch = fitted.predict(shuffled, test_side)
        for model in predictions:
            primary[model].append(comparison(predictions[model], hidden, test_side))
            phase_audit[model].append(comparison(shifted[model], np.roll(hidden, shift, axis=1), test_side))
            mismatch_audit[model].append(comparison(mismatch[model], hidden, test_side))

    bootstrap_indices = rng.integers(0, len(primary['mean_cycle']),
                                     (cfg['bootstrap_repetitions'], len(primary['mean_cycle'])))
    pairs = [('temporal_ridge', 'mean_cycle'), ('temporal_ridge', 'half_cycle_mirror'),
             ('temporal_transformer', 'mean_cycle'), ('temporal_transformer', 'half_cycle_mirror'),
             ('temporal_transformer', 'temporal_ridge')]
    differences = {}
    for model, reference in pairs:
        left = np.array([measure['mae_deg'] for measure in primary[model]])
        right = np.array([measure['mae_deg'] for measure in primary[reference]])
        delta = left - right
        means = delta[bootstrap_indices].mean(axis=1)
        differences[f'{model}_minus_{reference}'] = {
            'mean_deg': float(delta.mean()),
            'participant_bootstrap_95pct_deg': np.quantile(means, [0.025, 0.975]).tolist(),
            'participants_improved': int(np.count_nonzero(delta < 0)),
        }
    return {
        'participants': int(len(np.unique(subject))), 'evaluated_cycles': int(len(cycles)),
        'split': 'leave-one-person-out; all trials, strides, and both directions held together',
        'joint_order': list(JOINTS), 'observed_side_order': list(SIDES),
        'scores': {model: summary(values) for model, values in primary.items()},
        'paired_mae_differences': differences,
        'matched_unpaired_observer_audit': {model: summary(values) for model, values in mismatch_audit.items()},
        'phase_perturbation_audit': {
            'shift_fraction': shift / x.shape[1],
            'scores': {model: summary(values) for model, values in phase_audit.items()},
        },
    }


def write_json(path, content):
    output = path.with_suffix('.tmp')
    output.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    output.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--config', type=Path, default=DIRECTORY / 'config.json')
    parser.add_argument('--output', type=Path, default=DIRECTORY)
    parser.add_argument('--examples-only', action='store_true')
    arguments = parser.parse_args()
    cfg = json.loads(arguments.config.read_text(encoding='utf-8'))
    arguments.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    cycles, diagnostics = load_cycles(arguments.data, cfg)
    example, mechanics = build_exports(cycles, cfg)
    write_json(arguments.output / 'example.json', example)
    write_json(arguments.output / 'mechanics.json', mechanics)
    if not arguments.examples_only:
        metrics = {
            'source_doi': SOURCE['doi'], 'license': SOURCE['license']['url'],
            'versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'torch': torch.__version__},
            'configuration': cfg, 'data_checks': diagnostics, **benchmark(cycles, cfg),
        }
        write_json(arguments.output / 'metrics.json', metrics)


if __name__ == '__main__':
    main()

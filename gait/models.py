"""Subject-weighted baseline models and a small temporal transformer."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def subject_weights(subjects, sides):
    weights = np.zeros(len(subjects))
    for subject in np.unique(subjects):
        person = subjects == subject
        directions = np.unique(sides[person])
        for side in directions:
            count = person & (sides == side)
            weights[count] = 1 / (len(directions) * count.sum())
    return weights / weights.sum()


def leave_one_person_out(subjects):
    for person in np.unique(subjects):
        test = subjects == person
        yield ~test, test


def mirror(observed):
    if observed.shape[1] % 2:
        raise ValueError('Полупериодная зеркальность требует чётное число отсчётов')
    return np.roll(observed, observed.shape[1] // 2, axis=1)


@dataclass(frozen=True)
class Templates:
    visible: np.ndarray
    hidden: np.ndarray
    visible_scale: np.ndarray
    hidden_scale: np.ndarray

    @classmethod
    def estimate(cls, x, y, sides, weights):
        templates = []
        for angles in (x, y):
            curves = np.stack([np.average(angles[sides == side], axis=0, weights=weights[sides == side])
                               for side in (0, 1)])
            quadratic = np.mean((angles - curves[sides]) ** 2, axis=1)
            scale = np.maximum(0.5, np.sqrt(np.average(quadratic, axis=0, weights=weights)))
            templates.append((curves, scale))
        return cls(templates[0][0], templates[1][0], templates[0][1], templates[1][1])

    def inputs(self, observed, sides):
        return (observed - self.visible[sides]) / self.visible_scale

    def labels(self, hidden, sides):
        return (hidden - self.hidden[sides]) / self.hidden_scale

    def angles(self, residuals, sides):
        return self.hidden[sides] + residuals * self.hidden_scale


def temporal_features(sequence):
    samples = sequence.shape[1]
    local = [round(samples * fraction) for fraction in (-0.12, -0.06, 0, 0.06, 0.12)]
    lags = local + [samples // 2 + lag for lag in local]
    return np.concatenate([np.roll(sequence, lag, axis=1) for lag in lags], axis=2)


class TemporalTransformer(nn.Module):
    def __init__(self, phases, cfg):
        super().__init__()
        patch = cfg['patch_size']
        width = cfg['layer_width']
        if phases % patch:
            raise ValueError('Размер блока должен делить количество отсчётов в цикле')
        self.patch_width = patch * 3
        self.input = nn.Linear(self.patch_width, width)
        self.position = nn.Parameter(torch.zeros(1, phases // patch, width))
        nn.init.normal_(self.position, std=0.02)
        self.attention = nn.TransformerEncoderLayer(
            width, cfg['attention_heads'], dim_feedforward=width * 2,
            dropout=cfg['dropout'], batch_first=True, norm_first=True, activation='gelu',
        )
        self.output = nn.Linear(width, self.patch_width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, sequence):
        sections = sequence.reshape(len(sequence), -1, self.patch_width)
        tokens = self.input(sections) + self.position
        return self.output(self.attention(tokens)).reshape_as(sequence)


def train_transformer(x, y, weights, cfg):
    rng = np.random.default_rng(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    model = TemporalTransformer(x.shape[1], cfg)
    observed = torch.tensor(x, dtype=torch.float32)
    expected = torch.tensor(y, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['neural_learning_rate'],
                                  weight_decay=cfg['neural_weight_decay'])
    model.train()
    for _ in range(cfg['neural_updates']):
        chosen = rng.choice(len(x), size=cfg['neural_batch_size'], p=weights)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(observed[chosen]), expected[chosen])
        loss.backward()
        optimizer.step()
    return model.eval()


@dataclass(frozen=True)
class Predictors:
    templates: Templates
    ridge: np.ndarray
    transformer: TemporalTransformer

    def predict(self, observed, sides):
        x = self.templates.inputs(observed, sides)
        with torch.inference_mode():
            residual = self.transformer(torch.tensor(x, dtype=torch.float32)).numpy()
        return {
            'mean_cycle': self.templates.hidden[sides],
            'half_cycle_mirror': mirror(observed),
            'temporal_ridge': self.templates.angles(temporal_features(x) @ self.ridge, sides),
            'temporal_transformer': self.templates.angles(residual, sides),
        }


def train(x, y, sides, subjects, cfg):
    weights = subject_weights(subjects, sides)
    templates = Templates.estimate(x, y, sides, weights)
    features = templates.inputs(x, sides)
    target = templates.labels(y, sides)
    taps = temporal_features(features)
    scale = np.sqrt(weights / taps.shape[1])[:, None, None]
    design = (taps * scale).reshape(-1, taps.shape[-1])
    response = (target * scale).reshape(-1, target.shape[-1])
    ridge = np.linalg.solve(design.T @ design + cfg['ridge_l2'] * np.eye(design.shape[1]), design.T @ response)
    transformer = train_transformer(features, target, weights, cfg)
    return Predictors(templates, ridge, transformer)

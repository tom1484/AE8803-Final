"""Simulated occupancy sensors.

Each sensor turns a ground-truth occupancy grid into a probabilistic map Q,
where q_i is the planner's belief that cell i is occupied. Planners only ever
see Q; the ground truth is kept for evaluation.

Conventions: ``truth`` is a boolean (H, W) array with True = occupied, as in
the evaluation code (the dataset itself uses 1 = free). Start and goal are
modelled as known free, so their q is set to 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

Cell = Tuple[int, int]


def bayes_posterior(observed_occupied: np.ndarray, eta, prior: float) -> np.ndarray:
    """P(occupied | one binary reading) for each cell.

    Args:
        observed_occupied: boolean reading, True where the sensor reported occupied.
        eta: probability that a reading is flipped; a scalar or a per-cell array.
        prior: prior probability that a cell is occupied.
    """
    eta = np.asarray(eta, dtype=float)
    p_occupied = np.where(observed_occupied, 1 - eta, eta) * prior
    p_free = np.where(observed_occupied, eta, 1 - eta) * (1 - prior)
    return p_occupied / (p_occupied + p_free)


@dataclass
class SensorReading:
    q: np.ndarray  # P(occupied) per cell, start and goal set to 0
    observed: np.ndarray  # True where some viewpoint saw the cell
    observed_occupied: np.ndarray  # raw reading; False where unobserved
    eta: np.ndarray  # per-cell flip rate; NaN where unobserved
    viewpoints: List[Cell]


def uniform_flip_sensor(
    truth: np.ndarray,
    start: Cell,
    goal: Cell,
    rng: np.random.Generator,
    noise: float,
    prior: float = 0.25,
) -> SensorReading:
    """The original sensor from report Section V.A.

    Every cell is observed and every reading is flipped at the same rate, so
    q takes only two values per map. Draws exactly one ``rng.random(shape)``,
    which reproduces the notebook's noise realisations.
    """
    observed_occupied = truth ^ (rng.random(truth.shape) < noise)
    q = bayes_posterior(observed_occupied, noise, prior)
    q[start] = q[goal] = 0.0
    return SensorReading(
        q=q,
        observed=np.ones_like(truth, dtype=bool),
        observed_occupied=observed_occupied,
        eta=np.full(truth.shape, noise),
        viewpoints=[],
    )


@dataclass(frozen=True)
class RangeSensorConfig:
    """A range-limited sensor whose noise grows with distance.

    The robot has scanned from ``n_viewpoints`` places: its start cell plus
    ``n_viewpoints - 1`` random free cells. A cell at distance d from the
    nearest viewpoint is observed if d <= max_range, with flip rate
    eta(d) = eta_near + (eta_far - eta_near) * min(d / noise_range, 1).
    ``noise_range`` defaults to ``max_range``; set ``max_range=inf`` for a
    sensor that sees every cell but still gets noisier with distance.
    Unobserved cells keep the prior.
    """

    n_viewpoints: int = 3
    max_range: float = 12.0
    eta_near: float = 0.02
    eta_far: float = 0.20
    prior: float = 0.107  # wall fraction of the training mazes
    noise_range: Optional[float] = None


def range_limited_sensor(
    truth: np.ndarray,
    start: Cell,
    goal: Cell,
    rng: np.random.Generator,
    config: RangeSensorConfig,
) -> SensorReading:
    height, width = truth.shape
    start = (int(start[0]), int(start[1]))

    candidates = [
        (int(r), int(c)) for r, c in np.argwhere(~truth) if (r, c) != start
    ]
    picks = rng.choice(len(candidates), config.n_viewpoints - 1, replace=False)
    viewpoints = [start] + [candidates[i] for i in picks]

    rows, cols = np.mgrid[:height, :width]
    dist = np.min([np.hypot(rows - r, cols - c) for r, c in viewpoints], axis=0)
    observed = dist <= config.max_range

    noise_range = config.noise_range if config.noise_range is not None else config.max_range
    eta = config.eta_near + (config.eta_far - config.eta_near) * np.minimum(
        dist / noise_range, 1.0
    )
    flips = rng.random(truth.shape) < eta
    observed_occupied = (truth ^ flips) & observed

    q = np.where(
        observed,
        bayes_posterior(observed_occupied, np.where(observed, eta, 0.5), config.prior),
        config.prior,
    )
    q[start] = q[goal] = 0.0
    return SensorReading(
        q=q,
        observed=observed,
        observed_occupied=observed_occupied,
        eta=np.where(observed, eta, np.nan),
        viewpoints=viewpoints,
    )

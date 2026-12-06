"""Simulated occupancy sensors.

Each sensor turns a ground-truth maze into a probabilistic map Q, where q_i is
the planner's belief that cell i is a wall. Planners only ever see Q; the
ground truth is kept for evaluation.

Conventions: ``truth`` is a boolean (H, W) array with True = wall (the dataset
itself uses 1 = free). Start and goal are known free, so their q is set to 0.

Every sensor has ``read(truth, start, goal, rng) -> SensorReading`` and a
``stream`` name: sensors with the same stream share one random generator per
data split (see ``data.load_split``), which keeps their maps identical to the
notebooks they were first run in.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import ClassVar, Dict, List, Optional, Tuple

import numpy as np

Cell = Tuple[int, int]


def bayes_posterior(observed_occupied: np.ndarray, eta, prior: float) -> np.ndarray:
    """P(wall | one binary reading) for each cell.

    Args:
        observed_occupied: boolean reading, True where the sensor reported a wall.
        eta: probability that a reading is flipped; a scalar or a per-cell array.
        prior: prior probability that a cell is a wall.
    """
    eta = np.asarray(eta, dtype=float)
    p_wall = np.where(observed_occupied, 1 - eta, eta) * prior
    p_free = np.where(observed_occupied, eta, 1 - eta) * (1 - prior)
    return p_wall / (p_wall + p_free)


@dataclass
class SensorReading:
    q: np.ndarray  # per-cell P(wall) from this cell's own readings; start and goal set to 0
    observed: np.ndarray  # True where the robot saw the cell
    observed_occupied: np.ndarray  # the reading (majority vote if read several times); False where unseen
    eta: np.ndarray  # flip rate of each reading; NaN where unseen
    viewpoints: List[Cell]
    looks: Optional[np.ndarray] = None  # times each cell was read (MultiLookSensor only)


@dataclass(frozen=True)
class UniformSensor:
    """The report's sensor (Section V.A): every cell is read once, with one flip rate.

    q takes only two values per map. Draws exactly one ``rng.random(shape)``,
    which reproduces the maps of the report's notebook.
    """

    noise: float
    prior: float = 0.25
    stream: ClassVar[Optional[str]] = "uniform"

    def read(self, truth, start, goal, rng) -> SensorReading:
        observed_occupied = truth ^ (rng.random(truth.shape) < self.noise)
        q = bayes_posterior(observed_occupied, self.noise, self.prior)
        q[start] = q[goal] = 0.0
        return SensorReading(
            q=q,
            observed=np.ones_like(truth, dtype=bool),
            observed_occupied=observed_occupied,
            eta=np.full(truth.shape, self.noise),
            viewpoints=[],
        )


@dataclass(frozen=True)
class MultiLookSensor:
    """Every cell is read 1..max_looks times (uniformly at random); each reading
    is wrong with probability ``noise``; q is Bayes' rule over all of a cell's
    readings. Cells read more often get more confident q values.

    This is the "v2" sensor of the first Risk-Aware Neural A* training run
    (``risk_aware/train.py`` defaults to it). It uses only ``rng.random``, so the
    maps are identical on any NumPy version. ``observed_occupied`` is the
    majority vote (a tie counts as free).
    """

    noise: float
    prior: float
    max_looks: int = 5
    stream: ClassVar[Optional[str]] = "multi-look"

    def read(self, truth, start, goal, rng) -> SensorReading:
        looks = 1 + (rng.random(truth.shape) * self.max_looks).astype(int)
        wrong = rng.random((self.max_looks, *truth.shape)) < self.noise
        counted = np.arange(self.max_looks)[:, None, None] < looks
        votes = (counted & (wrong ^ truth)).sum(axis=0)  # readings that said "wall"
        log_odds = np.log(self.prior / (1 - self.prior)) + (2 * votes - looks) * np.log(
            (1 - self.noise) / self.noise
        )
        q = 1 / (1 + np.exp(-log_odds))
        q[start] = q[goal] = 0.0
        return SensorReading(
            q=q,
            observed=np.ones_like(truth, dtype=bool),
            observed_occupied=2 * votes > looks,
            eta=np.full(truth.shape, self.noise),
            viewpoints=[],
            looks=looks,
        )


@dataclass(frozen=True)
class RangeSensor:
    """Noise grows with distance, and cells farther than ``max_range`` are never seen.

    The robot has scanned from ``n_viewpoints`` places: its start cell plus
    ``n_viewpoints - 1`` random free cells. A cell at distance d from the
    nearest viewpoint is read once, with flip rate
    eta(d) = eta_near + (eta_far - eta_near) * min(d / noise_range, 1).
    ``noise_range`` defaults to ``max_range``; ``max_range=inf`` gives a sensor
    that sees every cell but still gets noisier with distance. Unseen cells
    keep the prior.
    """

    max_range: float = 12.0
    prior: float = 0.107
    noise_range: Optional[float] = None
    n_viewpoints: int = 3
    eta_near: float = 0.02
    eta_far: float = 0.20
    stream: ClassVar[Optional[str]] = None  # one generator per sensor name

    def read(self, truth, start, goal, rng) -> SensorReading:
        height, width = truth.shape
        start = (int(start[0]), int(start[1]))
        candidates = [(int(r), int(c)) for r, c in np.argwhere(~truth) if (r, c) != start]
        picks = rng.choice(len(candidates), self.n_viewpoints - 1, replace=False)
        viewpoints = [start] + [candidates[i] for i in picks]

        rows, cols = np.mgrid[:height, :width]
        dist = np.min([np.hypot(rows - r, cols - c) for r, c in viewpoints], axis=0)
        observed = dist <= self.max_range
        noise_range = self.noise_range if self.noise_range is not None else self.max_range
        eta = self.eta_near + (self.eta_far - self.eta_near) * np.minimum(dist / noise_range, 1.0)
        observed_occupied = (truth ^ (rng.random(truth.shape) < eta)) & observed

        q = np.where(
            observed,
            bayes_posterior(observed_occupied, np.where(observed, eta, 0.5), self.prior),
            self.prior,
        )
        q[start] = q[goal] = 0.0
        return SensorReading(
            q=q,
            observed=observed,
            observed_occupied=observed_occupied,
            eta=np.where(observed, eta, np.nan),
            viewpoints=viewpoints,
        )


def build_sensors(prior: float) -> Dict[str, object]:
    """Every named sensor used in the experiments. ``prior`` is the training wall fraction."""
    return {
        # The report (Section V.A)
        "uniform 5%": UniformSensor(0.05),
        "uniform 15%": UniformSensor(0.15),
        # The "v2" sensor of the first Risk-Aware Neural A* training run
        "multi-look 5%": MultiLookSensor(0.05, prior),
        "multi-look 15%": MultiLookSensor(0.15, prior),
        # Distance-based sensors
        "full view": RangeSensor(max_range=inf, noise_range=12.0, prior=prior),
        "R=12": RangeSensor(max_range=12.0, prior=prior),
        "R=8": RangeSensor(max_range=8.0, prior=prior),
    }


SENSOR_GROUPS = {
    "uniform": ("uniform 5%", "uniform 15%"),
    "multi-look": ("multi-look 5%", "multi-look 15%"),
    "range": ("full view", "R=12", "R=8"),
}


def select_sensors(prior: float, names) -> Dict[str, object]:
    """Named sensors in the given order; group names (see SENSOR_GROUPS) expand to their members."""
    available = build_sensors(prior)
    chosen: Dict[str, object] = {}
    for name in names:
        for member in SENSOR_GROUPS.get(name, (name,)):
            if member not in available:
                raise KeyError(f"unknown sensor {member!r}; choose from {list(available)} or {list(SENSOR_GROUPS)}")
            chosen[member] = available[member]
    return chosen

"""Mazes, sensor readings and fixed seeds for the train / validation / test splits.

Every split is read with fixed seeds, so the same call always gives the same
mazes, start cells and sensor noise:

    train   800 mazes, seed 41  (fits the neighbour estimate)
    valid   100 mazes, seed 42  (tunes tau / lambda, picks checkpoints)
    test    100 mazes, seed 43  (evaluated once)
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from neural_astar.utils.data import create_dataloader

from .estimators import NeighbourEstimate
from .sensors import SensorReading

SEEDS = {"train": 41, "valid": 42, "test": 43}
SPLIT_SIZES = {"train": 800, "valid": 100, "test": 100}
ESTIMATORS = ("per-cell", "neighbours")


def find_repo(start: Optional[Path] = None) -> Path:
    """The repository root: the first parent folder that holds planning-datasets/data,
    searched from ``start`` (default: the working directory), then from this file."""
    for here in (Path(start or Path.cwd()).resolve(), Path(__file__).resolve()):
        for folder in (here, *here.parents):
            if (folder / "planning-datasets" / "data").is_dir():
                return folder
    raise FileNotFoundError("no planning-datasets/data found; pass the dataset path explicitly")


def dataset_file(repo: Path) -> Path:
    return Path(repo) / "planning-datasets" / "data" / "mpd" / "mazes_032_moore_c8.npz"


def wall_fraction(npz_path: Path) -> float:
    """Share of wall cells in the training split (never the test split)."""
    with np.load(npz_path) as data:
        return float((data["arr_0"] == 0).mean())


def one_hot(cell: Tuple[int, int], shape) -> np.ndarray:
    grid = np.zeros(shape, dtype=np.float32)
    grid[cell] = 1.0
    return grid


@dataclass
class Instance:
    """One maze as read by one sensor."""

    map_index: int
    sensor: str
    truth: np.ndarray  # True = wall. Only the evaluator looks at this.
    start: tuple
    goal: tuple
    start_map: torch.Tensor  # (1, H, W) one-hot
    goal_map: torch.Tensor
    reading: SensorReading
    q: Dict[str, np.ndarray] = field(default_factory=dict)  # estimator name -> P(wall) map


def _generators(seed: int, sensors: dict) -> dict:
    """Sensors with the same ``stream`` share one generator, in the order given;
    every other sensor gets its own, so adding a sensor changes no other map."""
    shared: dict = {}
    generators = {}
    for name, sensor in sensors.items():
        if sensor.stream is None:
            generators[name] = np.random.default_rng([seed, zlib.crc32(name.encode())])
        else:
            generators[name] = shared.setdefault(sensor.stream, np.random.default_rng(seed))
    return generators


def read_mazes(maps, starts, goals, sensors: dict, generators: dict, limit=None) -> List[Instance]:
    """Read every maze with every sensor (maze-major order)."""
    instances = []
    for i in range(min(len(maps), limit or len(maps))):
        truth = maps[i, 0].numpy() == 0  # the dataset uses 1 for free
        start = tuple(int(x) for x in np.argwhere(starts[i, 0].numpy() == 1)[0])
        goal = tuple(int(x) for x in np.argwhere(goals[i, 0].numpy() == 1)[0])
        for name, sensor in sensors.items():
            reading = sensor.read(truth, start, goal, generators[name])
            instances.append(Instance(i, name, truth, start, goal, starts[i], goals[i], reading))
    return instances


def load_split(npz_path: Path, split: str, sensors: dict, limit: Optional[int] = None) -> List[Instance]:
    """Every maze of a split read by every sensor, with the split's fixed seed."""
    seed = SEEDS[split]
    np.random.seed(seed)  # the dataset draws start cells with np.random
    torch.manual_seed(seed)
    maps, starts, goals, _ = next(
        iter(create_dataloader(str(npz_path), split, SPLIT_SIZES[split], shuffle=False))
    )
    return read_mazes(maps, starts, goals, sensors, _generators(seed, sensors), limit)


def fit_neighbour_estimates(
    npz_path: Path, sensors: dict, prior: float, limit: Optional[int] = None
) -> Dict[str, NeighbourEstimate]:
    """One neighbour estimate per sensor, counted on the training split."""
    train = load_split(npz_path, "train", sensors, limit)
    return {
        name: NeighbourEstimate(prior).fit(
            [i.reading for i in train if i.sensor == name],
            [i.truth for i in train if i.sensor == name],
        )
        for name in sensors
    }


def attach_estimates(instances: List[Instance], neighbour_estimates: Optional[dict] = None) -> None:
    """Fill ``inst.q`` with the per-cell estimate and, if given, the neighbour estimate."""
    for inst in instances:
        inst.q["per-cell"] = inst.reading.q
        if neighbour_estimates and inst.sensor in neighbour_estimates:
            inst.q["neighbours"] = neighbour_estimates[inst.sensor].predict(
                inst.reading, inst.start, inst.goal
            )

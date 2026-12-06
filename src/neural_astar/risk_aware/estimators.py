"""Occupancy estimate that also uses neighbouring readings.

The per-cell Bayes rule computes P(M_i | Z_i) from cell i's own reading, so a
wall misread as free looks exactly like a free cell. In mazes, walls are
lines, so a free reading in the middle of a line of wall readings is
suspicious. This estimator approximates P(M_i | Z) with

    P(wall | own reading, flip-rate bin, # of 8 neighbours read as wall)

counted on training mazes (one table per sensor). The map border counts as
wall. Unseen cells form their own reading state.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

from .sensors import SensorReading

ETA_EDGES = (0.08, 0.14)  # flip-rate bins for seen cells: <8%, 8-14%, >=14%
N_ETA_BINS = len(ETA_EDGES) + 1
N_STATES = 1 + 2 * N_ETA_BINS  # unseen, seen-free x bins, seen-wall x bins
N_FEATURES = N_STATES * 9  # times k = 0..8 neighbours read as wall


def occupied_neighbour_count(observed_occupied: np.ndarray) -> np.ndarray:
    padded = np.pad(observed_occupied.astype(int), 1, constant_values=1)
    height, width = observed_occupied.shape
    count = np.zeros((height, width), dtype=int)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                count += padded[1 + dr : 1 + dr + height, 1 + dc : 1 + dc + width]
    return count


def neighbour_features(reading: SensorReading) -> np.ndarray:
    """Integer feature index in [0, N_FEATURES) for every cell."""
    k = occupied_neighbour_count(reading.observed_occupied)
    eta_bin = np.digitize(np.nan_to_num(reading.eta, nan=0.0), ETA_EDGES)
    state = np.where(
        ~reading.observed,
        0,
        np.where(reading.observed_occupied, 1 + N_ETA_BINS + eta_bin, 1 + eta_bin),
    )
    return state * 9 + k


class NeighbourEstimate:
    """Lookup table P(wall | neighbour features), counted on training mazes."""

    def __init__(self, prior: float, strength: float = 2.0):
        self.prior = prior
        self.strength = strength  # pseudo-counts pulling sparse bins to the prior
        self.table = None
        self.counts = None

    def fit(
        self, readings: Iterable[SensorReading], truths: Iterable[np.ndarray]
    ) -> "NeighbourEstimate":
        walls = np.zeros(N_FEATURES)
        totals = np.zeros(N_FEATURES)
        for reading, truth in zip(readings, truths):
            features = neighbour_features(reading).ravel()
            np.add.at(walls, features, truth.ravel().astype(float))
            np.add.at(totals, features, 1.0)
        self.table = (walls + self.strength * self.prior) / (totals + self.strength)
        self.counts = totals
        return self

    def predict(
        self, reading: SensorReading, start: Tuple[int, int], goal: Tuple[int, int]
    ) -> np.ndarray:
        if self.table is None:
            raise RuntimeError("call fit() first")
        q = self.table[neighbour_features(reading)]
        q[tuple(start)] = q[tuple(goal)] = 0.0
        return q

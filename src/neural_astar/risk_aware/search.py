"""Grid A* on an occupancy-probability map, used for the classical baselines.

Thresholded A*: run with ``risk_weight=0`` on a 0/1 map (1 = blocked).
Risk-Aware A*: run on Q directly and minimise
    J(P) = L(P) + risk_weight * sum_{i in P, i != start} -log(1 - q_i).

8-connected moves, step cost 1 (straight) or sqrt(2) (diagonal). Cells with
q >= 1 are impassable. The straight-line heuristic is admissible because
every step costs at least its geometric length, so the returned path is
optimal for J. This is ``risk_aware_astar`` from Part 2 of
risk_aware/notebooks/experiments.ipynb with an expanded-node counter added.
"""

from __future__ import annotations

from heapq import heappop, heappush
from math import hypot, inf, log1p
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

Cell = Tuple[int, int]


class GridSearchResult(NamedTuple):
    path: Optional[List[Cell]]  # start..goal inclusive, or None if no path
    expanded: int  # nodes popped from the open list (stale entries excluded)


def risk_aware_astar(
    occupancy: np.ndarray, start: Cell, goal: Cell, risk_weight: float
) -> GridSearchResult:
    rows, cols = occupancy.shape
    start, goal = tuple(start), tuple(goal)

    def heuristic(cell: Cell) -> float:
        return hypot(cell[0] - goal[0], cell[1] - goal[1])

    queue = [(heuristic(start), 0.0, start)]
    best_cost = {start: 0.0}
    parent = {}
    expanded = 0

    while queue:
        _, cost, cell = heappop(queue)
        if cost > best_cost[cell]:
            continue
        expanded += 1

        if cell == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return GridSearchResult(path[::-1], expanded)

        row, col = cell
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                neighbor = (nr, nc)
                p = float(occupancy[neighbor])
                if p >= 1.0:
                    continue
                candidate = cost + hypot(dr, dc) + risk_weight * (-log1p(-p))
                if candidate < best_cost.get(neighbor, inf):
                    best_cost[neighbor] = candidate
                    parent[neighbor] = cell
                    heappush(queue, (candidate + heuristic(neighbor), candidate, neighbor))

    return GridSearchResult(None, expanded)


def path_length(path: Sequence[Cell]) -> float:
    return sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))


def path_risk(path: Sequence[Cell], q: np.ndarray) -> float:
    """sum of -log(1 - q_i) over the path, excluding the start cell.

    Equals -log P(every cell on the path is free) when cells are independent.
    """
    return sum(-log1p(-float(q[cell])) for cell in path[1:])


def path_from_mask(mask: np.ndarray, start: Cell, goal: Cell) -> Optional[List[Cell]]:
    """Recover an ordered start-to-goal path from a binary path map.

    Neural A* returns paths as masks. This runs Dijkstra (octile step costs)
    restricted to the mask, so a mask that is a simple chain gives back that
    chain. Returns None if the mask does not connect start and goal.
    """
    mask = np.asarray(mask, dtype=bool)
    start, goal = tuple(start), tuple(goal)
    if not (mask[start] and mask[goal]):
        return None
    blocked = np.where(mask, 0.0, 1.0)
    return risk_aware_astar(blocked, start, goal, 0.0).path


def path_to_mask(path: Sequence[Cell], shape) -> np.ndarray:
    """A float32 0/1 map with the path's cells set to 1 (training targets)."""
    mask = np.zeros(shape, dtype=np.float32)
    for cell in path:
        mask[cell] = 1.0
    return mask

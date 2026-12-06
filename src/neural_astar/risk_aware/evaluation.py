"""Run planners on instances, score their paths against the true maze, and tune settings.

A row per (instance, planner). A path is *safe* if it was found and none of its
cells is a true wall. Neural planners return a path mask; collisions are
counted on the whole mask.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Dict, List, Optional

import numpy as np
import torch

from .data import Instance
from .search import path_from_mask, path_length, path_risk, risk_aware_astar

TAUS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7)
LAMBDAS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
GRIDS = {"Thresholded A*": TAUS, "Risk-Aware A*": LAMBDAS, "Neural A*": TAUS}


def make_row(inst: Instance, estimator, method, setting, path, expanded, runtime_ms, cells=None) -> dict:
    """Score one planner output. ``cells``: the cells to check for collisions
    (default: the path; neural planners pass their whole path mask)."""
    row = {
        "map_index": inst.map_index,
        "sensor": inst.sensor,
        "estimator": estimator,
        "method": method,
        "setting": setting,
        "path_found": path is not None,
        "collision": None,
        "hit_seen_wall": None,
        "hit_unseen_wall": None,
        "length": None,
        "risk": None,
        "unknown_cells": None,
        "expanded": expanded,
        "runtime_ms": runtime_ms,
    }
    if path is not None:
        observed = inst.reading.observed
        if cells is None:
            cells = np.zeros_like(inst.truth)
            cells[tuple(np.array(path).T)] = True
        row["collision"] = bool((cells & inst.truth).any())
        row["hit_seen_wall"] = bool((cells & inst.truth & observed).any())
        row["hit_unseen_wall"] = bool((cells & inst.truth & ~observed).any())
        row["length"] = path_length(path)
        row["risk"] = path_risk(path, inst.q[estimator]) if estimator in inst.q else None
        row["unknown_cells"] = sum(not observed[c] for c in path)
    return row


def run_classical(inst: Instance, estimator: str, method: str, setting: float) -> dict:
    """Thresholded A* (block q >= tau), Risk-Aware A* (weight lambda) or Oracle A* (true maze)."""
    q = inst.q.get(estimator)
    if method == "Thresholded A*":
        grid, weight = (q >= setting).astype(float), 0.0
    elif method == "Risk-Aware A*":
        grid, weight = q, setting
    elif method == "Oracle A*":
        grid, weight = inst.truth.astype(float), 0.0
    else:
        raise ValueError(method)
    t0 = perf_counter()
    result = risk_aware_astar(grid, inst.start, inst.goal, weight)
    elapsed = 1000 * (perf_counter() - t0)
    return make_row(inst, estimator, method, setting, result.path, result.expanded, elapsed)


@torch.no_grad()
def run_learned(
    planner,
    name: str,
    instances: List[Instance],
    estimator: str,
    tau: Optional[float] = None,
    batch_size: int = 10,
    setting=None,
) -> List[dict]:
    """Run a Neural A*-style planner, which returns path and search masks.

    With ``tau``: the planner gets the 0/1 map q < tau (start and goal forced
    free), as the pretrained Neural A* expects. Without: it gets 1 - q, the
    chance each cell is free, as Risk-Aware Neural A* expects.
    ``setting`` labels the rows (default: tau).
    """
    params = list(planner.parameters())
    device = params[0].device if params else torch.device("cpu")
    rows = []
    for offset in range(0, len(instances), batch_size):
        batch = instances[offset : offset + batch_size]
        starts = torch.stack([b.start_map for b in batch])
        goals = torch.stack([b.goal_map for b in batch])
        if tau is None:
            inputs = torch.stack(
                [torch.from_numpy((1.0 - b.q[estimator]).astype(np.float32))[None] for b in batch]
            )
            blocked = None
        else:
            inputs = torch.stack(
                [torch.from_numpy((b.q[estimator] < tau)[None]).float() for b in batch]
            )
            inputs = torch.maximum(inputs, torch.maximum(starts, goals))  # endpoints known free
            blocked = inputs[:, 0].numpy() == 0

        t0 = perf_counter()
        out = planner(inputs.to(device), starts.to(device), goals.to(device))
        per_maze_ms = 1000 * (perf_counter() - t0) / len(batch)

        for k, inst in enumerate(batch):
            mask = out.paths[k, 0].bool().cpu().numpy()
            history = out.histories[k, 0].bool().cpu().numpy()
            path = None
            # The search reached the goal, the mask covers both ends and avoids
            # blocked input cells, and it holds a connected start-to-goal path.
            if (
                history[inst.goal]
                and mask[inst.goal]
                and mask[inst.start]
                and (blocked is None or not (mask & blocked[k]).any())
            ):
                path = path_from_mask(mask, inst.start, inst.goal)
            label = tau if setting is None else setting
            rows.append(
                make_row(inst, estimator, name, label, path, int(history.sum()), per_maze_ms, cells=mask)
            )
    return rows


def add_length_vs_oracle(rows: List[dict]) -> None:
    """Divide each found path's length by Oracle A*'s on the same maze and sensor."""
    oracle = {(r["map_index"], r["sensor"]): r["length"] for r in rows if r["method"] == "Oracle A*"}
    for r in rows:
        r["length_vs_oracle"] = (
            r["length"] / oracle[r["map_index"], r["sensor"]] if r["path_found"] else None
        )


def summarise(rows: List[dict]) -> Dict[tuple, dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["sensor"], row["estimator"], row["method"], row["setting"]].append(row)
    summary = {}
    for key, attempts in groups.items():
        found = [r for r in attempts if r["path_found"]]
        collided = sum(r["collision"] for r in found)
        ratios = [r["length_vs_oracle"] for r in found if r.get("length_vs_oracle")]
        summary[key] = {
            "sensor": key[0],
            "estimator": key[1],
            "method": key[2],
            "setting": key[3],
            "attempts": len(attempts),
            "found": len(found),
            "collided": collided,
            "safe": len(found) - collided,
            "hit_seen_wall": sum(r["hit_seen_wall"] for r in found),
            "hit_unseen_wall": sum(r["hit_unseen_wall"] for r in found),
            "mean_length": mean(r["length"] for r in found) if found else None,
            "mean_length_vs_oracle": mean(ratios) if ratios else None,
            "mean_unknown_cells": mean(r["unknown_cells"] for r in found) if found else None,
            "mean_expanded": mean(r["expanded"] for r in attempts),
            "mean_runtime_ms": mean(r["runtime_ms"] for r in attempts),
        }
    return summary


def select(summary, sensor, estimator, method, grid=None) -> float:
    """Most collision-free paths, then the shorter mean path, then the smaller setting."""
    candidates = []
    for setting in grid or GRIDS[method]:
        s = summary[sensor, estimator, method, setting]
        length = s["mean_length"] if s["mean_length"] is not None else float("inf")
        candidates.append((-s["safe"], length, setting))
    return min(candidates)[2]


def mcnemar_exact(wins: int, losses: int) -> float:
    """Exact two-sided McNemar test on the mazes where exactly one method was safe."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def estimator_report(instances: List[Instance], sensors) -> List[dict]:
    """How well each estimate separates missed walls from truly free cells."""
    report = []
    for sensor in sensors:
        subset = [i for i in instances if i.sensor == sensor]
        for estimator in sorted({e for i in subset for e in i.q}, key=["per-cell", "neighbours"].index):
            losses, missed, free = [], [], []
            for inst in subset:
                interior = np.ones_like(inst.truth)
                interior[inst.start] = interior[inst.goal] = False
                q = np.clip(inst.q[estimator][interior], 1e-6, 1 - 1e-6)
                t = inst.truth[interior]
                losses.append(-np.mean(t * np.log(q) + (1 - t) * np.log(1 - q)))
                read_free = inst.reading.observed & ~inst.reading.observed_occupied & interior
                missed += inst.q[estimator][read_free & inst.truth].tolist()
                free += inst.q[estimator][read_free & ~inst.truth].tolist()
            report.append(
                {
                    "sensor": sensor,
                    "estimator": estimator,
                    "log_loss": float(mean(losses)),
                    "mean_q_missed_walls": float(mean(missed)) if missed else None,
                    "mean_q_free_cells": float(mean(free)) if free else None,
                }
            )
    return report


def write_csv(path: Path, rows: List[dict]) -> None:
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

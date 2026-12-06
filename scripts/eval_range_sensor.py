"""Evaluate planners under the range-limited sensor (no Risk-Aware Neural A* yet).

Planners
  - Thresholded A*   block q >= tau, shortest path            (tau tuned)
  - Risk-Aware A*    min L(P) + lambda * sum -log(1 - q_i)     (lambda tuned)
  - Neural A*        pretrained checkpoint on the q < tau map (tau tuned)
  - Vanilla A*       original authors' A* at Neural A*'s tau  (reference for cells expanded)
  - Oracle A*        shortest path on the true map            (reference for length)

Protocol: validation mazes with seed 42 for tuning, held-out test mazes with
seed 43 evaluated once (start cells match the notebook). Unlike the notebook,
each sensor condition gets its own tuned setting, and its own random stream so
adding a condition never changes another's maps. Selection maximises
collision-free completion, then prefers the shorter mean path, then the smaller
setting.

Usage:
    python scripts/eval_range_sensor.py [--out outputs/range_sensor]
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Dict, List

import numpy as np
import torch

from neural_astar.planner import NeuralAstar, VanillaAstar
from neural_astar.planner.risk_astar import (
    path_from_mask,
    path_length,
    path_risk,
    risk_aware_astar,
)
from neural_astar.utils.data import create_dataloader
from neural_astar.utils.sensor import (
    RangeSensorConfig,
    SensorReading,
    range_limited_sensor,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO / "planning-datasets/data/mpd/mazes_032_moore_c8.npz"
DEFAULT_CKPT = (
    REPO
    / "model/mazes_032_moore_c8/lightning_logs/version_0/checkpoints/epoch=33-step=272.ckpt"
)

TAUS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7)
LAMBDAS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
TUNED = ("Thresholded A*", "Risk-Aware A*", "Neural A*")


@dataclass
class Instance:
    map_index: int
    condition: str
    truth: np.ndarray
    start: tuple
    goal: tuple
    start_map: torch.Tensor
    goal_map: torch.Tensor
    reading: SensorReading


def load_instances(data: Path, split: str, seed: int, conditions) -> List[Instance]:
    # Same seeding order as the notebook, so start cells match cells 15-17.
    np.random.seed(seed)
    torch.manual_seed(seed)
    maps, starts, goals, _ = next(
        iter(create_dataloader(str(data), split, 100, shuffle=False))
    )
    rngs = {
        name: np.random.default_rng([seed, zlib.crc32(name.encode())])
        for name in conditions
    }
    instances = []
    for i in range(len(maps)):
        truth = maps[i, 0].numpy() == 0
        start = tuple(int(x) for x in np.argwhere(starts[i, 0].numpy() == 1)[0])
        goal = tuple(int(x) for x in np.argwhere(goals[i, 0].numpy() == 1)[0])
        for name, config in conditions.items():
            reading = range_limited_sensor(truth, start, goal, rngs[name], config)
            instances.append(
                Instance(i, name, truth, start, goal, starts[i], goals[i], reading)
            )
    return instances


def make_row(inst, method, setting, path, expanded, runtime_ms):
    row = {
        "map_index": inst.map_index,
        "condition": inst.condition,
        "method": method,
        "setting": setting,
        "path_found": path is not None,
        "collision": None,
        "length": None,
        "risk": None,
        "unknown_cells": None,
        "hit_seen_wall": None,
        "hit_unseen_wall": None,
        "expanded": expanded,
        "runtime_ms": runtime_ms,
    }
    if path is not None:
        row["collision"] = any(bool(inst.truth[c]) for c in path)
        row["length"] = path_length(path)
        row["risk"] = path_risk(path, inst.reading.q)
        row["unknown_cells"] = sum(not inst.reading.observed[c] for c in path)
        row["hit_seen_wall"] = any(
            bool(inst.truth[c] and inst.reading.observed[c]) for c in path
        )
        row["hit_unseen_wall"] = any(
            bool(inst.truth[c] and not inst.reading.observed[c]) for c in path
        )
    return row


def run_grid(inst: Instance, method: str, setting: float) -> dict:
    q = inst.reading.q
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
    return make_row(inst, method, setting, result.path, result.expanded, elapsed)


@torch.no_grad()
def run_learned(planner, name, instances, tau, batch_size) -> List[dict]:
    rows = []
    for offset in range(0, len(instances), batch_size):
        batch = instances[offset : offset + batch_size]
        free = torch.stack(
            [torch.from_numpy((b.reading.q < tau)[None]).float() for b in batch]
        )
        starts = torch.stack([b.start_map for b in batch])
        goals = torch.stack([b.goal_map for b in batch])
        free = torch.maximum(free, torch.maximum(starts, goals))  # endpoints known free

        t0 = perf_counter()
        out = planner(free, starts, goals)
        per_maze_ms = 1000 * (perf_counter() - t0) / len(batch)

        for k, inst in enumerate(batch):
            mask = out.paths[k, 0].bool().numpy()
            history = out.histories[k, 0].bool().numpy()
            blocked = free[k, 0].numpy() == 0
            path = None
            # Notebook cell 17's check, plus an ordered start-to-goal chain.
            if (
                history[inst.goal]
                and mask[inst.goal]
                and mask[inst.start]
                and not (mask & blocked).any()
            ):
                path = path_from_mask(mask, inst.start, inst.goal)
            row = make_row(inst, name, tau, path, int(history.sum()), per_maze_ms)
            if path is not None:
                # Count collisions on the full mask, as the notebook did.
                observed = inst.reading.observed
                row["collision"] = bool((mask & inst.truth).any())
                row["hit_seen_wall"] = bool((mask & inst.truth & observed).any())
                row["hit_unseen_wall"] = bool((mask & inst.truth & ~observed).any())
            rows.append(row)
    return rows


def summarise(rows: List[dict]) -> Dict[tuple, dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["method"], row["setting"]].append(row)
    summary = {}
    for key, attempts in groups.items():
        found = [r for r in attempts if r["path_found"]]
        collided = sum(r["collision"] for r in found)
        summary[key] = {
            "condition": key[0],
            "method": key[1],
            "setting": key[2],
            "attempts": len(attempts),
            "found": len(found),
            "collided": collided,
            "safe": len(found) - collided,
            "hit_seen_wall": sum(r["hit_seen_wall"] for r in found),
            "hit_unseen_wall": sum(r["hit_unseen_wall"] for r in found),
            "mean_length": mean(r["length"] for r in found) if found else None,
            "mean_risk": mean(r["risk"] for r in found) if found else None,
            "mean_unknown_cells": mean(r["unknown_cells"] for r in found) if found else None,
            "mean_expanded": mean(r["expanded"] for r in attempts),
            "mean_runtime_ms": mean(r["runtime_ms"] for r in attempts),
        }
    return summary


def select(summary, method, settings, condition) -> float:
    candidates = []
    for setting in settings:
        s = summary[condition, method, setting]
        length = s["mean_length"] if s["mean_length"] is not None else float("inf")
        candidates.append((-s["safe"], length, setting))
    return min(candidates)[2]


def write_csv(path: Path, rows: List[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(x, spec):
    return "—" if x is None else format(x, spec)


def print_table(summary, keys, title):
    print(f"\n{title}")
    print(
        f"  {'Condition':<10} {'Method':<15} {'Setting':>7} {'Found':>7} {'Safe':>5} "
        f"{'HitSeen':>7} {'HitUnseen':>9} {'Length':>7} {'Unknown':>8} {'Expanded':>9} {'ms':>7}"
    )
    for key in keys:
        s = summary[key]
        print(
            f"  {s['condition']:<10} {s['method']:<15} {s['setting']:>7g} "
            f"{s['found']:>3}/{s['attempts']:<3} {s['safe']:>5} "
            f"{s['hit_seen_wall']:>7} {s['hit_unseen_wall']:>9} "
            f"{fmt(s['mean_length'], '7.2f')} {fmt(s['mean_unknown_cells'], '8.1f')} "
            f"{s['mean_expanded']:9.1f} {s['mean_runtime_ms']:7.2f}"
        )


def save_example_figure(instances, test_rows, out_path, condition):
    """A held-out maze where Thresholded A* collides and Risk-Aware A* does not."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {(r["map_index"], r["condition"], r["method"]): r for r in test_rows}
    chosen = None
    for inst in instances:
        if inst.condition != condition:
            continue
        thr = by_key.get((inst.map_index, condition, "Thresholded A*"))
        risk = by_key.get((inst.map_index, condition, "Risk-Aware A*"))
        if thr and risk and thr["collision"] and risk["collision"] is False:
            chosen = inst
            break
    if chosen is None:
        return None

    settings = {r["method"]: r["setting"] for r in test_rows if r["condition"] == condition}
    q = chosen.reading.q
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(chosen.truth, cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title("Ground truth (black = wall)")
    shown = axes[1].imshow(q, cmap="magma_r", vmin=0, vmax=1)
    axes[1].contour(chosen.reading.observed, levels=[0.5], colors="cyan", linewidths=1)
    axes[1].set_title(f"Probability map Q ({condition}); cyan = sensor range")
    fig.colorbar(shown, ax=axes[1], fraction=0.046, label="P(occupied)")
    for method, color in (("Thresholded A*", "tab:red"), ("Risk-Aware A*", "tab:green")):
        grid = (q >= settings[method]).astype(float) if method == "Thresholded A*" else q
        weight = 0.0 if method == "Thresholded A*" else settings[method]
        path = risk_aware_astar(grid, chosen.start, chosen.goal, weight).path
        ys, xs = zip(*path)
        for ax in axes:
            ax.plot(xs, ys, color=color, linewidth=2, label=f"{method}")
    for ax in axes:
        for r, c in chosen.reading.viewpoints:
            ax.plot(c, r, marker="^", color="cyan", markersize=8, markeredgecolor="k")
        ax.plot(chosen.start[1], chosen.start[0], "o", color="white", markeredgecolor="k")
        ax.plot(chosen.goal[1], chosen.goal[0], "*", color="yellow", markersize=14, markeredgecolor="k")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return chosen.map_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/range_sensor")
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # stable CPU timing

    with np.load(args.data) as f:
        prior = float(1 - f["arr_0"].mean())  # wall fraction of the training mazes
    conditions = {
        "R=12": RangeSensorConfig(max_range=12.0, prior=prior),
        "R=8": RangeSensorConfig(max_range=8.0, prior=prior),
        # Ablation: same noise growth, but every cell is seen (no unknown cells).
        "full view": RangeSensorConfig(
            max_range=float("inf"), noise_range=12.0, prior=prior
        ),
    }
    print(f"Prior (training wall fraction): {prior:.4f}")
    for name, config in conditions.items():
        print(f"  {name}: {config}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    weights = {
        k[len("planner.") :]: v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith("planner.")
    }
    neural = NeuralAstar(encoder_arch="CNN")
    neural.load_state_dict(weights)
    neural.eval()
    vanilla = VanillaAstar().eval()

    # ---- Validation: tune tau / lambda --------------------------------------
    valid = load_instances(args.data, "valid", 42, conditions)
    coverage = {c: mean(i.reading.observed.mean() for i in valid if i.condition == c) for c in conditions}
    print("Validation coverage:", {c: f"{v:.1%}" for c, v in coverage.items()})

    val_rows = []
    for inst in valid:
        for tau in TAUS:
            val_rows.append(run_grid(inst, "Thresholded A*", tau))
        for lam in LAMBDAS:
            val_rows.append(run_grid(inst, "Risk-Aware A*", lam))
    for cond in conditions:
        subset = [i for i in valid if i.condition == cond]
        for tau in TAUS:
            val_rows += run_learned(neural, "Neural A*", subset, tau, args.batch_size)
    val_summary = summarise(val_rows)
    write_csv(args.out / "validation_rows.csv", val_rows)
    write_csv(args.out / "validation_summary.csv", list(val_summary.values()))

    grids = {"Thresholded A*": TAUS, "Risk-Aware A*": LAMBDAS, "Neural A*": TAUS}
    for method in TUNED:
        print_table(
            val_summary,
            [(c, method, s) for s in grids[method] for c in conditions],
            f"Validation sweep: {method}",
        )
    selected = {
        c: {m: select(val_summary, m, grids[m], c) for m in TUNED} for c in conditions
    }
    print("\nSelected on validation:", selected)
    (args.out / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")

    # ---- Held-out test: evaluate once ---------------------------------------
    test = load_instances(args.data, "test", 43, conditions)
    test_rows = []
    for inst in test:
        chosen = selected[inst.condition]
        test_rows.append(run_grid(inst, "Thresholded A*", chosen["Thresholded A*"]))
        test_rows.append(run_grid(inst, "Risk-Aware A*", chosen["Risk-Aware A*"]))
        test_rows.append(run_grid(inst, "Oracle A*", 0.0))
    for cond in conditions:
        subset = [i for i in test if i.condition == cond]
        tau_n = selected[cond]["Neural A*"]
        test_rows += run_learned(neural, "Neural A*", subset, tau_n, args.batch_size)
        test_rows += run_learned(vanilla, "Vanilla A*", subset, tau_n, args.batch_size)

    # Length relative to the oracle, per returned path.
    oracle = {
        (r["map_index"], r["condition"]): r["length"]
        for r in test_rows
        if r["method"] == "Oracle A*"
    }
    for r in test_rows:
        r["length_vs_oracle"] = (
            r["length"] / oracle[r["map_index"], r["condition"]] if r["path_found"] else None
        )
    test_summary = summarise(test_rows)
    for key, s in test_summary.items():
        ratios = [
            r["length_vs_oracle"]
            for r in test_rows
            if (r["condition"], r["method"], r["setting"]) == key and r["path_found"]
        ]
        s["mean_length_vs_oracle"] = mean(ratios) if ratios else None
    write_csv(args.out / "test_rows.csv", test_rows)
    write_csv(args.out / "test_summary.csv", list(test_summary.values()))

    order = ["Thresholded A*", "Risk-Aware A*", "Neural A*", "Vanilla A*", "Oracle A*"]
    keys = sorted(
        test_summary,
        key=lambda k: (list(conditions).index(k[0]), order.index(k[1])),
    )
    print_table(test_summary, keys, "HELD-OUT TEST (100 mazes per condition)")
    print("\n  Length vs oracle (mean ratio over returned paths):")
    for k in keys:
        print(f"    {k[0]:<5} {k[1]:<15} {fmt(test_summary[k]['mean_length_vs_oracle'], '.3f')}")

    index = save_example_figure(test, test_rows, args.out / "example_R12.png", "R=12")
    print(f"\nExample figure: maze {index} -> {args.out / 'example_R12.png'}")
    print(f"Outputs in {args.out}")


if __name__ == "__main__":
    main()

"""Evaluate planners across sensor models and occupancy estimators.

Sensors (what the robot observes)
  uniform 5% / 15%  every cell seen, one flip rate, prior 0.25 (report Sec. V.A;
                    validation/test maps match notebook cells 15-17 exactly)
  R=12 / R=8        range-limited: start + 2 random free viewpoints, flip rate
                    2% -> 20% at range R, cells beyond R unseen (prior = 0.107,
                    the training wall fraction)
  full view         same noise growth, every cell seen (ablation)

Estimators (how readings become the probability map Q)
  per-cell     Bayes on each cell's own reading, P(M_i | Z_i) (the report)
  neighbours   P(wall | own reading, flip-rate bin, # occupied-read neighbours),
               counted on the 800 training mazes (seed 41)

Planners, tuned per (sensor, estimator) on 100 validation mazes (seed 42) and
evaluated once on 100 held-out mazes (seed 43):
  Thresholded A* (tau), Risk-Aware A* (lambda), pretrained Neural A* (tau).
References: Vanilla A* at Neural A*'s tau (cells expanded), Oracle A* on the
true map (path length). Selection maximises collision-free completion, then
prefers the shorter mean path, then the smaller setting.

Usage:
    python scripts/eval_sensors.py [--out outputs/sensors]
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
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
from neural_astar.utils.neighbour_posterior import NeighbourPosterior
from neural_astar.utils.sensor import (
    RangeSensorConfig,
    SensorReading,
    range_limited_sensor,
    uniform_flip_sensor,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO / "planning-datasets/data/mpd/mazes_032_moore_c8.npz"
DEFAULT_CKPT = (
    REPO
    / "model/mazes_032_moore_c8/lightning_logs/version_0/checkpoints/epoch=33-step=272.ckpt"
)

TAUS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7)
LAMBDAS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
TUNED = ("Thresholded A*", "Risk-Aware A*", "Neural A*")
GRIDS = {"Thresholded A*": TAUS, "Risk-Aware A*": LAMBDAS, "Neural A*": TAUS}
ESTIMATORS = ("per-cell", "neighbours")
SEEDS = {"train": 41, "valid": 42, "test": 43}


@dataclass(frozen=True)
class UniformSensor:
    noise: float
    prior: float = 0.25


def build_sensors(prior: float) -> Dict[str, object]:
    return {
        "uniform 5%": UniformSensor(0.05),
        "uniform 15%": UniformSensor(0.15),
        "R=12": RangeSensorConfig(max_range=12.0, prior=prior),
        "R=8": RangeSensorConfig(max_range=8.0, prior=prior),
        "full view": RangeSensorConfig(
            max_range=float("inf"), noise_range=12.0, prior=prior
        ),
    }


@dataclass
class Instance:
    map_index: int
    sensor: str
    truth: np.ndarray
    start: tuple
    goal: tuple
    start_map: torch.Tensor
    goal_map: torch.Tensor
    reading: SensorReading
    q: Dict[str, np.ndarray] = field(default_factory=dict)


def load_instances(data: Path, split: str, sensors, limit=None) -> List[Instance]:
    seed = SEEDS[split]
    np.random.seed(seed)  # the dataset samples start cells with np.random
    torch.manual_seed(seed)
    size = {"train": 800, "valid": 100, "test": 100}[split]
    maps, starts, goals, _ = next(
        iter(create_dataloader(str(data), split, size, shuffle=False))
    )
    # Uniform sensors share one stream in (5%, 15%) order, as in the notebook.
    # Each range sensor has its own stream, so adding sensors changes nothing else.
    shared = np.random.default_rng(seed)
    rngs = {
        name: shared
        if isinstance(sensor, UniformSensor)
        else np.random.default_rng([seed, zlib.crc32(name.encode())])
        for name, sensor in sensors.items()
    }
    instances = []
    for i in range(min(len(maps), limit or len(maps))):
        truth = maps[i, 0].numpy() == 0
        start = tuple(int(x) for x in np.argwhere(starts[i, 0].numpy() == 1)[0])
        goal = tuple(int(x) for x in np.argwhere(goals[i, 0].numpy() == 1)[0])
        for name, sensor in sensors.items():
            if isinstance(sensor, UniformSensor):
                reading = uniform_flip_sensor(
                    truth, start, goal, rngs[name], sensor.noise, sensor.prior
                )
            else:
                reading = range_limited_sensor(truth, start, goal, rngs[name], sensor)
            instances.append(
                Instance(i, name, truth, start, goal, starts[i], goals[i], reading)
            )
    return instances


def attach_estimates(instances: List[Instance], posteriors) -> None:
    for inst in instances:
        inst.q["per-cell"] = inst.reading.q
        inst.q["neighbours"] = posteriors[inst.sensor].predict(
            inst.reading, inst.start, inst.goal
        )


def make_row(inst, estimator, method, setting, path, expanded, runtime_ms):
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
        row["collision"] = any(bool(inst.truth[c]) for c in path)
        row["hit_seen_wall"] = any(bool(inst.truth[c] and observed[c]) for c in path)
        row["hit_unseen_wall"] = any(bool(inst.truth[c] and not observed[c]) for c in path)
        row["length"] = path_length(path)
        row["risk"] = path_risk(path, inst.q[estimator]) if estimator in inst.q else None
        row["unknown_cells"] = sum(not observed[c] for c in path)
    return row


def run_grid(inst: Instance, estimator: str, method: str, setting: float) -> dict:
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
def run_learned(planner, name, instances, estimator, tau, batch_size) -> List[dict]:
    rows = []
    for offset in range(0, len(instances), batch_size):
        batch = instances[offset : offset + batch_size]
        free = torch.stack(
            [torch.from_numpy((b.q[estimator] < tau)[None]).float() for b in batch]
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
            row = make_row(inst, estimator, name, tau, path, int(history.sum()), per_maze_ms)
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


def select(summary, sensor, estimator, method) -> float:
    candidates = []
    for setting in GRIDS[method]:
        s = summary[sensor, estimator, method, setting]
        length = s["mean_length"] if s["mean_length"] is not None else float("inf")
        candidates.append((-s["safe"], length, setting))
    return min(candidates)[2]


def estimator_report(instances: List[Instance], sensors) -> List[dict]:
    """How well each estimator separates missed walls from truly free cells."""
    report = []
    for sensor in sensors:
        subset = [i for i in instances if i.sensor == sensor]
        for estimator in ESTIMATORS:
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
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(x, spec):
    return "—" if x is None else format(x, spec)


def print_detail(summary, keys, title):
    print(f"\n{title}")
    print(
        f"  {'Sensor':<11} {'Estimator':<10} {'Method':<15} {'Setting':>7} {'Found':>7} "
        f"{'Safe':>4} {'HitSeen':>7} {'HitUnseen':>9} {'Len/opt':>7} {'Unknown':>7} "
        f"{'Expanded':>8} {'ms':>6}"
    )
    for key in keys:
        s = summary[key]
        print(
            f"  {s['sensor']:<11} {s['estimator']:<10} {s['method']:<15} {s['setting']:>7g} "
            f"{s['found']:>3}/{s['attempts']:<3} {s['safe']:>4} {s['hit_seen_wall']:>7} "
            f"{s['hit_unseen_wall']:>9} {fmt(s['mean_length_vs_oracle'], '7.3f')} "
            f"{fmt(s['mean_unknown_cells'], '7.1f')} {s['mean_expanded']:8.1f} "
            f"{s['mean_runtime_ms']:6.2f}"
        )


def save_example_figure(instances, test_rows, selected, out_path, sensor):
    """A held-out maze where Risk-Aware A* collides with per-cell Q but not with
    neighbour-based Q."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {
        (r["map_index"], r["sensor"], r["estimator"], r["method"]): r for r in test_rows
    }
    chosen = None
    for inst in instances:
        if inst.sensor != sensor:
            continue
        per_cell = by_key.get((inst.map_index, sensor, "per-cell", "Risk-Aware A*"))
        neigh = by_key.get((inst.map_index, sensor, "neighbours", "Risk-Aware A*"))
        if per_cell and neigh and per_cell["collision"] and neigh["collision"] is False:
            chosen = inst
            break
    if chosen is None:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(chosen.truth, cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title("Ground truth (black = wall)")
    for ax, estimator, color in (
        (axes[1], "per-cell", "tab:red"),
        (axes[2], "neighbours", "tab:green"),
    ):
        q = chosen.q[estimator]
        lam = selected[sensor][estimator]["Risk-Aware A*"]
        shown = ax.imshow(q, cmap="magma_r", vmin=0, vmax=1)
        if not chosen.reading.observed.all():
            ax.contour(chosen.reading.observed, levels=[0.5], colors="cyan", linewidths=1)
        path = risk_aware_astar(q, chosen.start, chosen.goal, lam).path
        ys, xs = zip(*path)
        label = f"Risk-Aware A*, {estimator} Q (λ={lam:g})"
        ax.plot(xs, ys, color=color, linewidth=2.5)
        axes[0].plot(xs, ys, color=color, linewidth=2.5, label=label)
        ax.set_title(f"{estimator} Q ({sensor})")
    fig.colorbar(shown, ax=axes[1:], fraction=0.03, label="P(occupied)")
    for ax in axes:
        for r, c in chosen.reading.viewpoints:
            ax.plot(c, r, marker="^", color="cyan", markersize=8, markeredgecolor="k")
        ax.plot(chosen.start[1], chosen.start[0], "o", color="white", markeredgecolor="k")
        ax.plot(chosen.goal[1], chosen.goal[0], "*", color="yellow", markersize=14, markeredgecolor="k")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(loc="lower left", fontsize=8)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return chosen.map_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/sensors")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="mazes per split (smoke test)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # stable CPU timing

    with np.load(args.data) as f:
        prior = float(1 - f["arr_0"].mean())  # wall fraction of the training mazes
    sensors = build_sensors(prior)
    print(f"Training wall fraction: {prior:.4f}")
    for name, sensor in sensors.items():
        print(f"  {name}: {sensor}")

    # ---- Fit the neighbour-based estimator on the training mazes -------------
    train = load_instances(args.data, "train", sensors, args.limit)
    posteriors = {
        name: NeighbourPosterior(prior).fit(
            [i.reading for i in train if i.sensor == name],
            [i.truth for i in train if i.sensor == name],
        )
        for name in sensors
    }
    del train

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

    # ---- Validation: tune tau / lambda per (sensor, estimator) ---------------
    valid = load_instances(args.data, "valid", sensors, args.limit)
    attach_estimates(valid, posteriors)
    val_rows = []
    for inst in valid:
        for estimator in ESTIMATORS:
            for tau in TAUS:
                val_rows.append(run_grid(inst, estimator, "Thresholded A*", tau))
            for lam in LAMBDAS:
                val_rows.append(run_grid(inst, estimator, "Risk-Aware A*", lam))
    for sensor in sensors:
        subset = [i for i in valid if i.sensor == sensor]
        for estimator in ESTIMATORS:
            for tau in TAUS:
                val_rows += run_learned(neural, "Neural A*", subset, estimator, tau, args.batch_size)
    val_summary = summarise(val_rows)
    write_csv(args.out / "validation_rows.csv", val_rows)
    write_csv(args.out / "validation_summary.csv", list(val_summary.values()))

    selected = {
        s: {e: {m: select(val_summary, s, e, m) for m in TUNED} for e in ESTIMATORS}
        for s in sensors
    }
    (args.out / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")

    # ---- Held-out test: evaluate once ----------------------------------------
    test = load_instances(args.data, "test", sensors, args.limit)
    attach_estimates(test, posteriors)
    test_rows = []
    for inst in test:
        test_rows.append(run_grid(inst, "true map", "Oracle A*", 0.0))
        for estimator in ESTIMATORS:
            chosen = selected[inst.sensor][estimator]
            test_rows.append(run_grid(inst, estimator, "Thresholded A*", chosen["Thresholded A*"]))
            test_rows.append(run_grid(inst, estimator, "Risk-Aware A*", chosen["Risk-Aware A*"]))
    for sensor in sensors:
        subset = [i for i in test if i.sensor == sensor]
        for estimator in ESTIMATORS:
            tau_n = selected[sensor][estimator]["Neural A*"]
            test_rows += run_learned(neural, "Neural A*", subset, estimator, tau_n, args.batch_size)
            test_rows += run_learned(vanilla, "Vanilla A*", subset, estimator, tau_n, args.batch_size)

    oracle = {
        (r["map_index"], r["sensor"]): r["length"]
        for r in test_rows
        if r["method"] == "Oracle A*"
    }
    for r in test_rows:
        r["length_vs_oracle"] = (
            r["length"] / oracle[r["map_index"], r["sensor"]] if r["path_found"] else None
        )
    test_summary = summarise(test_rows)
    write_csv(args.out / "test_rows.csv", test_rows)
    write_csv(args.out / "test_summary.csv", list(test_summary.values()))

    estimates = estimator_report(test, sensors)
    write_csv(args.out / "estimator_quality.csv", estimates)

    # ---- Report ----------------------------------------------------------------
    methods = ["Thresholded A*", "Risk-Aware A*", "Neural A*", "Vanilla A*"]
    order = (list(sensors), list(ESTIMATORS) + ["true map"], methods + ["Oracle A*"])
    keys = sorted(
        test_summary,
        key=lambda k: (order[0].index(k[0]), order[1].index(k[1]), order[2].index(k[2])),
    )
    print_detail(test_summary, keys, "HELD-OUT TEST, detail (100 mazes per sensor)")

    def safe(s, e, m):
        return next(v["safe"] for k, v in test_summary.items() if k[:3] == (s, e, m))

    print(f"\nHELD-OUT TEST: collision-free paths out of {len(test) // len(sensors)}")
    print(
        f"  {'Sensor':<11} | {'Thr/per-cell':>12} {'RA/per-cell':>11} {'NA/per-cell':>11} "
        f"| {'Thr/neigh':>9} {'RA/neigh':>9} {'NA/neigh':>9}"
    )
    for s in sensors:
        print(
            f"  {s:<11} | {safe(s, 'per-cell', 'Thresholded A*'):>12} "
            f"{safe(s, 'per-cell', 'Risk-Aware A*'):>11} {safe(s, 'per-cell', 'Neural A*'):>11} "
            f"| {safe(s, 'neighbours', 'Thresholded A*'):>9} "
            f"{safe(s, 'neighbours', 'Risk-Aware A*'):>9} {safe(s, 'neighbours', 'Neural A*'):>9}"
        )
    print("\nSelected settings:", json.dumps(selected))

    print("\nEstimator quality on held-out cells (lower log-loss is better)")
    print(f"  {'Sensor':<11} {'Estimator':<10} {'LogLoss':>8} {'q missed walls':>15} {'q free cells':>13}")
    for e in estimates:
        print(
            f"  {e['sensor']:<11} {e['estimator']:<10} {e['log_loss']:8.4f} "
            f"{fmt(e['mean_q_missed_walls'], '15.3f')} {fmt(e['mean_q_free_cells'], '13.3f')}"
        )

    for sensor in ("R=12", "full view", "uniform 15%"):
        name = f"example_{sensor.replace(' ', '_').replace('%', 'pct').replace('=', '')}.png"
        index = save_example_figure(test, test_rows, selected, args.out / name, sensor)
        print(f"Example figure ({sensor}): maze {index} -> {args.out / name}")
    print(f"Outputs in {args.out}")


if __name__ == "__main__":
    main()

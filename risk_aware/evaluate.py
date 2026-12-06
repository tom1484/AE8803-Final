"""Compare Risk-Aware Neural A* with the classical planners and the pretrained Neural A*.

    python risk_aware/evaluate.py --checkpoint model/risk_aware/<run>/best.pt
    python risk_aware/evaluate.py --sensors multi-look --risk-weight 200   # baselines only

All planners run once on the same held-out test mazes (seed 43):
  Thresholded A*         classical A* on Q thresholded at tau
  Risk-Aware A*          classical A*, cost = length + lambda * -log(1 - q), the checkpoint's lambda
  Pretrained Neural A*   the upstream checkpoint on the same thresholded map
  Risk-Aware Neural A*   the trained model, reading 1 - Q
  Oracle A*              plans on the true maze (reference for path length)

Sensors, estimate and lambda default to the checkpoint's. tau is chosen per
sensor on the validation mazes (seed 42) unless --tau is given; the first
training run used --tau 0.05 for both multi-look sensors.

Search effort is reported as cells expanded, as in the Neural A* paper.
Wall-clock times are not comparable: the classical planners are pure Python
and the neural ones run in PyTorch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from neural_astar.risk_aware.data import (
    attach_estimates,
    dataset_file,
    find_repo,
    fit_neighbour_estimates,
    load_split,
    wall_fraction,
)
from neural_astar.risk_aware.evaluation import (
    TAUS,
    add_length_vs_oracle,
    mcnemar_exact,
    run_classical,
    run_learned,
    select,
    summarise,
    write_csv,
)
from neural_astar.risk_aware.model import (
    default_pretrained_checkpoint,
    load_pretrained_neural_astar,
    load_risk_aware,
)
from neural_astar.risk_aware.search import risk_aware_astar
from neural_astar.risk_aware.sensors import select_sensors

PLANNERS = ("Thresholded A*", "Risk-Aware A*", "Pretrained Neural A*", "Risk-Aware Neural A*")


class ConstantGuidance(torch.nn.Module):
    """The trained model's search and risk cost with a constant instead of the network."""

    def __init__(self, model, guidance):
        super().__init__()
        self.model, self.guidance = model, guidance

    def forward(self, free, starts, goals):
        return self.model.with_constant_guidance(free, starts, goals, self.guidance)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None, help="best.pt from risk_aware/train.py")
    p.add_argument("--sensors", nargs="+", default=None, help="default: the checkpoint's, else multi-look")
    p.add_argument("--estimator", choices=("per-cell", "neighbours"), default=None)
    p.add_argument("--risk-weight", type=float, default=None, help="default: the checkpoint's, else 200")
    p.add_argument("--tau", type=float, default=None, help="one threshold for every sensor (default: tuned)")
    p.add_argument("--pretrained", type=Path, default=None, help="upstream Neural A* checkpoint")
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--figure-sensor", default=None, help="sensor for the path figure (default: the last)")
    p.add_argument("--figure-maze", type=int, default=None, help="test maze for the path figure")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: next to the checkpoint, else outputs/risk_aware_eval")
    p.add_argument("--limit", type=int, default=None, help="mazes per split (smoke test)")
    return p.parse_args()


def main():
    args = parse_args()
    repo = find_repo()
    npz = dataset_file(repo)
    prior = wall_fraction(npz)

    trained, cfg = None, {}
    if args.checkpoint:
        trained, cfg, checkpoint = load_risk_aware(args.checkpoint)
        if abs(cfg["prior"] - prior) > 1e-9:
            raise ValueError("the checkpoint was trained with a different prior; is this the same dataset?")
        print(f"Checkpoint {args.checkpoint} from epoch {checkpoint['epoch']}")
    sensors = select_sensors(prior, args.sensors or cfg.get("sensors", ["multi-look"]))
    estimator = args.estimator or cfg.get("estimator", "per-cell")
    risk_weight = args.risk_weight if args.risk_weight is not None else cfg.get("risk_weight", 200.0)
    out_dir = args.out_dir or (args.checkpoint.parent if args.checkpoint else repo / "outputs" / "risk_aware_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    estimates = (
        fit_neighbour_estimates(npz, sensors, prior, args.limit) if estimator == "neighbours" else None
    )
    if args.tau is not None:
        taus = {s: args.tau for s in sensors}
    else:  # tune on validation: most collision-free paths, then shorter, then smaller
        valid = load_split(npz, "valid", sensors, args.limit)
        attach_estimates(valid, estimates)
        table = summarise(
            [run_classical(i, estimator, "Thresholded A*", t) for i in valid for t in TAUS]
        )
        taus = {s: select(table, s, estimator, "Thresholded A*") for s in sensors}
    print(f"Sensors: {', '.join(sensors)}; {estimator} estimate; lambda = {risk_weight:g}; "
          f"tau = {', '.join(f'{t:g}' for t in taus.values())}")

    test = load_split(npz, "test", sensors, args.limit)
    attach_estimates(test, estimates)
    rows = []
    for inst in test:
        rows.append(run_classical(inst, "true map", "Oracle A*", 0.0))
        rows.append(run_classical(inst, estimator, "Thresholded A*", taus[inst.sensor]))
        rows.append(run_classical(inst, estimator, "Risk-Aware A*", risk_weight))
    pretrained = load_pretrained_neural_astar(args.pretrained or default_pretrained_checkpoint(repo))
    for sensor in sensors:
        subset = [i for i in test if i.sensor == sensor]
        rows += run_learned(pretrained, "Pretrained Neural A*", subset, estimator, taus[sensor], args.batch_size)
    if trained is not None:
        rows += run_learned(trained, "Risk-Aware Neural A*", test, estimator, None, args.batch_size,
                            setting=risk_weight)
    add_length_vs_oracle(rows)
    summary = summarise(rows)
    planners = [p for p in PLANNERS if any(k[2] == p for k in summary)]

    def group(sensor, planner):
        return next(v for k, v in summary.items() if k[0] == sensor and k[2] == planner)

    n = len(test) // len(sensors)
    print(f"\n{'Sensor':<15} {'Planner':<21} {'Found':>8} {'Safe':>8} {'Length':>7} "
          f"{'vs true':>7} {'Expanded':>9}")
    for sensor in sensors:
        for planner in planners:
            s = group(sensor, planner)
            length = f"{s['mean_length']:7.2f}" if s["mean_length"] else f"{'—':>7}"
            ratio = f"{s['mean_length_vs_oracle']:7.3f}" if s["mean_length_vs_oracle"] else f"{'—':>7}"
            print(f"{sensor:<15} {planner:<21} {s['found']:>4}/{n:<3} {s['safe']:>4}/{n:<3} "
                  f"{length} {ratio} {s['mean_expanded']:9.1f}")

    safe = {(r["map_index"], r["sensor"], r["method"]): r["path_found"] and not r["collision"] for r in rows}
    if trained is not None:
        print("\nPaired with Risk-Aware Neural A* (mazes where only one of the two finished safely):")
        for sensor in sensors:
            for other in planners[:-1]:
                ours = [safe[i, sensor, "Risk-Aware Neural A*"] for i in range(n)]
                theirs = [safe[i, sensor, other] for i in range(n)]
                wins = sum(a and not b for a, b in zip(ours, theirs))
                losses = sum(b and not a for a, b in zip(ours, theirs))
                print(f"  {sensor:<15} vs {other:<21} ours only {wins:>3}, theirs only {losses:>3}, "
                      f"p = {mcnemar_exact(wins, losses):.3g}")

        if trained.risk_weight > 0:
            print("\nWhat the network adds: the same search and risk cost with a constant guidance")
            print(f"{'Sensor':<15} {'Guidance':<12} {'Safe':>8} {'Length':>7} {'Expanded':>9}")
            for guidance in (0.25, 0.5, 1.0):
                const_rows = run_learned(ConstantGuidance(trained, guidance), f"constant {guidance:g}", test,
                                         estimator, None, args.batch_size, setting=guidance)
                const = summarise(const_rows)
                for sensor in sensors:
                    s = next(v for k, v in const.items() if k[0] == sensor)
                    length = f"{s['mean_length']:7.2f}" if s["mean_length"] else f"{'—':>7}"
                    print(f"{sensor:<15} {'constant ' + format(guidance, 'g'):<12} {s['safe']:>4}/{n:<3} "
                          f"{length} {s['mean_expanded']:9.1f}")

    write_csv(out_dir / "held_out_planners.csv", rows)
    print(f"\nSaved per-maze results to {out_dir / 'held_out_planners.csv'}")
    figure_sensor = args.figure_sensor or list(sensors)[-1]
    save_figure(rows, test, figure_sensor, args.figure_maze, taus[figure_sensor], risk_weight,
                estimator, pretrained, trained, out_dir / "held_out_paths_example.png")


def save_figure(rows, test, sensor, figure_maze, tau, risk_weight, estimator, pretrained, trained, path):
    """One test maze, every planner's path on top of Q. Default maze: the first where
    thresholding collides and the risk-aware planners are safe (the typical case)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {(r["map_index"], r["sensor"], r["method"]): r for r in rows}
    best = "Risk-Aware Neural A*" if trained is not None else "Risk-Aware A*"

    def ok(i, planner):
        r = by_key[i.map_index, sensor, planner]
        return r["path_found"] and not r["collision"]

    if figure_maze is None:
        candidates = [i.map_index for i in test if i.sensor == sensor
                      and not ok(i, "Thresholded A*") and ok(i, best)]
        typical = [k for k in candidates if ok(next(i for i in test if i.map_index == k and i.sensor == sensor),
                                               "Risk-Aware A*")]
        figure_maze = (typical or candidates or [0])[0]
    inst = next(i for i in test if i.map_index == figure_maze and i.sensor == sensor)
    q = inst.q[estimator]

    def mask_of(planner):
        if planner == "Thresholded A*":
            p = risk_aware_astar((q >= tau).astype(float), inst.start, inst.goal, 0.0).path
        elif planner == "Risk-Aware A*":
            p = risk_aware_astar(q, inst.start, inst.goal, risk_weight).path
        else:
            model, threshold = (pretrained, tau) if planner == "Pretrained Neural A*" else (trained, None)
            with torch.no_grad():
                if threshold is None:
                    free = torch.from_numpy((1.0 - q).astype(np.float32))[None, None]
                else:
                    free = torch.from_numpy(q < threshold)[None, None].float()
                    free = torch.maximum(free, torch.maximum(inst.start_map, inst.goal_map)[None])
                out = model(free, inst.start_map[None], inst.goal_map[None])
            return out.paths[0, 0].bool().numpy()
        mask = np.zeros_like(inst.truth)
        if p:
            mask[tuple(np.array(p).T)] = True
        return mask

    titles = {"Thresholded A*": f"Thresholded A* (τ = {tau:g})", "Risk-Aware A*": f"Risk-Aware A* (λ = {risk_weight:g})",
              "Pretrained Neural A*": "Pretrained Neural A*", "Risk-Aware Neural A*": "Risk-Aware Neural A*"}
    planners = [p for p in PLANNERS if (inst.map_index, sensor, p) in by_key]
    fig, axes = plt.subplots(1, len(planners), figsize=(3.8 * len(planners), 4.3))
    for ax, name in zip(np.atleast_1d(axes), planners):
        row = by_key[inst.map_index, sensor, name]
        mask = mask_of(name)
        ax.imshow(q, cmap="gray_r", vmin=0, vmax=1)
        walls = np.argwhere(inst.truth)
        ax.scatter(walls[:, 1], walls[:, 0], s=6, marker="s", facecolors="none", edgecolors="#6a4ce2",
                   linewidths=0.5, label="true wall")
        cells = np.argwhere(mask)
        if len(cells):
            ax.scatter(cells[:, 1], cells[:, 0], s=14, marker="s", color="#f47230", label="path")
        hits = np.argwhere(mask & inst.truth)
        if len(hits):
            ax.scatter(hits[:, 1], hits[:, 0], s=60, marker="x", color="#ec4647", linewidths=2, label="collision")
        for cell, marker, size, color, label in ((inst.start, "o", 90, "#00b894", "start"),
                                                 (inst.goal, "*", 260, "#257de0", "goal")):
            ax.scatter([cell[1]], [cell[0]], s=size, marker=marker, color=color, edgecolors="white", label=label)
        outcome = "safe" if row["path_found"] and not row["collision"] else "collides" if row["path_found"] else "no path"
        ax.set_title(f"{titles[name]}\n{outcome}, {row['expanded']} cells expanded", fontsize=10)
        ax.axis("off")
    handles, labels = {}, []
    for ax in np.atleast_1d(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h
                labels.append(l)
    fig.legend([handles[l] for l in labels], labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(f"Test maze {figure_maze}, sensor {sensor} (background: Q, {estimator} estimate)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Saved path figure to {path} (test maze {figure_maze}; pass --figure-maze to choose another)")


if __name__ == "__main__":
    main()

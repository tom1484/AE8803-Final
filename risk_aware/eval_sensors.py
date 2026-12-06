"""Compare classical planners and the pretrained Neural A* across sensors and estimates.

Sensors (what the robot observes; see neural_astar.risk_aware.sensors)
  uniform 5% / 15%  every cell read once, one flip rate, prior 0.25 (the report;
                    validation/test maps match the report's notebook exactly)
  R=12 / R=8        start + 2 random free viewpoints, flip rate 2% -> 20% at
                    range R, cells beyond R unseen (prior = training wall fraction)
  full view         same noise growth, every cell seen

Estimates (how readings become the probability map Q)
  per-cell     Bayes on each cell's own reading, P(M_i | Z_i) (the report)
  neighbours   P(wall | own reading, flip-rate bin, # neighbours read as wall),
               counted on the 800 training mazes (seed 41)

Planners, tuned per (sensor, estimate) on 100 validation mazes (seed 42) and
evaluated once on 100 held-out mazes (seed 43):
  Thresholded A* (tau), Risk-Aware A* (lambda), pretrained Neural A* (tau).
References: Vanilla A* at Neural A*'s tau (cells expanded), Oracle A* on the
true map (path length). Selection maximises collision-free completion, then
prefers the shorter mean path, then the smaller setting.

Usage (from the repository root):
    python risk_aware/eval_sensors.py [--out outputs/sensors] [--sensors uniform range]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch

from neural_astar.planner import NeuralAstar, VanillaAstar
from neural_astar.risk_aware.data import (
    ESTIMATORS,
    Instance,
    attach_estimates,
    dataset_file,
    find_repo,
    fit_neighbour_estimates,
    load_split,
    wall_fraction,
)
from neural_astar.risk_aware.evaluation import (
    LAMBDAS,
    TAUS,
    add_length_vs_oracle,
    estimator_report,
    run_classical,
    run_learned,
    select,
    summarise,
    write_csv,
)
from neural_astar.risk_aware.search import risk_aware_astar
from neural_astar.risk_aware.sensors import select_sensors

REPO = find_repo(Path(__file__).parent)
DEFAULT_CKPT = (
    REPO
    / "model/mazes_032_moore_c8/lightning_logs/version_0/checkpoints/epoch=33-step=272.ckpt"
)
DEFAULT_SENSORS = ("uniform 5%", "uniform 15%", "R=12", "R=8", "full view")
TUNED = ("Thresholded A*", "Risk-Aware A*", "Neural A*")


def load_pretrained(checkpoint_path: Path) -> NeuralAstar:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    weights = {
        k[len("planner.") :]: v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith("planner.")
    }
    model = NeuralAstar(encoder_arch="CNN")
    model.load_state_dict(weights)
    return model.eval()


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


def save_example_figure(instances: List[Instance], test_rows, selected, out_path, sensor):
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
    parser.add_argument("--data", type=Path, default=dataset_file(REPO))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/sensors")
    parser.add_argument("--sensors", nargs="+", default=list(DEFAULT_SENSORS),
                        help="sensor or group names (see neural_astar.risk_aware.sensors)")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="mazes per split (smoke test)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # stable CPU timing

    prior = wall_fraction(args.data)
    sensors = select_sensors(prior, args.sensors)
    print(f"Training wall fraction: {prior:.4f}")
    for name, sensor in sensors.items():
        print(f"  {name}: {sensor}")

    # ---- Fit the neighbour-based estimate on the training mazes --------------
    estimates = fit_neighbour_estimates(args.data, sensors, prior, args.limit)

    neural = load_pretrained(args.checkpoint)
    vanilla = VanillaAstar().eval()

    # ---- Validation: tune tau / lambda per (sensor, estimate) ----------------
    valid = load_split(args.data, "valid", sensors, args.limit)
    attach_estimates(valid, estimates)
    val_rows = []
    for inst in valid:
        for estimator in ESTIMATORS:
            for tau in TAUS:
                val_rows.append(run_classical(inst, estimator, "Thresholded A*", tau))
            for lam in LAMBDAS:
                val_rows.append(run_classical(inst, estimator, "Risk-Aware A*", lam))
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
    test = load_split(args.data, "test", sensors, args.limit)
    attach_estimates(test, estimates)
    test_rows = []
    for inst in test:
        test_rows.append(run_classical(inst, "true map", "Oracle A*", 0.0))
        for estimator in ESTIMATORS:
            chosen = selected[inst.sensor][estimator]
            test_rows.append(run_classical(inst, estimator, "Thresholded A*", chosen["Thresholded A*"]))
            test_rows.append(run_classical(inst, estimator, "Risk-Aware A*", chosen["Risk-Aware A*"]))
    for sensor in sensors:
        subset = [i for i in test if i.sensor == sensor]
        for estimator in ESTIMATORS:
            tau_n = selected[sensor][estimator]["Neural A*"]
            test_rows += run_learned(neural, "Neural A*", subset, estimator, tau_n, args.batch_size)
            test_rows += run_learned(vanilla, "Vanilla A*", subset, estimator, tau_n, args.batch_size)

    add_length_vs_oracle(test_rows)
    test_summary = summarise(test_rows)
    write_csv(args.out / "test_rows.csv", test_rows)
    write_csv(args.out / "test_summary.csv", list(test_summary.values()))

    estimates_report = estimator_report(test, sensors)
    write_csv(args.out / "estimator_quality.csv", estimates_report)

    # ---- Report ----------------------------------------------------------------
    methods = ["Thresholded A*", "Risk-Aware A*", "Neural A*", "Vanilla A*"]
    order = (list(sensors), list(ESTIMATORS) + ["true map"], methods + ["Oracle A*"])
    keys = sorted(
        test_summary,
        key=lambda k: (order[0].index(k[0]), order[1].index(k[1]), order[2].index(k[2])),
    )
    print_detail(test_summary, keys, "HELD-OUT TEST, detail")

    def safe(s, e, m):
        return next(v["safe"] for k, v in test_summary.items() if k[:3] == (s, e, m))

    print(f"\nHELD-OUT TEST: collision-free paths out of {len(test) // len(sensors)}")
    print(
        f"  {'Sensor':<14} | {'Thr/per-cell':>12} {'RA/per-cell':>11} {'NA/per-cell':>11} "
        f"| {'Thr/neigh':>9} {'RA/neigh':>9} {'NA/neigh':>9}"
    )
    for s in sensors:
        print(
            f"  {s:<14} | {safe(s, 'per-cell', 'Thresholded A*'):>12} "
            f"{safe(s, 'per-cell', 'Risk-Aware A*'):>11} {safe(s, 'per-cell', 'Neural A*'):>11} "
            f"| {safe(s, 'neighbours', 'Thresholded A*'):>9} "
            f"{safe(s, 'neighbours', 'Risk-Aware A*'):>9} {safe(s, 'neighbours', 'Neural A*'):>9}"
        )
    print("\nSelected settings:", json.dumps(selected))

    print("\nEstimate quality on held-out cells (lower log-loss is better)")
    print(f"  {'Sensor':<14} {'Estimator':<10} {'LogLoss':>8} {'q missed walls':>15} {'q free cells':>13}")
    for e in estimates_report:
        print(
            f"  {e['sensor']:<14} {e['estimator']:<10} {e['log_loss']:8.4f} "
            f"{fmt(e['mean_q_missed_walls'], '15.3f')} {fmt(e['mean_q_free_cells'], '13.3f')}"
        )

    for sensor in ("R=12", "full view", "uniform 15%"):
        if sensor not in sensors:
            continue
        name = f"example_{sensor.replace(' ', '_').replace('%', 'pct').replace('=', '')}.png"
        index = save_example_figure(test, test_rows, selected, args.out / name, sensor)
        print(f"Example figure ({sensor}): maze {index} -> {args.out / name}")
    print(f"Outputs in {args.out}")


if __name__ == "__main__":
    main()

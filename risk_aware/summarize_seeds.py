"""Summarise Risk-Aware Neural A* over seeds from the per-maze results of evaluate.py.

    python risk_aware/summarize_seeds.py model/risk_aware/<run-s1234> model/risk_aware/<run-s2026> ...
    python risk_aware/summarize_seeds.py <runs of several settings> --figure risk_aware/report/images/seeds.png

Each run folder must hold held_out_planners.csv (directly or under checkpoints/).
Prints, per sensor:
  1. mean ± sd over seeds of collision-free paths, length, length relative to the
     true shortest path, and cells expanded (the baselines do not depend on the seed);
  2. the paired test of each seed against each baseline (mazes only one of the two
     finished safely, exact McNemar p);
  3. length and cells expanded on the mazes where both planners finished safely,
     which compares path quality without rewarding paths that cut through walls.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from neural_astar.risk_aware.evaluation import mcnemar_exact

OURS = "Risk-Aware Neural A*"
BASELINES = ("Thresholded A*", "Risk-Aware A*", "Pretrained Neural A*")
PLANNERS = BASELINES + (OURS,)


def results_file(run: Path) -> Path:
    for path in (run / "held_out_planners.csv", run / "checkpoints" / "held_out_planners.csv"):
        if path.exists():
            return path
    raise SystemExit(f"no held_out_planners.csv in {run}")


def load(run: Path):
    """{(sensor, planner): {maze: row}} for one run, without the oracle rows."""
    rows = defaultdict(dict)
    with open(results_file(run)) as f:
        for r in csv.DictReader(f):
            if r["method"] in PLANNERS:
                r["safe"] = r["path_found"] == "True" and r["collision"] == "False"
                rows[r["sensor"], r["method"]][int(r["map_index"])] = r
    return rows


def per_run_stats(mazes: dict) -> dict:
    found = [r for r in mazes.values() if r["path_found"] == "True"]
    return {
        "safe": sum(r["safe"] for r in mazes.values()),
        "length": mean(float(r["length"]) for r in found),
        "ratio": mean(float(r["length_vs_oracle"]) for r in found),
        "expanded": mean(float(r["expanded"]) for r in mazes.values()),
    }


def spread(values) -> str:
    return f"{mean(values):.1f}" if len(values) < 2 else f"{mean(values):.1f} ± {stdev(values):.1f}"


def summarise(runs):
    loaded = [load(run) for run in runs]
    sensors = list(dict.fromkeys(s for rows in loaded for s, _ in rows))
    summary = {}
    for sensor in sensors:
        with_sensor = [rows for rows in loaded if (sensor, OURS) in rows]
        print(f"\n{sensor}: {len(with_sensor)} runs, 100 test mazes each")
        print(f"  {'Planner':<22} {'safe':>12} {'length':>8} {'vs true':>8} {'expanded':>12}")
        for planner in PLANNERS:
            stats = [per_run_stats(rows[sensor, planner]) for rows in with_sensor]
            summary[sensor, planner] = stats
            seeds_vary = planner == OURS
            show = spread if seeds_vary else (lambda v: f"{mean(v):.1f}")
            print(f"  {planner:<22} {show([s['safe'] for s in stats]):>12} "
                  f"{mean(s['length'] for s in stats):8.1f} {mean(s['ratio'] for s in stats):8.3f} "
                  f"{show([s['expanded'] for s in stats]):>12}")
        print("  Paired, per seed (mazes only ours / only theirs finished safely, exact McNemar p):")
        for base in BASELINES:
            cells = []
            for rows in with_sensor:
                ours, theirs = rows[sensor, OURS], rows[sensor, base]
                wins = sum(ours[i]["safe"] and not theirs[i]["safe"] for i in ours)
                losses = sum(theirs[i]["safe"] and not ours[i]["safe"] for i in ours)
                cells.append(f"{wins} vs {losses} (p = {mcnemar_exact(wins, losses):.2g})")
            print(f"    vs {base:<22} " + ";  ".join(cells))
        print("  On mazes where both finished safely (mean over seeds): length vs true, cells expanded")
        for base in BASELINES:
            n, ratios, expanded = [], defaultdict(list), defaultdict(list)
            for rows in with_sensor:
                ours, theirs = rows[sensor, OURS], rows[sensor, base]
                both = [i for i in ours if ours[i]["safe"] and theirs[i]["safe"]]
                n.append(len(both))
                for name, side in (("base", theirs), ("ours", ours)):
                    ratios[name].append(mean(float(side[i]["length_vs_oracle"]) for i in both))
                    expanded[name].append(mean(float(side[i]["expanded"]) for i in both))
            print(f"    vs {base:<22} {mean(n):5.1f} mazes: length {mean(ratios['base']):.3f} (theirs) "
                  f"vs {mean(ratios['ours']):.3f} (ours); expanded {mean(expanded['base']):5.0f} vs "
                  f"{mean(expanded['ours']):5.0f}")
    return sensors, summary


def figure(sensors, summary, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Categorical slots validated as an adjacent set (scripts/validate_palette.js, light mode)
    colours = {"Thresholded A*": "#f47230", "Risk-Aware A*": "#00b894",
               "Pretrained Neural A*": "#f2a600", OURS: "#257de0"}
    width, gap = 0.2, 0.02
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
    panels = (("safe", "Collision-free paths (of 100)"), ("expanded", "Cells expanded per maze"))
    for ax, (key, title) in zip(axes, panels):
        for k, planner in enumerate(PLANNERS):
            xs = [i + (k - 1.5) * width for i in range(len(sensors))]
            values = [mean(s[key] for s in summary[sensor, planner]) for sensor in sensors]
            errors = None
            if planner == OURS:
                errors = [stdev(s[key] for s in summary[sensor, planner]) for sensor in sensors]
            ax.bar(xs, values, width - gap, color=colours[planner], label=planner, yerr=errors,
                   error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#191919"}, zorder=2)
            if planner == OURS:
                for x, v, e in zip(xs, values, errors):
                    ax.annotate(f"{v:.0f}", (x, v + e), ha="center", va="bottom", fontsize=6.5,
                                color="#191919", xytext=(0, 2), textcoords="offset points")
        ax.set_title(title, fontsize=9, color="#191919")
        ax.set_xticks(range(len(sensors)))
        ax.set_xticklabels([s.replace(" ", "\n", 1) for s in sensors], fontsize=7.5, color="#191919")
        ax.tick_params(axis="y", labelsize=7, colors="#666666")
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
    axes[0].set_ylim(0, 105)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=7.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    print(f"\nSaved {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", help="run folders written by train.py and evaluate.py")
    p.add_argument("--figure", type=Path, default=None, help="also save a bar chart of safety and search effort")
    args = p.parse_args()
    sensors, summary = summarise(args.runs)
    if args.figure:
        figure(sensors, summary, args.figure)


if __name__ == "__main__":
    main()

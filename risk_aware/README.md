# Risk-aware planning (AE 8803 final project)

Path planning on probabilistic occupancy maps: a simulated sensor turns each
true maze into a map Q of wall probabilities, and planners try to reach the goal
without driving into a true wall.

## Layout

| Where | What |
|---|---|
| `src/neural_astar/risk_aware/` | The package: `sensors.py`, `estimators.py` (neighbour estimate), `search.py` (grid A\* with a risk cost), `data.py` (splits and seeds), `evaluation.py` (run, score, tune) |
| `risk_aware/eval_sensors.py` | Classical planners and the pretrained Neural A\* across sensors and estimates |
| `risk_aware/notebooks/experiments.ipynb` | The report's experiments (Parts 2–6) and the new sensors and estimate (Part 7) |
| `tests/test_risk_aware.py` | Tests, including exact reproduction of the report's numbers |
| `presentation/` | Talk draft and a plain-language explainer |

`notebooks/example.ipynb` is the upstream demo, unchanged.

## Setup

```bash
git submodule update --init      # planning-datasets
pip install -e ".[dev]"          # PyTorch 1.12.1, as the repo pins
pytest tests/
```

Run scripts from the repository root. Outputs go to `outputs/` (ignored by git).

## Sensor comparison

```bash
python risk_aware/eval_sensors.py                  # about 2 minutes on a laptop CPU
python risk_aware/eval_sensors.py --sensors uniform --limit 10   # quick check
```

Fits the neighbour estimate on the 800 training mazes (seed 41), tunes τ and λ
per sensor and estimate on 100 validation mazes (seed 42), and evaluates once
on 100 test mazes (seed 43). Collision-free paths out of 100:

| Sensor | Thresholded, per-cell | Risk-Aware, per-cell | Thresholded, neighbours | Risk-Aware, neighbours |
|---|---|---|---|---|
| uniform 5% | 71 | 70 | 70 | **93** |
| uniform 15% | 42 | 41 | 44 | **65** |
| full view | 41 | 38 | 44 | **61** |
| R=12 | 32 | 29 | 31 | **41** |
| R=8 | 23 | 17 | 20 | 19 |

Why the report found no benefit, and what fixed it: `presentation/explainer.md`.

## Conventions

- `truth` arrays use True = wall; the dataset itself uses 1 = free.
- Start and goal are known free (q = 0).
- A path is safe if it was found and none of its cells is a true wall. Neural
  planners return a path mask; collisions are counted on the whole mask.
- Sensors with the same `stream` share one random generator per split, which
  keeps the uniform sensors' maps identical to the report notebook's.

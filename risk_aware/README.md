# Risk-aware planning (AE 8803 final project)

Path planning on probabilistic occupancy maps: a simulated sensor turns each
true maze into a map Q of wall probabilities, and planners try to reach the goal
without driving into a true wall.

## Layout

| Where | What |
|---|---|
| `src/neural_astar/risk_aware/` | The package: `sensors.py`, `estimators.py` (neighbour estimate), `search.py` (grid A\* with a risk cost), `data.py` (splits and seeds), `evaluation.py` (run, score, tune), `model.py` (Risk-Aware Neural A\*), `training.py` |
| `risk_aware/train.py` | Train Risk-Aware Neural A\* |
| `risk_aware/evaluate.py` | Risk-Aware Neural A\* against the classical planners and the pretrained Neural A\* |
| `risk_aware/eval_sensors.py` | Classical planners and the pretrained Neural A\* across sensors and estimates |
| `risk_aware/summarize_seeds.py` | Mean ± sd over seeds, paired tests and a figure from `evaluate.py`'s per-maze results |
| `risk_aware/figures/` | Figures for the report and talk |
| `risk_aware/report.tex` | The final report (IEEE format; `references.bib` next to it) |
| `risk_aware/notebooks/experiments.ipynb` | The report's experiments (Parts 2–6) and the new sensors and estimate (Part 7) |
| `tests/test_risk_aware.py` | Tests, including exact reproduction of the report's and the first training run's baselines |
| `presentation/` | Talk drafts (`draft_v2.md` has the complete results) and a plain-language explainer |

`notebooks/example.ipynb` is the upstream demo, unchanged.

## Setup

```bash
git submodule update --init planning-datasets
pip install -e ".[dev]"          # PyTorch 1.12.1, as the repo pins
pytest tests/                    # about 10 s
```

Run scripts from the repository root. Outputs go to `outputs/` and `model/risk_aware/`.

## Data and sensors

Every split is read with fixed seeds: train 800 mazes (seed 41), validation 100
(seed 42), test 100 (seed 43). The test split is used once, for final numbers.

| Group | Sensors | What makes q vary between cells | Origin |
|---|---|---|---|
| `uniform` | `uniform 5%`, `uniform 15%` | Nothing: one reading per cell at one flip rate, so q has two values | The report |
| `multi-look` | `multi-look 5%`, `multi-look 15%` | Each cell is read 1–5 times; cells read more often get more confident q | The first training run ("v2") |
| `range` | `full view`, `R=12`, `R=8` | Flip rate grows from 2% to 20% with distance from 3 viewpoints; R=12 and R=8 don't see far cells | The sensor study |

Two estimates turn readings into Q: `per-cell` (Bayes on the cell's own
readings, as in the report) and `neighbours` (P(wall | own reading, flip-rate
bin, number of the 8 neighbours read as wall), counted on the training mazes).
The neighbour estimate is not defined for the multi-look sensor.

## Sensor comparison (classical planners)

```bash
python risk_aware/eval_sensors.py                  # about 2 minutes on a laptop CPU
python risk_aware/eval_sensors.py --sensors uniform --limit 10   # quick check
```

Tunes τ and λ per sensor and estimate on validation, then evaluates once on
test. Collision-free paths out of 100:

| Sensor | Thresholded, per-cell | Risk-Aware, per-cell | Thresholded, neighbours | Risk-Aware, neighbours |
|---|---|---|---|---|
| uniform 5% | 71 | 70 | 70 | **93** |
| uniform 15% | 42 | 41 | 44 | **65** |
| full view | 41 | 38 | 44 | **61** |
| R=12 | 32 | 29 | 31 | **41** |
| R=8 | 23 | 17 | 20 | 19 |

Why the report found no benefit, and what fixed it: `presentation/explainer.md`.

**What matters is whether Q separates missed walls from free cells.** The
neighbour estimate does it from context. The multi-look sensor does it per
cell: with it, Risk-Aware A\* already beats a threshold using per-cell
probabilities alone (79 vs 69 at 15% noise, 10 mazes to 0, p = 0.002; 97 vs 96
at 5%). The distance-based sensor does not: a missed wall and a free cell at the
same distance get the same q.

## Risk-Aware Neural A\*

**Model** (`model.py`). The input is 1 − Q plus the start and goal. The search
cost of a cell is learned guidance from the upstream CNN encoder (between 0 and
1) plus the risk cost min(λ · −log(1 − q), 100). No cell is a hard wall; the cap
only keeps the differentiable A\*'s exp(−f) node selection from underflowing.

**Training** (`training.py`). Targets are the paths classical risk-aware A\*
finds on the same Q with the same λ. The loss is the upstream recipe: L1 between
the cells the search expands and the target path. RMSprop at 1e-3, batches of
100, Tmax 0.25, 50 epochs. Every epoch uses all 800 training mazes with new
start cells and new sensor noise (one sensor of the chosen set at random per
maze). The checkpoint with the lowest validation loss is kept.

```bash
# The first run's settings: multi-look sensors, per-cell estimate, lambda 200
python risk_aware/train.py

# New settings, e.g. uniform sensors with the neighbour estimate
python risk_aware/train.py --sensors uniform --estimator neighbours --risk-weight 1000

# Ablation: learned cost only, no risk term in the planner (same targets)
python risk_aware/train.py --no-risk-in-planner

# Rented GPU: write to a synced folder, pick up after an interruption
python risk_aware/train.py --device cuda --out-dir /path/to/checkpoints/run1 --resume

# Smoke test (seconds)
python risk_aware/train.py --limit 4 --epochs 1 --batch-size 4 --out-dir /tmp/smoke
```

Each run writes to `--out-dir` (default `model/risk_aware/<run name>/`):
`best.pt` (lowest validation loss), `last.pt` (latest epoch with optimizer and
random states), `log.csv` (one row per epoch, rewritten every epoch) and
`config.json`. Files are written atomically. `--resume` continues from
`last.pt` and gives exactly the same weights as an uninterrupted run (tested).
It refuses if the settings differ.

**Evaluation.**

```bash
python risk_aware/evaluate.py --checkpoint model/risk_aware/<run>/best.pt
python risk_aware/evaluate.py --sensors multi-look --risk-weight 200   # baselines only, no checkpoint
```

Runs Thresholded A\*, Risk-Aware A\*, the pretrained Neural A\* and the trained
model on the test mazes. Prints collision-free counts, path length (also
relative to the true shortest path), cells expanded, paired tests against the
trained model, and a check of what the network adds (the same search with a
constant instead of the network). Sensors, estimate and λ default to the
checkpoint's; τ is tuned per sensor on validation unless `--tau` is given.
Writes `held_out_planners.csv` and `held_out_paths_example.png` next to the
checkpoint.

### Results over 3 seeds (Dec 6)

Two settings, each trained with seeds 1234, 2026 and 4321 on an RTX 3060
(PyTorch 2.5.1, 50 epochs, 6–12 s per epoch) and evaluated on a laptop CPU
(PyTorch 1.12.1). Every run uses the best-validation checkpoint (epochs 38, 19,
41 and 38, 34, 37). Both settings were chosen on validation; the test mazes were
used once.

| Setting | Sensors | Estimate | λ | τ (thresholded A\*) |
|---|---|---|---|---|
| Multi-look (the first run's setting) | multi-look 5% / 15% | per-cell | 200 | 0.01 / 0.03 |
| Uniform + neighbours (both fixes of `presentation/explainer.md`) | uniform 5% / 15% | neighbours | 1000 | 0.05 / 0.05 |

Collision-free paths out of 100 test mazes, with cells expanded in brackets.
Risk-Aware Neural A\* (RANA) is the mean ± sd over seeds; the baselines do not
depend on the seed.

| Sensor | Thresholded A\* | Risk-Aware A\* | Pretrained Neural A\* | **RANA** |
|---|---|---|---|---|
| multi-look 5% | 96 (207) | 97 (216) | 91 (73) | **97** (79 ± 2) |
| multi-look 15% | 69 (182) | 79 (293) | 64 (70) | **83 ± 2** (125 ± 3) |
| uniform 5%, neighbours | 70 (189) | 93 (271) | 66 (62) | **93** (206 ± 2) |
| uniform 15%, neighbours | 44 (145) | 65 (481) | 24 (61) | **66** (515 ± 1) |

![Collision-free paths and cells expanded](figures/seeds_safety_and_search.png)

Paired tests, per seed: mazes where only RANA / only the baseline finished
safely, exact McNemar p.

| Sensor | vs Thresholded A\* | vs Risk-Aware A\* | vs Pretrained Neural A\* |
|---|---|---|---|
| multi-look 5% | 1 vs 0 (p = 1) | 0 vs 0 | 6 vs 0 (p = 0.03) |
| multi-look 15% | 13–16 vs 0–1 (p ≤ 0.001) | 5–7 vs 1–3 (p = 0.07–0.51) | 18–21 vs 0–1 (p < 0.001) |
| uniform 5%, neighbours | 23 vs 0 (p < 10⁻⁶) | 0 vs 0 | 29 vs 2 (p < 10⁻⁶) |
| uniform 15%, neighbours | 25 vs 3 (p < 10⁻⁴) | 2–3 vs 1–2 (p = 1) | 43 vs 1 (p < 10⁻¹¹) |

- **Safety.** RANA is safer than thresholded A\* (3 of 4 sensors; a tie at
  multi-look 5%) and than the pretrained Neural A\* (all 4, every seed). It ties
  classical risk-aware A\*: the 83 vs 79 at multi-look 15% is not significant.
- **Search effort.** With the multi-look sensor, RANA expands 2.3–2.7× fewer cells
  than risk-aware A\* (79 vs 216, 125 vs 293), close to the pretrained Neural
  A\*. With the neighbour estimate the saving mostly disappears (206 vs 271 at 5%)
  or reverses (515 vs 481 at 15%).
- **Path length.** On the mazes where both were safe, RANA's paths are 12–21%
  longer than the true shortest path, against 4–18% for risk-aware A\*
  (multi-look 15%: 1.19 vs 1.13; uniform 15%: 1.21 vs 1.18). Thresholded A\* is
  within 2% of the shortest path when it is safe, but its average over all
  mazes is below 1 because many of its paths cut through walls.

**What the network adds** (`evaluate.py` runs the same search and risk cost with
a constant in place of the network; safe, cells expanded):

| Sensor | RANA | Constant 1 | Constant 0.25 |
|---|---|---|---|
| multi-look 5% | 97, 79 | 97, 189 | 95, 92 |
| multi-look 15% | 83, 125 | 80, 273 | 79, 129 |
| uniform 5%, neighbours | 93, 206 | 93, 273 | 93, 211 |
| uniform 15%, neighbours | 66, 515 | 65, 546 | 65, 518 |

With the multi-look sensor the network does the saving: it needs less than half
the cells of a constant 1 at the same safety, and against a constant 0.25 it is
slightly safer (97 / 83 vs 95 / 79) with as few or fewer cells. With the
neighbour estimate a constant does as well. The reason is the size of the risk cost.
Guidance is at most 1 per cell, while the risk cost of a truly free cell has a
median of 0.0 / 0.75 (multi-look 5% / 15%, λ = 200) but 1.7 / 26 (uniform 5% /
15% with neighbours, λ = 1000). When the risk cost is that large, the search is
driven by it and the guidance cannot steer.

```bash
for seed in 1234 2026 4321; do
  python risk_aware/train.py --seed $seed --out-dir model/risk_aware/ml-s$seed
  python risk_aware/train.py --sensors uniform --estimator neighbours --risk-weight 1000 \
      --seed $seed --out-dir model/risk_aware/uni-nb-s$seed
done
for run in model/risk_aware/{ml,uni-nb}-s*; do
  python risk_aware/evaluate.py --checkpoint $run/best.pt > $run/eval.log
done
python risk_aware/summarize_seeds.py model/risk_aware/{ml,uni-nb}-s* \
    --figure risk_aware/figures/seeds_safety_and_search.png
```

The runs (checkpoints, logs, `eval.log`, per-maze results) are in the bucket under
`experiments/20261206-061123-ml-s1234`, `20261206-061732-ml-s2026`,
`20261206-064829-ml-s4321-resumed` (resumed after an interruption; resuming is
exact), `20261206-074742-uni-nb-s1234`, `20261206-075554-uni-nb-s2026` and
`20261206-080607-uni-nb-s4321`.

### First training run (Dec 5)

Settings: multi-look sensors, per-cell estimate, λ = 200, seed 1234, PyTorch
1.12.1 on CPU, τ = 0.05. Results as reported with that run (the checkpoint is
not in the repository). Out of 100 test mazes:

| Planner | 5%: safe | length | cells expanded | 15%: safe | length | cells expanded |
|---|---|---|---|---|---|---|
| Thresholded A\* (τ = 0.05) | 96 | 35.4 | 207 | 69 | 33.7 | 182 |
| Risk-Aware A\* (λ = 200) | 97 | 36.5 | 216 | 79 | 37.7 | 293 |
| Pretrained Neural A\* | 91 | 39.6 | 73 | 64 | 38.6 | 70 |
| **Risk-Aware Neural A\*** | **97** | **39.0** | **84** | **81** | **40.0** | **132** |
| Ablation: learned costs only | 93 | 38.2 | 109 | 79 | 38.6 | 85 |

- As safe as classical risk-aware A\* (paired: 0 vs 0 mazes at 5%, 2 vs 0 at 15%,
  p = 0.5), and safer than pretrained Neural A\* (6 vs 0, p = 0.03; 17 vs 0,
  p < 0.001) and than thresholded A\* at 15% (12 vs 0, p < 0.001).
- It expands about half as many cells as classical risk-aware A\*, with paths
  about 7% longer.
- A constant of 1 in place of the network gives the same length and safety but
  expands more than twice as many cells (189 / 273), so the network does the
  saving. A constant of 0.25 expands about as few (92 / 129) but finds longer,
  slightly less safe paths.
- The ablation is unstable: between epochs 10 and 50 its validation safety moved
  between 59% and 88% (5% noise) and 43% and 68% (15%). The default model stayed
  within 94–97% and 71–74%.
- A second seed (2026, best epoch 36) gave 97 / 82 safe, paths 39.3 / 40.8, 79 /
  122 cells expanded. The 3-seed results above supersede this run.

How this run relates to the code here: the integrated code reproduces that
run's validation and test maps, first-epoch training data and targets, initial
weights and first-batch loss bit for bit, and every classical and pretrained row
above (tested). The trained-model rows have not been re-run here.

### Training on a rented GPU (ml-infra)

The repo is set up for ml-infra (the `gpu` command): disposable Vast.ai instances, code
sync, training in tmux, checkpoints in Google Cloud Storage. The files: `mlinfra.yaml`
(settings), `infra/init.sh` (instance setup), `infra/requirements.txt`, `infra/check.sh`
(a one-epoch CUDA test inside `gpu-check`) and `.syncignore`.

- **ml-infra version.** ml-infra is pinned as a submodule, `infra/ml-infra` (a private
  repo: ask for access). Get it with `git submodule update --init infra/ml-infra`, and
  install `gpu` once with `uv tool install --editable infra/ml-infra`. Inside this repo
  any installed `gpu` runs the pinned copy (`gpu doctor` shows which). To update the
  pin: `git -C infra/ml-infra pull`, test, then commit `infra/ml-infra`.
- **Accounts.** Instances bill the synesthesia Vast team (key in
  `~/.config/mlinfra/vast-synesthesia.key`). Checkpoints go to the synesthesia bucket
  under this project's own prefix, `gs://dml-final-512920-mlinfra/ae8803-final/`.
- **Image.** Stock PyTorch 2.5.1 / CUDA 12.1 / Python 3.11. `PYTHONPATH` points at
  `src/`, and the other packages come from `infra/requirements.txt`. The pretrained
  Neural A\* (`*.ckpt` files are never synced) comes from the bucket and is linked to its
  usual path, so the evaluation scripts work on the instance too.
- **Sync.** Code, tests and the one maze file (1.6 MB) go to the instance. The other
  planning datasets, PDFs and local results stay home.

```bash
gpu launch ae1          # rent the cheapest matching GPU (shows the price first), set it up, copy the code
gpu ssh ae1 gpu-check   # driver, packages, and one tiny training epoch on CUDA
gpu ssh ae1             # then, on the instance:
train --name ml-s1234 --ckpt-auto 300 -- python risk_aware/train.py --device cuda --out-dir {CKPT_DIR}
```

`{CKPT_DIR}` is `/workspace/checkpoints/<RUN>`, where `<RUN>` looks like
`20261206-153000-ml-s1234`. `--ckpt-auto 300` uploads `best.pt`, `last.pt`, `log.csv` and
`config.json` every 5 minutes and once more at the end. The console log goes to
`/workspace/outputs/<RUN>/logs/train.log`, uploaded with them. `train ls`, `train attach`
(detach with Ctrl-b d) and `ckpt status` show progress.

Several runs in a row, then stop the instance (disk kept, about $0.03/hr):

```bash
cat > /workspace/runtime/seeds.jobs <<'JOBS'
ml-s1234 python risk_aware/train.py --device cuda --seed 1234 --out-dir {CKPT_DIR}
ml-s2026 python risk_aware/train.py --device cuda --seed 2026 --out-dir {CKPT_DIR}
JOBS
queue --name seeds --ckpt-auto 300 --stop-instance /workspace/runtime/seeds.jobs
```

Results home, then evaluate (on a laptop CPU this takes a few minutes):

```bash
gcloud storage cp -r gs://dml-final-512920-mlinfra/ae8803-final/experiments/<RUN> model/risk_aware/
python risk_aware/evaluate.py --checkpoint model/risk_aware/<RUN>/checkpoints/best.pt
```

Or on the instance:
`train --name eval-s1234 -- python risk_aware/evaluate.py --checkpoint /workspace/checkpoints/<RUN>/best.pt --out-dir {OUT_DIR}/artifacts`.

**After an interruption.** If the instance survived (for example, it was stopped and
started), start a new run that continues the old one. Pass the same settings as before;
a mismatch is refused:

```bash
train --name ml-s1234-cont --ckpt-auto 300 -- python risk_aware/train.py --device cuda \
  --out-dir {CKPT_DIR} --resume-from /workspace/checkpoints/<RUN>
```

On a new instance, `ckpt pull <RUN>` first. The continued run produces the same weights
as an uninterrupted one (tested on CPU).

**Finish** with `gpu destroy ae1` once `ckpt status` shows everything uploaded.

### Running on other machines

- **PyTorch version.** The repo pins PyTorch 1.12.1 locally; GPU instances run
  2.5.1. Training gives the same results on both: identical first-batch loss, gradients
  within 1e-6, and the same validation losses to 6 decimals over 4 small epochs. All
  tests pass on 1.12.1, 2.5.1 and 2.15. On PyTorch 2.15 (and possibly earlier 2.x),
  `torch.clamp` has a zero gradient exactly at its limits. The differentiable A\* clamps
  its search history to exactly 0 or 1 every step, so the whole planner passes no
  gradient and training learns nothing (measured: gradient exactly 0).
  `fix_planner_gradients()` restores the 1.12 behaviour inside the planner module.
  On 2.15 this gives the same gradients and losses as on 2.5.1, and on versions
  without the problem it does nothing. Training also stops with an error if no
  gradient reaches the network.
- **Where time goes.** Target paths come from pure-Python A\* on the CPU, 800
  per epoch. On a GPU this probably dominates the epoch time.
- Training is sensitive to floating-point details, so expect small differences
  on other hardware. The classical rows always match exactly.

## Conventions

- `truth` arrays use True = wall; the dataset itself uses 1 = free.
- Start and goal are known free (q = 0).
- A path is safe if it was found and none of its cells is a true wall. Neural
  planners return a path mask; collisions are counted on the whole mask.
- Sensors with the same `stream` share one random generator per split, which
  keeps the uniform sensors' maps identical to the report notebook's and the
  multi-look sensors' maps identical to the first training run's.

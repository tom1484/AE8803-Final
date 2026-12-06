# Presentation draft v1: Risk-Aware Neural A* (Dec 7, ~5 min)

## ⚠ Core issue: two simplifications leave risk-aware planning nothing to work with

> **Bottom line (Dec 5):** the decisive fix is Problem 2. With probabilities
> that use neighbouring readings, risk-aware A* beats a tuned threshold even on
> the original uniform sensor: 93 vs 71 collision-free at 5% noise and 65 vs 42
> at 15% (held-out, out of 100). Its paths are about 11% longer than the true
> shortest path. Two things are needed together: the better probabilities and a
> planner that prices them. Thresholding the better probabilities gives nothing,
> and risk-aware A* with per-cell probabilities gives nothing. Fixing Problem 1
> alone (the range-limited sensor) also gives nothing. That sensor adds realism,
> and with short range it limits the gain. See "Combined experiment" below.

The current setup (report Section V.A; Parts 3–6 of
`risk_aware/notebooks/experiments.ipynb`) makes two
simplifications. The report states both but never justifies them, and both
depart from its own formulation:

- Section II defines q_i = P(M_i = 1 | Z), conditioned on the whole observation Z.
- Section III promises "noisy and incomplete sensor observations at different
  uncertainty levels η".

Together, the two simplifications make q take only two values on any map:

| Noise | Cell read as occupied | Cell read as free |
|---|---|---|
| 5% | 0.86 | 0.017 |
| 15% | 0.65 | 0.056 |

So Q carries exactly the same information as the thresholded map. The
risk-aware cost charges every cell read as free the same risk, and a tuned
threshold does as well on the held-out mazes: 71 vs 69 collision-free at 5%
noise, and 42 vs 42 at 15%. Fixing either problem alone makes q vary from cell
to cell.

### Problem 1: constant uncertainty (sensor model)

- Every cell is observed, and every reading is flipped at one fixed rate (5% or
  15%). So every cell is exactly as uncertain as every other cell.
- On a real robot, uncertainty varies: noise grows with range, and some cells are
  never seen. That variation is what makes some routes riskier than others.
- **Fix tested (Dec 5):** a sensor with limited range, scanned from a few
  viewpoints, whose noise grows with distance. Cells out of range stay unknown,
  at the prior. **Result: not enough on its own.** Risk-aware A* still did not
  beat a tuned threshold; see "Range-limited sensor experiment" below.
- A related unjustified choice: the prior is 0.25, but walls make up 10.7% of
  cells in the training mazes. With the uniform sensor this only shifts the two q
  values, but it means q is not calibrated.

### Problem 2: simplified Bayes rule (estimator)

- q_i is computed from cell i's own reading only, P(M_i | Z_i), not from the
  whole observation, P(M_i | Z).
- This throws away spatial evidence. A missed wall usually shows up as a gap in
  a line of wall readings, while truly free cells sit in open space. On the 5%
  test mazes, 45% of truly free cells read as free have no neighbour read as
  occupied; for missed walls the figure is 0%.
- **Fix tested (Dec 5):** a probability that also uses how many of a cell's 8
  neighbours read as occupied, counted on the training mazes. **Result: it works
  with risk-aware A*.** See "Combined experiment" below. This supersedes the
  scratch check in `presentation/context_check.py`.
- This is where learning naturally fits: a CNN estimates P(wall | neighbourhood)
  and passes it to a classical risk-aware planner.

### Range-limited sensor experiment (Dec 5)

Code: `src/neural_astar/risk_aware/` (`sensors.py`, `search.py`); the numbers
below are the per-cell rows of `risk_aware/eval_sensors.py`. Tests are in
`tests/test_risk_aware.py`; they also reproduce the report notebook's
71/69/42/42 numbers.

- **Sensor:** scans from 3 viewpoints, the start plus 2 random free cells. The
  flip rate grows from 2% at a viewpoint to 20% at range R. Cells beyond R keep
  the prior, set to the training wall fraction of 0.107. The "full view"
  condition is an ablation: noise still grows with distance, but every cell is
  seen.
- **Protocol:** τ and λ tuned per condition on 100 validation mazes (seed 42),
  then one run on 100 held-out mazes (seed 43). Each condition has its own random
  stream. Risk-Aware Neural A* has not been trained on this sensor yet.

Collision-free paths on the held-out mazes (out of 100):

| Condition | Share of cells seen | Thresholded A* | Risk-Aware A* | Neural A* | Vanilla A* (reference) |
|---|---|---|---|---|---|
| R = 12 | 64% | **32** (τ=0.15) | 29 (λ=20) | 22 | 25 |
| R = 8 | 39% | **23** | 17 | 13 | 21 |
| Full view | 100% | **41** (τ=0.03) | 38 (λ=10) | 23 | 31 |

Findings:

1. **Making uncertainty vary did not let risk-aware A* win.** It loses or ties
   in all three conditions, even when every cell is seen. Differences of about 5
   mazes are within noise.
2. **Why: the planner looks for shortcuts, and missed walls are shortcuts.**
   Thresholded and risk-aware paths come out 7–11% shorter than the true
   shortest path, which is only possible by cutting through walls. A wall cell
   misread as free gets a small q (≤ 0.03), the same as any truly free cell at
   that range. So both planners take the shortcut. To flag a gap in a wall line
   as suspicious, the estimator has to use neighbouring cells. That is
   Problem 2, which is now the main lever.
3. **Unseen cells repeat Problem 1.** All unseen cells share the prior.
   Risk-aware A* avoids them (5.0 vs 6.6 unseen cells per path at R=12), but
   that only moves its collisions onto misread cells it has seen. With full
   view, every collision is in a seen cell.
4. **Neural A* still needs far less search.** It expands 31–48% fewer cells
   than Vanilla A*. But it has the fewest collision-free paths and the longest
   paths. It was also no faster on a single CPU thread here (about 3.2 vs 3.3 ms
   per maze).

### Combined experiment (Dec 5): both fixes together

Code: `risk_aware/eval_sensors.py` and `src/neural_astar/risk_aware/estimators.py`.
Outputs go to `outputs/sensors/`; the script runs in about 2 minutes on CPU.

- **Setup:** every sensor is paired with both estimators, on identical readings.
  The per-cell estimator is the report's rule. The neighbours estimator gives
  P(wall | own reading, flip-rate bin, number of the 8 neighbours read as
  occupied), counted on the 800 training mazes. τ and λ are tuned per sensor
  and estimator on validation, then each planner runs once on the 100 held-out
  mazes.
- **Reproduction check:** the uniform-sensor maps are identical to the
  notebook's, and the per-cell rows reproduce the report (71/42 for the
  threshold).

Collision-free paths on the held-out mazes (out of 100):

| Sensor | Threshold, per-cell | Risk-aware, per-cell | Threshold, neighbours | **Risk-aware, neighbours** | Neural A*, neighbours |
|---|---|---|---|---|---|
| uniform 5% | 71 | 70 | 70 | **93** | 66 |
| uniform 15% | 42 | 41 | 44 | **65** | 24 |
| R = 12 | 32 | 29 | 31 | **41** | 20 |
| R = 8 | 23 | 17 | 20 | 19 | 16 |
| full view | 41 | 38 | 44 | **61** | 35 |

Paired comparison of risk-aware with neighbours against the tuned threshold
with per-cell probabilities, on the same mazes. Wins and losses count mazes
where one planner reached the goal safely and the other did not:

| Sensor | Wins / losses | Exact two-sided p (McNemar) |
|---|---|---|
| uniform 5% | 22 / 0 | < 10⁻⁶ |
| uniform 15% | 25 / 2 | ≈ 10⁻⁵ |
| full view | 23 / 3 | ≈ 10⁻⁴ |
| R = 12 | 14 / 5 | 0.06 |
| R = 8 | 7 / 11 | 0.48 |

Findings:

1. **Both ingredients are needed.** Better probabilities with a threshold give
   nothing (70, 44, 31, 20, 44). Risk-aware cost with per-cell probabilities
   gives nothing either. Only the combination wins.
2. **Why thresholding the better probabilities fails:** a missed wall now gets
   q ≈ 0.03–0.04 instead of the same value as a free cell. That is still far too
   low to block without also blocking free cells next to walls, which share
   similar neighbourhoods. A graded cost instead lets the planner prefer routes
   whose cells are collectively safer.
3. **The estimator itself is better** on every sensor (lower log-loss). Missed
   walls get 2–5× the probability of truly free cells (for example 0.029 vs
   0.006 at uniform 5%). The per-cell rule gives them the same value.
4. **The cost:** paths are 11–12% longer than the true shortest path. The
   threshold's paths are 3–11% shorter than it, because they cut through walls.
   The search expands 2–5× more cells (271–719 vs 140–190), at about 1–2 ms per
   maze.
5. **R = 8 shows no gain.** About 61% of each maze is unseen, most collisions
   hit unseen walls, and neighbours carry no information there. One-shot plans
   cannot avoid walls nobody has seen; that would need replanning.
6. **Pretrained Neural A* does not benefit.** It plans on a thresholded map, so
   it inherits the threshold's limitation.

Caveats:
- λ = 1000 is the largest value tried and was selected for three sensors.
- One noise draw per maze.
- The range-sensor settings (3 viewpoints, R = 8/12, 2–20% noise) are our own
  choices.
- The neighbour estimator is a counted lookup table (a simple learned baseline),
  not a neural network.

**What this means for Risk-Aware Neural A\*:**
- Train and evaluate it on these sensors, with the raw readings or Q plus the
  observed mask as input.
- The baseline it must beat is now risk-aware A* with neighbour-based
  probabilities: 93 / 65 / 41 / 19 / 61. The per-cell threshold is no longer
  the bar.
- A CNN encoder could learn a richer version of the neighbour table, which is
  the natural "learning inside a classical method" story.

### Consequence for this draft

Slides 4–6 should be rebuilt around this 2×2 result: sensor fix × estimator fix
× planner. The current slide 4 claim "no planner can tell them apart" is wrong.
The slide 5 expectation that Risk-Aware Neural A* would "match" Neural A* is
also outdated; the right comparison is against the risk-aware-with-neighbours
baseline. Qualitative figure for the talk: `outputs/sensors/example_full_view.png`
(per-cell probabilities vs neighbour-based probabilities, with the risk-aware
path on each).

---

> Status: draft v1, text only. Slides 4–6 need revision; see the core issue above.

Grading: clarity, the evidence shown, and answers to questions.
Plan: 6 slides, about 720 spoken words (about 4:45 at a normal pace).

---

## Slide 1: Problem (0:00–0:30)

**On the slide**
- Title: *Risk-Aware Neural A\*: Path Planning on Probabilistic Maps*
- Team Pathfinders: Hsuan-Pin Chen, Yerin Kim, Chu-Rong Chen, Joshua Pike
- Robots plan on noisy maps: each cell has a probability of being occupied, not a plain wall or no wall
- Neural A* [Yonetani et al., ICML '21] learns a cost map that speeds up A*, but it needs a blocked-or-free map
- Question: does planning on the probabilities (and learning from them) reduce collisions?
- Visual: three small panels of the same maze: the true map, the noisy probability map, and the thresholded map

**Script**
> Grid planners like A* assume we know exactly which cells are blocked. A real
> robot doesn't. Its sensors are noisy, so what it actually has is a probability
> that each cell is occupied. Neural A* learns a cost map that makes A* expand far
> fewer cells, but it still needs a blocked-or-free map, so the uncertainty gets
> thresholded away before planning. Our question: if the planner keeps the
> probabilities, and if Neural A* learns from them, does the robot collide less?

## Slide 2: Method (0:30–1:25)

**Title:** Risk-aware cost = path length + λ · (−log P(path is clear))

**On the slide**
- Thresholded planner: block every cell with q ≥ τ, then take the shortest path
- Risk-aware planner: J(P) = L(P) + λ Σ −log(1 − qᵢ)
- Toy figure (notebook cell 9–11 map):
  - The direct gap has q = 0.45. That route is clear with probability 45% and is 22.0 long.
  - The upper gap route is clear with probability 81% and is 28.6 long.
  - With λ ≥ 12 the planner takes the detour.

**Script**
> Each cell holds q, the probability it's occupied given the sensor reading. The
> usual approach blocks every cell with q above a threshold τ and takes the
> shortest path through what's left. Our risk-aware cost keeps the probabilities:
> path length plus λ times the sum of minus log of one minus q. That sum is minus
> the log of the probability that every cell on the path is free. So λ trades
> distance against the chance of getting through, and because the cost is
> additive, plain A* still finds the optimal path. On this toy wall, the direct
> gap is uncertain. That route is clear with probability 45%. The detour is clear
> with probability 81%, at 6.6 grid units longer. From λ = 12 up, the planner
> takes the detour.

## Slide 3: Experiment design (1:25–2:15)

**Title:** Four planners, tuned on validation, tested on 100 held-out mazes

**On the slide**
- A 2×2 grid of the four planners:

  |  | Thresholded map (τ) | Probabilities (λ) |
  |---|---|---|
  | Classical | Thresholded A* | Risk-Aware A* |
  | Learned | Neural A* | **Risk-Aware Neural A\*** |

- Data: 32×32 mazes from the Neural A* paper
- Sensor model: each cell flipped with probability 5% or 15%, then Bayes' rule turns the reading into a probability
- Tuning on 100 validation mazes: τ ∈ {0.005, 0.4, 0.5}, λ ∈ {0, 5, 10, 12, 20}, which selected τ = 0.4 and λ = 12
- Metric: collision-free completion, meaning the path never touches a real obstacle

**Script**
> We compare four planners: classical A* or Neural A*, each run on either a
> thresholded map or the probabilities. The fourth, Risk-Aware Neural A*, feeds
> the probability map straight into the Neural A* encoder and trains on
> risk-aware paths. We use the Neural A* paper's 32-by-32 mazes. To simulate a
> noisy sensor, we flip each cell's true value with probability 5% or 15%, then
> convert the reading to a probability with Bayes' rule. To keep the baseline
> fair, we tuned τ and λ on 100 validation mazes and tested once on 100 held-out
> mazes, with every planner seeing the same noisy map. A path counts only if it
> never touches a real obstacle.

## Slide 4: Classical result (2:15–3:25)

**Title:** Keeping the probabilities didn't help, and here's why

**On the slide**

| Noise | Thresholded A* (τ=0.4) | Risk-Aware A* (λ=12) |
|---|---|---|
| 5% | **71**/100 collision-free, mean length 33.6 | **69**/100, mean length 33.4 |
| 15% | **42**/100, mean length 31.6 | **42**/100, mean length 31.6 |

Only two probability values exist on any map:

| Noise | Cell read as occupied | Cell read as free |
|---|---|---|
| 5% | 0.86 | 0.017 |
| 15% | 0.65 | 0.056 |

Callout: walls the sensor read as free look exactly like free cells, so no planner can avoid them.

**Script**
> At 5% noise, thresholded A* finishes 71 of 100 mazes without a collision, and
> risk-aware A* finishes 69. At 15%, both finish 42. Path lengths agree within a
> quarter of a grid unit. So keeping the probabilities did not help. The reason
> is the sensor model. Every cell is flipped independently at the same rate, so a
> cell can only have two probabilities: 0.86 if it was read as occupied, or 0.017
> if it was read as free. Any threshold between those values gives exactly the
> same map, which is why τ = 0.4 and 0.5 tied. The collisions come from walls the
> sensor read as free, and those cells have exactly the same probability as truly
> free cells. The probability map carries no more information than the
> thresholded one. Risk-awareness needs uncertainty that varies across the map,
> and this setup has none.

## Slide 5: Learning result (3:25–4:25)

**Title:** Neural A* halves the search, but doesn't add safety

**On the slide** (all planners run on the same noisy maps thresholded at τ = 0.4)

| Planner | Collision-free, 5% / 15% | Cells expanded, 5% / 15% |
|---|---|---|
| Our Thresholded A* (tuned τ) | 71 / 42 | not measured |
| Vanilla A* (original authors' code) | 56 / 33 | 127.5 / 88.7 |
| Neural A* (pretrained) | 69 / 23 | **62.9 / 49.3** (−51% / −44%) |
| Risk-Aware Neural A* | [TBD] | [TBD] |

Footnote: CPU time per batch of 10 mazes was 70 → 53 ms at 5% noise and 45 → 38 ms at 15%.

**Script**
> Next, learning. We ran the pretrained Neural A* against the original authors'
> A* on our noisy, thresholded maps. Neural A* expanded 51% fewer cells at 5%
> noise and 44% fewer at 15%, and ran faster on CPU. Its learned cost map still
> guides the search well on noise it never saw in training. But it doesn't make
> paths safer: at 15% noise it finished only 23 mazes collision-free, against 42
> for our tuned A*.
>
> *[If results are in]* Risk-Aware Neural A* finished [X] and [Y] of 100
> collision-free, against 71 and 42 for tuned A*, while expanding [Z]% fewer
> cells. [One sentence on why.]
>
> *[If not ready]* Risk-Aware Neural A*, which takes the probability map
> directly, is still training. Given slide 4, we expect it to match Neural A*'s
> safety rather than beat it on this sensor model, because its input holds the
> same information, while keeping the search savings.

## Slide 6: Takeaways (4:25–4:50)

**On the slide**
1. Under independent per-cell noise, a tuned threshold matches a risk-aware cost.
2. Learning halves search effort but doesn't add safety on its own.
3. Next: uncertainty that varies across the map (noise that grows with distance, unseen cells).

**Script**
> Three takeaways. First, under independent per-cell noise, a tuned threshold
> does as well as a risk-aware cost, because the probabilities add no
> information. Second, learning cuts search effort roughly in half but doesn't
> add safety by itself. Third, risk-aware planning needs a real test with
> uncertainty that varies across the map, such as sensor noise that grows with
> distance or cells the robot hasn't seen yet. That's where we'd go next. Thank
> you.

---

## Q&A prep

- **Why −log(1−q)?** Summed along a path, it equals −log P(every cell is free),
  assuming cells are independent. It's additive, so A* still applies, and λ
  prices distance against the chance of arriving safely.
- **Is your A* optimal for J?** Yes. The heuristic is straight-line distance,
  and every step costs at least its geometric length plus a non-negative risk
  term, so the heuristic never overestimates.
- **Why not pick a smaller τ?** Any τ between 0.056 and 0.65 gives the same map.
  τ = 0.005 blocks every cell, so it never finds a path.
- **Would a different prior change things?** No. Any fixed prior still yields
  exactly two probability values per map, so the conclusion holds.
- **Is 71 vs 69 a real difference?** It's two mazes out of 100 on a single noise
  draw, so we read it as a tie.
- **Why do Vanilla A* (56) and your Thresholded A* (71) differ on the same
  maps?** The likely cause is that the original code counts a diagonal step as
  cost 1, where ours uses √2, so the two planners choose different routes. This
  is not confirmed yet; see item 3 below.
- **What does Neural A* learn?** A CNN maps the map, start, and goal to a cost
  for each cell. It's trained through a differentiable A* so the search expands
  cells near the optimal path. The checkpoint is the original authors', trained
  on clean mazes.
- **What did you build versus reuse?** We built the sensor simulation,
  Risk-Aware A*, the tuning and evaluation pipeline, and the Risk-Aware Neural A*
  training. We reused the Neural A* code, its checkpoint, and the maze dataset.

## Things to settle before Dec 7

1. **Slide 4's explanation is new.** The two-probability-values argument isn't
   in the current report. The team should agree on it, and it belongs in the
   final report too.
2. **Timing numbers.** The report says 70 → 53 ms, but the saved notebook output
   shows 114 → 77 ms. Pick one run and use it everywhere.
3. **The Vanilla vs. Thresholded A* gap** will probably come up in Q&A. Check
   the step-cost explanation by running both planners on the same maps and
   comparing their paths.
4. **Ask whoever is training Risk-Aware Neural A*** for the encoder input, how
   the target paths are made, the λ used, and a date for results, so slide 5 can
   be filled in.
5. **Sensor-model claims.** See the core issue at the top. Missed walls can be
   told apart from truly free cells by looking at neighbouring cells; only the
   per-cell probability can't separate them.

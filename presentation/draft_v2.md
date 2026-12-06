# Presentation draft v2: Risk-Aware Neural A*, complete results (~5 min)

> Status: draft v2, text and figures. It replaces v1 (`draft.md`), whose slides 4–6
> predate the fixes and the trained model. Every number here is from the final
> report (`risk_aware/report.tex`) and `risk_aware/README.md`.

Grading: clarity, the evidence shown, and answers to questions.
Plan: 7 slides, about 640 spoken words (about 4:50 at a normal pace).

Figures, all in `risk_aware/figures/`:

| File | Used on |
|---|---|
| `q_per_cell_vs_neighbours.png` | Slides 1 (left two panels) and 4 |
| `seeds_safety_and_search.png` | Slide 5 |
| `paths_uniform15_neighbours.png` | Slide 5 (or backup) |

---

## Slide 1: Problem (0:00–0:30)

**On the slide**
- Title: *Risk-Aware Neural A\*: Path Planning on Probabilistic Maps*
- Team Pathfinders: Hsuan-Pin Chen, Yerin Kim, Chu-Rong Chen, Joshua Pike
- A robot's map is a probability per cell, not walls and free space
- Neural A\* [Yonetani et al., ICML '21] learns to search fast, but needs a binary map
- Question: if we plan on the probabilities, and learn from them, do we collide less?
- Visual: left two panels of `q_per_cell_vs_neighbours.png` (true maze, noisy map)

**Script**
> Grid planners like A* assume we know which cells are blocked. A real robot
> doesn't. Its sensors are noisy, so its map is a probability that each cell is
> a wall. Neural A* learns a cost map that makes A* search far fewer cells, but
> it still needs a blocked-or-free map, so the uncertainty gets thresholded away
> first. Our question: if the planner keeps the probabilities, and if Neural A*
> learns from them, does the robot collide less?

## Slide 2: Method (0:30–1:20)

**Title:** Price the risk, then learn where to search

**On the slide**
- Risk-aware cost: J(P) = length + λ · Σ −log(1 − qᵢ)
  (the sum is −log P(every cell on the path is free))
- Four planners:

  |  | Thresholded map (τ) | Probabilities (λ) |
  |---|---|---|
  | Classical | Thresholded A\* | Risk-Aware A\* |
  | Learned | Neural A\* (pretrained) | **Risk-Aware Neural A\* (RANA)** |

- RANA: cell cost = learned guidance (0 to 1) + λ · risk, trained to imitate Risk-Aware A\*
- Setup: 32×32 mazes, 800 train / 100 validation / 100 test; τ and λ tuned on
  validation; RANA trained with 3 seeds; paired tests on the same 100 test mazes

**Script**
> Each cell has q, its probability of being a wall. Thresholded A* blocks every
> cell above τ and takes the shortest path. Risk-aware A* keeps the probabilities:
> it adds λ times minus log of one minus q for every cell, which sums to minus
> the log of the chance the whole path is clear. Our model, Risk-Aware Neural A*,
> or RANA, keeps that risk term and adds a learned guidance map from the Neural
> A* encoder. It's trained to reproduce risk-aware A*'s paths while expanding as
> few cells as possible. We tune everything on validation mazes, test once on
> 100 held-out mazes, and train RANA with three seeds.

## Slide 3: First result: nothing, and why (1:20–2:05)

**Title:** Our progress report found no benefit, because the map had only two numbers

**On the slide**

| Noise | Thresholded A\* | Risk-Aware A\* |
|---|---|---|
| 5% | 71 / 100 collision-free | 69 |
| 15% | 42 | 42 |

Every cell gets one of two probabilities:

| Noise | Read as wall | Read as free |
|---|---|---|
| 5% | 0.86 | 0.017 |
| 15% | 0.65 | 0.056 |

Callout: a wall the sensor missed looks exactly like a free cell.

**Script**
> In our progress report, keeping the probabilities did nothing: 71 versus 69
> collision-free at 5% noise, and a tie at 15%. The reason was our simulation.
> Every cell was misread at the same rate, and each probability used only that
> cell's own reading. So the whole map had two numbers. And a wall the sensor
> missed got exactly the same number as a truly free cell. Those missed walls
> caused the collisions, and no planner could see them.

## Slide 4: The fix (2:05–3:00)

**Title:** Look at the neighbours, and the risk-aware planner starts to win

**On the slide**
- Visual: `q_per_cell_vs_neighbours.png` (full figure)
- New estimate: P(wall | own reading, how many of the 8 neighbours read as wall),
  counted on the training mazes

| Collision-free (of 100) | Threshold, own reading | Risk-aware, own reading | Threshold, + neighbours | **Risk-aware, + neighbours** |
|---|---|---|---|---|
| 5% noise | 71 | 70 | 70 | **93** |
| 15% noise | 42 | 41 | 44 | **65** |

- Both pieces are needed. Paths are about 11% longer than the shortest.
- A sensor that gets noisier with distance does not help on its own.

**Script**
> A missed wall usually sits in a line of wall readings, while a free cell sits
> in open space. So we estimate each cell's probability from its own reading
> and how many neighbours look like walls. Now missed walls stand out, as you
> can see on the right. With this estimate, risk-aware A* finishes 93 and 65
> mazes safely, against 70 and 44 for a tuned threshold on the same map.
> Against our old baseline, that's 22 mazes to none at 5% noise. You need both pieces. Thresholding the better map gives
> nothing, and the risk-aware planner on the old map gives nothing. We also
> tried a sensor whose noise grows with distance. On its own, that didn't help.

## Slide 5: Risk-Aware Neural A* (3:00–4:00)

**Title:** RANA is as safe as risk-aware A*, and safer than the other two

**On the slide**
- Visual: `seeds_safety_and_search.png`
- Two settings, 3 seeds each:
  - multi-look sensor (each cell read 1–5 times), own-reading estimate, λ = 200
  - uniform sensor + neighbour estimate, λ = 1000
- Safety, paired over the same mazes:
  - vs pretrained Neural A\*: safer on all 4 sensors (up to 43 mazes to 1)
  - vs Thresholded A\*: safer on 3 of 4 (up to 25 mazes to 3)
  - vs Risk-Aware A\*: tie (97 = 97, 83 vs 79 n.s., 93 = 93, 66 vs 65)
- Search: 2.3–2.7× fewer cells than risk-aware A\* with the multi-look sensor;
  paths 5–8% longer

**Script**
> We trained RANA in two settings, three seeds each. On safety, it beats the
> pretrained Neural A* everywhere, by up to 43 mazes to 1, and thresholded A* on
> three of four sensors. Against classical risk-aware A* it's a tie. That's
> expected: it learns to imitate that planner, so it can't be safer than its
> teacher. Where it helps is search effort. With the multi-look sensor it
> expands 79 and 125 cells instead of 216 and 293. That's close to Neural A*'s
> efficiency at risk-aware A*'s safety. The price is paths about 5 to 8% longer.
> But with the neighbour estimate, that saving mostly disappears.

## Slide 6: When does learning help? (4:00–4:35)

**Title:** The guidance only matters when the risk cost leaves it room

**On the slide**

| Sensor | RANA | Constant guidance 0.25 |
|---|---|---|
| multi-look 5% / 15% | 97 / 83 safe, 79 / 125 cells | 95 / 79 safe, 92 / 129 cells |
| uniform + neighbours 5% / 15% | 93 / 66 safe, 206 / 515 cells | 93 / 65 safe, 211 / 518 cells |

- Guidance is at most 1 per cell
- Median risk cost of a free cell: 0.0 / 0.75 (multi-look) vs 1.7 / 26 (uniform + neighbours)

**Script**
> To see what the network adds, we swapped its output for a constant. With the
> multi-look sensor, the network does better. With the neighbour estimate, a
> constant does just as well. The reason is scale. The guidance is at most one
> per cell, but with the neighbour estimate, a free cell's risk cost has a
> median of 26 at 15% noise. The risk term drives the search, and the learned
> guidance can't steer it.

## Slide 7: Takeaways (4:35–5:00)

**On the slide**
1. Risk-aware planning pays once the probabilities can tell a missed wall from a free cell: 93 vs 70 safe.
2. RANA matches risk-aware A\*'s safety and beats thresholding and Neural A\*.
3. Learning saves search only when the risk cost doesn't swamp the guidance.
- Next: a learned estimate of the whole map, and replanning as the robot sees more

**Script**
> Three takeaways. First, risk-aware planning pays once the probabilities can
> tell a missed wall from a free cell. With the neighbour estimate, it wins
> clearly. Second, our
> Risk-Aware Neural A* matches that safety and beats thresholding and the
> original Neural A*. Third, the learned guidance only cuts search when the risk
> cost leaves it room. Next we'd learn the probability map itself, and let the
> robot replan as it sees more. Thank you.

---

## Q&A prep

- **Why −log(1−q)?** Summed along a path it equals −log P(every cell is free),
  if cells are independent. It's additive, so A\* still applies, and λ prices
  distance against the chance of getting through.
- **Why isn't RANA safer than Risk-Aware A\*?** Its training targets are
  Risk-Aware A\*'s paths on the same map, so the teacher's safety is the ceiling.
  Both are limited by what the map says. The 83 vs 79 at multi-look 15% is not
  significant (p = 0.07–0.51 per seed).
- **Why are RANA's paths longer?** The guidance adds up to 1 per cell and steers
  the search away from cells it would otherwise expand, so it settles for a
  slightly longer route. On mazes where both were safe: 1.19 vs 1.13 of the
  shortest path at multi-look 15%, 1.21 vs 1.18 at uniform 15%.
- **Thresholded A\*'s paths are shorter than the true shortest path?** Only
  because many of them cut through walls. When it's safe, it's within 2%.
- **How do you know a difference is real?** All planners see the same mazes and
  noise, so we use the exact McNemar test on mazes where only one planner was
  safe. Differences of two or three mazes are ties.
- **Why λ = 1000?** It was the value chosen for Risk-Aware A\* on validation with
  the neighbour estimate. It is also the largest value in our grid, which is a
  limitation.
- **Is the neighbour estimate "learning"?** It's a lookup table counted on the
  training mazes, the simplest learned model. A CNN predicting the whole map is
  the natural next step.
- **Why doesn't the range sensor help?** A missed wall and a free cell at the
  same distance still get the same probability. With 8-cell range, 61% of the
  maze is never seen, and no one-shot plan can avoid walls nobody has seen.
- **Runtime?** We didn't compare it. The classical planners are pure Python and
  the neural ones run in PyTorch, so the comparison would mostly measure the
  implementation. Cells expanded is the fair measure. Training takes 5–10 minutes
  per run on an RTX 3060.
- **Any data caveats?** One start, goal and noise draw per maze. Also, 8 of the
  100 test maze layouts appear in the training split of the dataset (with
  different starts and noise); we didn't remove them.
- **What did you build versus reuse?** We built the sensor simulation, the
  estimates, Risk-Aware A\*, the tuning and evaluation pipeline, and RANA's
  training. We reused the Neural A\* code, its checkpoint and the maze dataset.

## Things to settle before the talk

1. **Who presents which slide.** Suggested split by workstream: classical
   (slides 3–4), learning (slides 5–6).
2. **Slide 1 visual.** Crop the left two panels of `q_per_cell_vs_neighbours.png`,
   or draw a cleaner three-panel figure (true maze, noisy map, thresholded map).
3. **Slide 5 is dense.** If time is short, keep the figure and the three
   "vs" lines, and move the settings to speaker notes.
4. **The report's team-contribution and AI-use paragraphs** are marked TODO. The
   talk should match whatever the team writes there.

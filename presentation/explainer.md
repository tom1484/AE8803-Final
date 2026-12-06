# Why risk-aware planning didn't help at first, and how we fixed it

Numbers come from `risk_aware/eval_sensors.py` (test mazes, seed 43); see the
"Combined experiment" section of `draft.md` for details.

## How the planner sees the maze

The robot doesn't get the true maze. It gets a map that gives each cell a
chance of being a wall. The usual approach picks a cutoff, blocks every cell
above it, and takes the shortest route through the rest. Our risk-aware
planner can use any cell, but it charges extra for cells that might be walls.
That way it can take a slightly longer route to stay safe.

## Problem 1: the sensor was equally unreliable everywhere

Our simulated sensor misread every cell at the same rate (5% or 15%), no
matter how far away the cell was. So no part of the map was more trustworthy
than any other.

## Problem 2: each cell was judged only by its own reading

We worked out each cell's chance of being a wall from that cell's reading
alone. As a result, the whole map held only two different numbers:

| What the sensor said | Chance it's a wall (5% noise) | Chance it's a wall (15% noise) |
|---|---|---|
| "wall" | 86% | 65% |
| "free" | 1.7% | 5.6% |

A wall the sensor missed and a truly open cell both read "free", so both get
exactly the same number, and the planner can't tell them apart. When there are
only two numbers, charging extra for risky cells ends up doing the same thing
as blocking the cells that read "wall". That's why the report found no
improvement.

## The fix for Problem 2: look at the neighbours

Maze walls run in continuous lines. A "free" reading in the middle of a line
of "wall" readings is probably a missed wall. A "free" reading in open space
is almost certainly open. Using the 800 training mazes, we counted how often a
cell really is a wall, given its own reading and how many of its 8 neighbours
read "wall". Now missed walls and open cells get different numbers. The table
shows the average for cells the sensor read as "free":

| Noise | Own reading only: missed wall / open cell | Own reading + neighbours: missed wall / open cell |
|---|---|---|
| 5% | 1.7% / 1.7% | 2.9% / 0.6% |
| 15% | 5.6% / 5.6% | 3.8% / 2.0% |

The missed walls now look riskier than open cells (about 5 times riskier at 5%
noise), so the planner has a reason to go around them.

## The fix for Problem 1: a more realistic sensor

We also built a sensor that gets noisier with distance (2% up close, 20% far
away). In some versions it also can't see past a set distance. The robot looks
around from 3 spots: its start and 2 random places. Cells it never saw keep
the average wall rate. This makes the test more realistic, but on its own it
fixed nothing.

## Results

The table counts how many of 100 test mazes each method finished without
hitting a wall:

| Sensor | Block likely walls, own reading | Weigh risk, own reading | Block likely walls, + neighbours | Weigh risk, + neighbours |
|---|---|---|---|---|
| Same noise everywhere, 5% | 71 | 70 | 70 | **93** |
| Same noise everywhere, 15% | 42 | 41 | 44 | **65** |
| Noise grows with distance, sees whole maze | 41 | 38 | 44 | **61** |
| Noise grows with distance, sees 12 cells | 32 | 29 | 31 | **41** |
| Noise grows with distance, sees 8 cells | 23 | 17 | 20 | 19 |

## What this means

- **Problem 2 was the real blocker.** The gain comes from the neighbour-based
  numbers combined with the risk-aware planner.
- **Both pieces are needed.** The better numbers barely change anything if we
  just block cells above a cutoff (third column). The risk-aware planner
  doesn't help with the old numbers (second column).
- **The cost is longer routes.** The safe routes are about 6–12% longer than
  the true shortest route.
- **The realistic sensor makes the test harder but fixes nothing by itself.**
  When the robot has seen too little of the maze (8 cells), no method helps,
  because nobody can avoid a wall nobody has seen.

*Note: the first two columns differ by one or two from the report (71/69 and
42/42). Before testing, each method's settings were re-tuned on a separate set
of mazes.*

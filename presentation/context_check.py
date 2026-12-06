"""Does neighbourhood context separate missed walls from truly free cells?

Reproduces the notebook's noise draws exactly (valid: seed 42, test: seed 43),
then compares:
  - per-cell Bayes q (what the notebook uses)  -> thresholded A* (tau=0.4)
  - context posterior q_ctx = P(wall | own reading, # occupied-read 8-neighbours),
    estimated by counting on the validation split -> risk-aware / thresholded A*.
"""
import sys
from collections import Counter, defaultdict
from heapq import heappop, heappush
from math import hypot, inf, log1p
from statistics import mean

import numpy as np
import torch
from neural_astar.utils.data import create_dataloader

DATA = sys.argv[1]
PRIOR = 0.25
NOISES = (0.05, 0.15)


def risk_aware_astar(occupancy, start, goal, risk_weight):  # copied from notebook cell 11
    rows, cols = occupancy.shape

    def heuristic(cell):
        return hypot(cell[0] - goal[0], cell[1] - goal[1])

    queue = [(heuristic(start), 0.0, start)]
    best_cost = {start: 0.0}
    parent = {}
    while queue:
        _, cost, cell = heappop(queue)
        if cost > best_cost[cell]:
            continue
        if cell == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1]
        row, col = cell
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                neighbor = (nr, nc)
                p = float(occupancy[neighbor])
                if p >= 1.0:
                    continue
                candidate = cost + hypot(dr, dc) + risk_weight * (-log1p(-p))
                if candidate < best_cost.get(neighbor, inf):
                    best_cost[neighbor] = candidate
                    parent[neighbor] = cell
                    heappush(queue, (candidate + heuristic(neighbor), candidate, neighbor))
    return None


def load(split, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    maps, starts, goals, _ = next(iter(create_dataloader(DATA, split, 100, shuffle=False)))
    out = []
    for i in range(len(maps)):
        truth = maps[i, 0].numpy() == 0
        s = tuple(np.argwhere(starts[i, 0].numpy() == 1)[0])
        g = tuple(np.argwhere(goals[i, 0].numpy() == 1)[0])
        for noise in NOISES:
            obs = truth ^ (rng.random(truth.shape) < noise)
            out.append(dict(truth=truth, obs=obs, start=s, goal=g, noise=noise))
    return out


def bayes_q(obs, noise):
    qo = (1 - noise) * PRIOR / ((1 - noise) * PRIOR + noise * (1 - PRIOR))
    qf = noise * PRIOR / (noise * PRIOR + (1 - noise) * (1 - PRIOR))
    return np.where(obs, qo, qf)


def neighbour_count(obs):
    padded = np.pad(obs.astype(int), 1, constant_values=1)  # border counts as wall
    k = np.zeros(obs.shape, int)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                k += padded[1 + dr:1 + dr + obs.shape[0], 1 + dc:1 + dc + obs.shape[1]]
    return k


def fit_context(instances):
    """P(wall | noise, own reading, k) by counting, Laplace-smoothed."""
    counts = defaultdict(lambda: [1, 2])  # [walls+1, total+2]
    for inst in instances:
        k = neighbour_count(inst["obs"])
        for z in (0, 1):
            for kk in range(9):
                m = (inst["obs"] == z) & (k == kk)
                c = counts[inst["noise"], z, kk]
                c[0] += int(inst["truth"][m].sum())
                c[1] += int(m.sum())
    return {key: w / n for key, (w, n) in counts.items()}


def ctx_q(inst, table):
    k = neighbour_count(inst["obs"])
    q = np.empty(inst["obs"].shape)
    for z in (0, 1):
        for kk in range(9):
            q[(inst["obs"] == z) & (k == kk)] = table[inst["noise"], z, kk]
    return q


def evaluate(instances, make_map, weight):
    res = defaultdict(lambda: [0, 0, []])  # safe, found, lengths
    for inst in instances:
        q = make_map(inst).copy()
        q[inst["start"]] = q[inst["goal"]] = 0.0
        path = risk_aware_astar(q, inst["start"], inst["goal"], weight)
        r = res[inst["noise"]]
        if path is None:
            continue
        r[1] += 1
        r[2].append(sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])))
        if not any(inst["truth"][c] for c in path):
            r[0] += 1
    return {n: (v[0], v[1], mean(v[2]) if v[2] else float("nan")) for n, v in res.items()}


valid = load("valid", 42)
test = load("test", 43)

# 1) Sanity: reproduce the notebook's held-out thresholded A* (expect 71 / 42).
thr = lambda tau: (lambda inst: (bayes_q(inst["obs"], inst["noise"]) >= tau).astype(float))
print("Per-cell Bayes, thresholded tau=0.4 (test):", evaluate(test, thr(0.4), 0.0))
print("Per-cell Bayes, risk-aware lambda=12 (test):",
      evaluate(test, lambda i: bayes_q(i["obs"], i["noise"]), 12.0))

# 2) Does context separate missed walls from truly free cells?
table = fit_context(valid)
print("\nP(wall | read FREE, k occupied-read neighbours), fitted on validation:")
for noise in NOISES:
    row = "  ".join(f"k={k}:{table[noise, 0, k]:.3f}" for k in range(9))
    print(f"  {noise:.0%}: {row}")
print(f"  (per-cell Bayes gives a single value: "
      f"{bayes_q(np.array(False), 0.05):.3f} at 5%, {bayes_q(np.array(False), 0.15):.3f} at 15%)")

# How are read-free cells distributed over k, split by truth? (test split)
for noise in NOISES:
    missed, free = Counter(), Counter()
    for inst in (t for t in test if t["noise"] == noise):
        k = neighbour_count(inst["obs"])
        rf = ~inst["obs"]
        missed.update(k[rf & inst["truth"]].tolist())
        free.update(k[rf & ~inst["truth"]].tolist())
    nm, nf = sum(missed.values()), sum(free.values())
    print(f"\n{noise:.0%} test, read-free cells by k (share of each group):")
    print("   k   missed-wall   truly-free")
    for k in range(9):
        print(f"   {k}   {missed[k] / nm:9.1%}   {free[k] / nf:9.1%}")

# 3) Plan with the context posterior. Tune on validation, report test.
print("\nContext posterior, risk-aware (validation sweep):")
best = None
for lam in (1, 2, 5, 10, 20, 50, 100):
    r = evaluate(valid, lambda i: ctx_q(i, table), lam)
    score = mean(r[n][0] for n in NOISES)
    print(f"  lambda={lam:<4} " + "  ".join(f"{n:.0%}: safe {r[n][0]}/100 len {r[n][2]:.2f}" for n in NOISES))
    if best is None or score > best[0]:
        best = (score, lam)
print("Context posterior, thresholded (validation sweep):")
best_t = None
for tau in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
    r = evaluate(valid, lambda i, t=tau: (ctx_q(i, table) >= t).astype(float), 0.0)
    score = mean(r[n][0] for n in NOISES)
    print(f"  tau={tau:<4} " + "  ".join(f"{n:.0%}: safe {r[n][0]}/{r[n][1]} len {r[n][2]:.2f}" for n in NOISES))
    if best_t is None or score > best_t[0]:
        best_t = (score, tau)

print(f"\nTEST, context risk-aware lambda={best[1]}:",
      evaluate(test, lambda i: ctx_q(i, table), best[1]))
print(f"TEST, context thresholded tau={best_t[1]}:",
      evaluate(test, lambda i: (ctx_q(i, table) >= best_t[1]).astype(float), 0.0))

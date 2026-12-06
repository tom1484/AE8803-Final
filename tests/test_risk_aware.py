from math import isclose
from pathlib import Path

import numpy as np
import pytest

from neural_astar.risk_aware.search import (
    path_from_mask,
    path_length,
    path_risk,
    risk_aware_astar,
)
from neural_astar.risk_aware.sensors import RangeSensor, UniformSensor, bayes_posterior

DATASET = (
    Path(__file__).resolve().parents[1]
    / "planning-datasets/data/mpd/mazes_032_moore_c8.npz"
)


def test_bayes_posterior_matches_report_values():
    q = bayes_posterior(np.array([True, False]), 0.05, 0.25)
    assert isclose(q[0], 0.2375 / 0.275)
    assert isclose(q[1], 0.0125 / 0.725)


def test_uniform_flip_sensor_has_two_levels():
    rng = np.random.default_rng(0)
    truth = rng.random((32, 32)) < 0.2
    truth[0, 0] = truth[31, 31] = False
    reading = UniformSensor(0.15).read(truth, (0, 0), (31, 31), rng)
    levels = set(np.round(reading.q, 9).ravel()) - {0.0}
    assert len(levels) == 2


@pytest.fixture
def range_reading():
    rng = np.random.default_rng(1)
    truth = rng.random((32, 32)) < 0.15
    start, goal = (2, 3), (29, 28)
    truth[start] = truth[goal] = False
    config = RangeSensor(max_range=8.0, prior=0.15, n_viewpoints=3)
    return truth, start, goal, config, config.read(truth, start, goal, rng)


def test_range_sensor_unobserved_cells_keep_prior(range_reading):
    _, start, goal, config, reading = range_reading
    unobserved = ~reading.observed
    unobserved[start] = unobserved[goal] = False
    assert unobserved.any()
    assert np.allclose(reading.q[unobserved], config.prior)


def test_range_sensor_viewpoints_and_endpoints(range_reading):
    truth, start, goal, config, reading = range_reading
    assert reading.viewpoints[0] == start
    assert len(set(reading.viewpoints)) == config.n_viewpoints
    assert not any(truth[v] for v in reading.viewpoints)
    assert reading.q[start] == 0.0 and reading.q[goal] == 0.0


def test_range_sensor_noise_grows_with_distance(range_reading):
    _, start, _, config, reading = range_reading
    assert isclose(reading.eta[start], config.eta_near)
    observed_eta = reading.eta[reading.observed]
    assert observed_eta.max() <= config.eta_far + 1e-12
    # Graded uncertainty: many distinct q values, unlike the uniform sensor.
    assert len(np.unique(np.round(reading.q[reading.observed], 6))) > 10


def test_range_sensor_is_deterministic_given_seed():
    truth = np.zeros((16, 16), dtype=bool)
    config = RangeSensor(max_range=5.0)
    a = config.read(truth, (0, 0), (15, 15), np.random.default_rng(7))
    b = config.read(truth, (0, 0), (15, 15), np.random.default_rng(7))
    assert a.viewpoints == b.viewpoints
    assert np.array_equal(a.q, b.q)


def toy_wall_map():
    """The notebook's toy (cells 9-11): wall at column 15, two gaps."""
    q = np.full((32, 32), 0.01)
    q[:, 15] = 1.0
    q[16, 15] = 0.45  # direct gap, uncertain
    q[8, 15] = 0.01  # upper gap, low risk
    q[16, 4] = q[16, 26] = 0.0
    return q


@pytest.mark.parametrize(
    "risk_weight, length, uses_direct_gap",
    [(0.0, 22.0, True), (10.0, 22.0, True), (12.0, 28.627, False), (20.0, 28.627, False)],
)
def test_risk_aware_astar_toy_matches_notebook(risk_weight, length, uses_direct_gap):
    q = toy_wall_map()
    result = risk_aware_astar(q, (16, 4), (16, 26), risk_weight)
    assert result.path is not None and result.expanded > 0
    assert isclose(path_length(result.path), length, abs_tol=1e-3)
    assert ((16, 15) in result.path) is uses_direct_gap


def test_path_risk_is_log_probability_of_clear_path():
    q = toy_wall_map()
    path = risk_aware_astar(q, (16, 4), (16, 26), 0.0).path
    assert isclose(np.exp(-path_risk(path, q)), 0.45, abs_tol=0.005)


def test_path_from_mask_recovers_chain():
    mask = np.zeros((5, 5), dtype=bool)
    chain = [(0, 0), (1, 1), (2, 1), (3, 2), (4, 3)]
    for cell in chain:
        mask[cell] = True
    assert path_from_mask(mask, (0, 0), (4, 3)) == chain
    assert path_from_mask(mask, (0, 0), (4, 4)) is None


@pytest.mark.skipif(not DATASET.exists(), reason="maze dataset not checked out")
def test_reproduces_notebook_held_out_results():
    """Report notebook (experiments.ipynb Part 5): tau=0.4 gives 71/42 safe, lambda=12 gives 69/42."""
    import torch

    from neural_astar.utils.data import create_dataloader

    np.random.seed(43)
    torch.manual_seed(43)
    rng = np.random.default_rng(43)
    maps, starts, goals, _ = next(
        iter(create_dataloader(str(DATASET), "test", 100, shuffle=False))
    )
    safe = {(n, m): 0 for n in (0.05, 0.15) for m in ("thr", "risk")}
    for i in range(len(maps)):
        truth = maps[i, 0].numpy() == 0
        start = tuple(np.argwhere(starts[i, 0].numpy() == 1)[0])
        goal = tuple(np.argwhere(goals[i, 0].numpy() == 1)[0])
        for noise in (0.05, 0.15):
            q = UniformSensor(noise).read(truth, start, goal, rng).q
            for method, grid, weight in (
                ("thr", (q >= 0.4).astype(float), 0.0),
                ("risk", q, 12.0),
            ):
                path = risk_aware_astar(grid, start, goal, weight).path
                safe[noise, method] += not any(truth[c] for c in path)
    assert safe == {
        (0.05, "thr"): 71,
        (0.05, "risk"): 69,
        (0.15, "thr"): 42,
        (0.15, "risk"): 42,
    }


def test_full_view_sensor_sees_everything_with_capped_noise():
    rng = np.random.default_rng(3)
    truth = rng.random((32, 32)) < 0.15
    truth[0, 0] = truth[31, 31] = False
    config = RangeSensor(max_range=float("inf"), noise_range=6.0, prior=0.15)
    reading = config.read(truth, (0, 0), (31, 31), rng)
    assert reading.observed.all()
    assert np.isclose(np.nanmax(reading.eta), config.eta_far)


def test_neighbour_estimate_flags_gaps_in_walls():
    from neural_astar.risk_aware.estimators import NeighbourEstimate

    def maze_like():
        truth = np.zeros((32, 32), dtype=bool)
        truth[::4, :] = True  # horizontal wall lines
        truth[0, 0] = truth[31, 31] = False
        return truth

    rng = np.random.default_rng(5)
    train = [maze_like() for _ in range(50)]
    readings = [UniformSensor(0.1).read(t, (0, 0), (31, 31), rng) for t in train]
    model = NeighbourEstimate(prior=0.25).fit(readings, train)

    truth = maze_like()
    reading = UniformSensor(0.1).read(truth, (0, 0), (31, 31), rng)
    q = model.predict(reading, (0, 0), (31, 31))
    read_free = ~reading.observed_occupied
    read_free[0, 0] = read_free[31, 31] = False  # endpoints are fixed at q = 0
    missed_walls = q[read_free & truth].mean()
    free_cells = q[read_free & ~truth].mean()
    # Per-cell Bayes gives both groups the same q; neighbours separate them.
    assert np.isclose(reading.q[read_free & truth].mean(), reading.q[read_free & ~truth].mean())
    assert missed_walls > 1.5 * free_cells
    assert np.all((q >= 0) & (q < 1))


@pytest.mark.skipif(not DATASET.exists(), reason="maze dataset not checked out")
def test_load_split_reproduces_report_maps():
    """load_split gives the report notebook's uniform-sensor maps (shared stream, 5% then 15%)."""
    import torch

    from neural_astar.risk_aware.data import load_split
    from neural_astar.risk_aware.sensors import select_sensors
    from neural_astar.utils.data import create_dataloader

    instances = load_split(DATASET, "test", select_sensors(0.107, ["uniform"]), limit=3)

    np.random.seed(43)
    torch.manual_seed(43)
    rng = np.random.default_rng(43)
    maps, starts, goals, _ = next(iter(create_dataloader(str(DATASET), "test", 100, shuffle=False)))
    expected = []
    for i in range(3):
        truth = maps[i, 0].numpy() == 0
        start = tuple(np.argwhere(starts[i, 0].numpy() == 1)[0])
        goal = tuple(np.argwhere(goals[i, 0].numpy() == 1)[0])
        for noise in (0.05, 0.15):
            expected.append(UniformSensor(noise).read(truth, start, goal, rng).q)
    assert len(instances) == 6
    for inst, q in zip(instances, expected):
        assert np.array_equal(inst.reading.q, q)

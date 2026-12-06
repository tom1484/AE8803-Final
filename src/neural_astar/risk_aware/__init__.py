"""Risk-aware path planning on probabilistic occupancy maps (AE 8803 final project).

Modules
    sensors      simulated sensors that turn a true maze into a probability map Q
    estimators   the neighbour-based estimate of P(wall)
    search       grid A* with a risk cost, plus path helpers
    data         mazes, sensor readings and fixed seeds for train / validation / test
    evaluation   run planners, score paths against the true maze, tune settings
    model        Risk-Aware Neural A*, checkpoint loading, a PyTorch compatibility fix
    training     the Risk-Aware Neural A* training loop (with resume)

Experiments that use this package live in ``risk_aware/`` at the repository root.
"""

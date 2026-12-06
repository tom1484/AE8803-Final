"""Train Risk-Aware Neural A*.

The planner reads the probability map Q (as 1 - Q) and searches with cost =
learned guidance + risk cost (see ``model.py``). Training teaches the guidance
to reproduce the paths classical risk-aware A* finds on the same Q with the
same lambda, while searching fewer cells. The loss is the upstream recipe: L1
between the cells the search expands and the target path.

Every epoch uses all 800 training mazes with new start cells and new sensor
noise (one sensor of the chosen set at random per maze). The checkpoint with
the lowest validation loss is kept (validation split, seed 42); the test split
is never used.

Files written to ``out_dir``:
    best.pt      lowest validation loss: {"state_dict", "config", "epoch", "metrics"}
    last.pt      end of the latest epoch, with optimizer and random states (for resume)
    log.csv      one row per epoch, rewritten after every epoch
    config.json  the run's settings
"""

from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from neural_astar.utils.data import create_dataloader

from .data import (
    Instance,
    attach_estimates,
    dataset_file,
    find_repo,
    fit_neighbour_estimates,
    load_split,
    one_hot,
    wall_fraction,
)
from .model import RiskAwareNeuralAstar, fix_planner_gradients, torch_load
from .search import path_to_mask, risk_aware_astar
from .sensors import MultiLookSensor, select_sensors

# Settings that must match for --resume to continue a run.
RESUME_KEYS = (
    "sensors", "estimator", "risk_weight", "batch_size", "lr", "risk_cap",
    "guidance_scale", "no_risk_in_planner", "tmax", "seed", "limit",
)


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class TrainConfig:
    sensors: Tuple[str, ...] = ("multi-look",)  # sensor or group names, see sensors.SENSOR_GROUPS
    estimator: str = "per-cell"  # or "neighbours"
    risk_weight: float = 200.0  # lambda for the target paths (and the planner's risk cost)
    epochs: int = 50
    batch_size: int = 100
    lr: float = 1e-3
    risk_cap: float = 100.0  # largest risk cost of one cell
    guidance_scale: Optional[float] = None  # None: fixed at 1 (10 with no_risk_in_planner)
    no_risk_in_planner: bool = False  # ablation: learned cost only, same targets
    tmax: float = 0.25  # share of the map searched per training step
    seed: int = 1234
    device: str = field(default_factory=_default_device)
    out_dir: Optional[Path] = None  # default: model/risk_aware/<run name>
    resume: bool = False  # continue from out_dir/last.pt if it exists
    resume_from: Optional[Path] = None  # a run folder (or its last.pt) to continue from in out_dir
    limit: Optional[int] = None  # mazes per split, for smoke tests
    data: Optional[Path] = None  # dataset .npz; default: the repo's 32x32 mazes

    def run_name(self) -> str:
        sensors = "+".join(s.replace(" ", "").replace("%", "pct") for s in self.sensors)
        name = f"{sensors}_{self.estimator}_lambda{self.risk_weight:g}_seed{self.seed}"
        return name + ("_no-risk" if self.no_risk_in_planner else "")


def training_instances(maps, starts, goals, sensors: dict, rng, estimates, estimator) -> List[Instance]:
    """One instance per maze, read by a sensor picked at random, with fresh noise."""
    names = list(sensors)
    instances = []
    for i in range(len(maps)):
        truth = maps[i, 0].numpy() == 0
        start = tuple(int(v) for v in np.argwhere(starts[i, 0].numpy() == 1)[0])
        goal = tuple(int(v) for v in np.argwhere(goals[i, 0].numpy() == 1)[0])
        name = names[rng.integers(len(names))]
        reading = sensors[name].read(truth, start, goal, rng)
        instances.append(Instance(i, name, truth, start, goal, starts[i], goals[i], reading))
    attach_estimates(instances, estimates)
    return instances


def to_tensors(instances: Sequence[Instance], estimator: str, risk_weight: float):
    """Planner inputs (1 - Q, start, goal) plus target paths from risk-aware A*."""
    shape = instances[0].truth.shape
    free = np.stack([1.0 - inst.q[estimator] for inst in instances]).astype(np.float32)
    starts = np.stack([one_hot(inst.start, shape) for inst in instances])
    goals = np.stack([one_hot(inst.goal, shape) for inst in instances])
    targets = []
    for inst in instances:
        path = risk_aware_astar(inst.q[estimator], inst.start, inst.goal, risk_weight).path
        if path is None:
            raise RuntimeError(f"no target path for maze {inst.map_index} ({inst.sensor})")
        targets.append(path_to_mask(path, shape))
    as_tensor = lambda a: torch.from_numpy(a)[:, None]  # noqa: E731
    return as_tensor(free), as_tensor(starts), as_tensor(goals), as_tensor(np.stack(targets))


def check_gradients(model, tensors, device) -> None:
    """Fail early if no gradient reaches the network (training would silently do nothing).
    Runs on a copy so the real model's batch-norm statistics are untouched."""
    probe = copy.deepcopy(model).train()
    free, starts, goals, targets = (t[:20].to(device) for t in tensors)
    nn.L1Loss()(probe(free, starts, goals).histories, targets).backward()
    norm = sum(float(p.grad.abs().sum()) for p in probe.parameters() if p.grad is not None)
    if norm == 0.0:
        raise RuntimeError(
            "The planner passes no gradient to the network, so training would do nothing. "
            "Use PyTorch 1.12.1 (the repo's pin) or check fix_planner_gradients()."
        )


@torch.no_grad()
def validate(model, instances, tensors, device, batch_size) -> Dict[str, float]:
    """Loss, plus the share of validation routes with no true wall on the path mask
    (per sensor) and the mean number of cells searched."""
    model.eval()
    free, starts, goals, targets = tensors
    losses, safe, visited = [], [], []
    for offset in range(0, len(free), batch_size):
        batch = slice(offset, offset + batch_size)
        out = model(free[batch].to(device), starts[batch].to(device), goals[batch].to(device))
        losses.append(nn.L1Loss(reduction="sum")(out.histories, targets[batch].to(device)).item())
        paths = out.paths[:, 0].bool().cpu().numpy()
        for local, inst in enumerate(instances[batch]):
            safe.append(not np.any(paths[local] & inst.truth))
        visited += out.histories.sum((1, 2, 3)).cpu().tolist()
    sensor = np.array([inst.sensor for inst in instances])
    safe = np.array(safe)
    return {
        "val_loss": sum(losses) / targets.numel(),
        **{f"val_safe_{name}": float(safe[sensor == name].mean()) for name in dict.fromkeys(sensor)},
        "val_visited": float(np.mean(visited)),
    }


def _save_atomic(obj, path: Path) -> None:
    """Write then rename, so an interrupted run never leaves a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_log(path: Path, log: List[dict]) -> None:
    fieldnames = list(dict.fromkeys(k for row in log for k in row))
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log)
    os.replace(tmp, path)


def train(cfg: TrainConfig, log_fn=print) -> Path:
    """Train with ``cfg``; returns the path of the best checkpoint."""
    repo = find_repo()
    npz = Path(cfg.data) if cfg.data else dataset_file(repo)
    prior = wall_fraction(npz)
    sensors = select_sensors(prior, cfg.sensors)
    if cfg.estimator not in ("per-cell", "neighbours"):
        raise ValueError(f"unknown estimator {cfg.estimator!r}")
    if cfg.estimator == "neighbours" and any(isinstance(s, MultiLookSensor) for s in sensors.values()):
        raise ValueError("the neighbour estimate is not defined for the multi-look sensor (it ignores how often a cell was read)")
    out_dir = Path(cfg.out_dir) if cfg.out_dir else repo / "model" / "risk_aware" / cfg.run_name()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)

    # Everything that reseeds np.random comes first; the training seed is set after.
    estimates = (
        fit_neighbour_estimates(npz, sensors, prior, cfg.limit) if cfg.estimator == "neighbours" else None
    )
    val_instances = load_split(npz, "valid", sensors, cfg.limit)
    attach_estimates(val_instances, estimates)
    val_tensors = to_tensors(val_instances, cfg.estimator, cfg.risk_weight)

    np.random.seed(cfg.seed)  # the dataset draws start cells with np.random
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    train_loader = create_dataloader(str(npz), "train", 800, shuffle=False)

    if fix_planner_gradients():
        log_fn("Newer PyTorch detected: patched the planner's clamp so it trains as on PyTorch 1.12")
    planner_risk = 0.0 if cfg.no_risk_in_planner else cfg.risk_weight
    scale = cfg.guidance_scale or (10.0 if cfg.no_risk_in_planner else None)
    model = RiskAwareNeuralAstar(planner_risk, cfg.risk_cap, scale, Tmax=cfg.tmax).to(device)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=cfg.lr)
    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "sensors": list(cfg.sensors),
        "sensor_names": list(sensors),
        "sensor_specs": {name: repr(sensor) for name, sensor in sensors.items()},
        "planner_risk_weight": planner_risk,
        "guidance_scale": scale,
        "prior": prior,
        "encoder_input": "m+",
        "encoder_arch": "CNN",
        "encoder_depth": 4,
        "torch_version": torch.__version__,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    check_gradients(model, val_tensors, device)

    start_epoch, best, log = 1, float("inf"), []
    last_path = out_dir / "last.pt"
    if cfg.resume_from and not last_path.exists():
        # e.g. a run pulled from cloud storage into another folder: carry its checkpoints over
        source = Path(cfg.resume_from)
        source = source.parent if source.is_file() else source
        if not (source / "last.pt").exists():
            raise FileNotFoundError(f"--resume-from: no last.pt in {source}")
        for name in ("last.pt", "best.pt"):
            if (source / name).exists():
                shutil.copy2(source / name, out_dir / name)
        log_fn(f"Copied the checkpoints of {source} to {out_dir}")
    if (cfg.resume or cfg.resume_from) and last_path.exists():
        # Load on the CPU: random-number states must be restored from CPU tensors, and
        # load_state_dict moves weights and optimizer state to the model's device.
        state = torch_load(last_path, "cpu")
        changed = [k for k in RESUME_KEYS if state["config"].get(k) != config.get(k)]
        if changed:
            raise ValueError(f"cannot resume {last_path}: settings differ ({', '.join(changed)})")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best, log = state["epoch"] + 1, state["best"], state["log"]
        np.random.set_state(state["np_random"])
        torch.set_rng_state(state["torch_rng"])
        rng.bit_generator.state = state["rng"]
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        log_fn(f"Resuming from epoch {state['epoch']} ({last_path})")

    log_fn(
        f"Training on {device}; sensors {', '.join(sensors)}; {cfg.estimator} estimate; "
        f"target lambda {cfg.risk_weight:g}; planner risk weight {planner_risk:g}; output {out_dir}"
    )
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        maps, starts, goals, _ = next(iter(train_loader))  # new start cells every epoch
        if cfg.limit:
            maps, starts, goals = maps[: cfg.limit], starts[: cfg.limit], goals[: cfg.limit]
        instances = training_instances(maps, starts, goals, sensors, rng, estimates, cfg.estimator)
        free, start_t, goal_t, targets = to_tensors(instances, cfg.estimator, cfg.risk_weight)

        model.train()
        order = torch.randperm(len(free))
        train_losses = []
        for offset in range(0, len(free), cfg.batch_size):
            idx = order[offset : offset + cfg.batch_size]
            out = model(free[idx].to(device), start_t[idx].to(device), goal_t[idx].to(device))
            loss = nn.L1Loss()(out.histories, targets[idx].to(device))
            if not torch.isfinite(loss):  # a numerically broken search; skip rather than corrupt weights
                log_fn("  skipped a batch with a non-finite loss")
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
            **validate(model, val_instances, val_tensors, device, cfg.batch_size),
            "seconds": time.time() - t0,
        }
        log.append(row)
        saved = row["val_loss"] < best
        if saved:
            best = row["val_loss"]
            _save_atomic(
                {"state_dict": model.state_dict(), "config": config, "epoch": epoch, "metrics": row},
                out_dir / "best.pt",
            )
        _save_atomic(
            {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
                "epoch": epoch,
                "best": best,
                "log": log,
                "np_random": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "rng": rng.bit_generator.state,
            },
            last_path,
        )
        _write_log(out_dir / "log.csv", log)
        safe = "/".join(f"{v:.0%}" for k, v in row.items() if k.startswith("val_safe_"))
        log_fn(
            f"epoch {epoch:3d}  train {row['train_loss']:.4f}  val {row['val_loss']:.4f}  "
            f"safe {safe}  visited {row['val_visited']:.0f}  {row['seconds']:.0f}s"
            + ("  saved" if saved else "")
        )

    log_fn(f"Best checkpoint (lowest validation loss): {out_dir / 'best.pt'}")
    return out_dir / "best.pt"

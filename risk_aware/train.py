"""Train Risk-Aware Neural A* (see neural_astar.risk_aware.training).

Run from the repository root:

    # The first run's settings (multi-look sensor, per-cell estimate, lambda 200)
    python risk_aware/train.py

    # New settings: uniform sensors with the neighbour estimate
    python risk_aware/train.py --sensors uniform --estimator neighbours --risk-weight 1000

    # Pick up an interrupted run in the same folder
    python risk_aware/train.py --out-dir model/risk_aware/run1 --resume

    # Continue a run from another folder (e.g. pulled from cloud storage) into a new one
    python risk_aware/train.py --out-dir NEW_DIR --resume-from OLD_DIR

On a rented GPU (ml-infra), see risk_aware/README.md, "Training on a rented GPU".

About 20 s per epoch on a 2-core CPU (50 epochs). Computing the target paths
with classical A* runs on the CPU every epoch, so a GPU mainly speeds up the
network part.
"""

from __future__ import annotations

import argparse
import faulthandler
from pathlib import Path

from neural_astar.risk_aware.training import TrainConfig, train


def parse_args() -> TrainConfig:
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensors", nargs="+", default=list(d.sensors),
                   help="sensor or group names: uniform, multi-look, range, or single sensors such as 'R=12'")
    p.add_argument("--estimator", choices=("per-cell", "neighbours"), default=d.estimator)
    p.add_argument("--risk-weight", type=float, default=d.risk_weight,
                   help="lambda for the target paths and the planner's risk cost. 200 was the largest lambda "
                        "whose multi-look validation paths stayed within 10%% of thresholded A*'s length")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--risk-cap", type=float, default=d.risk_cap, help="largest risk cost of one cell")
    p.add_argument("--guidance-scale", type=float, default=d.guidance_scale,
                   help="largest learned cost per cell (learnable); default: fixed at 1, or 10 with --no-risk-in-planner")
    p.add_argument("--no-risk-in-planner", action="store_true",
                   help="ablation: the planner's cost is learned only; targets still come from risk-aware A*")
    p.add_argument("--tmax", type=float, default=d.tmax, help="share of the map searched per training step")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="where best.pt, last.pt, log.csv and config.json go (default: model/risk_aware/<run name>)")
    p.add_argument("--resume", action="store_true", help="continue from <out-dir>/last.pt if it exists")
    p.add_argument("--resume-from", type=Path, default=None,
                   help="continue the run in this folder (or this last.pt): its checkpoints are copied to "
                        "--out-dir first, unless --out-dir already has a last.pt")
    p.add_argument("--limit", type=int, default=None, help="mazes per split, for a quick smoke test")
    p.add_argument("--data", type=Path, default=None, help="dataset .npz (default: the repo's 32x32 mazes)")
    a = p.parse_args()
    return TrainConfig(
        sensors=tuple(a.sensors), estimator=a.estimator, risk_weight=a.risk_weight, epochs=a.epochs,
        batch_size=a.batch_size, lr=a.lr, risk_cap=a.risk_cap, guidance_scale=a.guidance_scale,
        no_risk_in_planner=a.no_risk_in_planner, tmax=a.tmax, seed=a.seed, device=a.device,
        out_dir=a.out_dir, resume=a.resume, resume_from=a.resume_from, limit=a.limit, data=a.data,
    )


if __name__ == "__main__":
    # A crash in native code (exit 139, seen on the rented GPUs with PyTorch 2.5.1) then
    # leaves the Python stack in the log. Resume such a run with --resume-from.
    faulthandler.enable()
    train(parse_args(), log_fn=lambda msg: print(msg, flush=True))

"""Risk-Aware Neural A*, checkpoint loading, and a PyTorch compatibility fix.

Risk-Aware Neural A* reads 1 - Q (the chance each cell is free) plus the start
and goal. The cost of a cell is

    guidance (learned by the upstream CNN encoder, between 0 and 1)
    + min(risk_weight * -log(1 - q), risk_cap)

and no cell is a hard wall. The planner avoids risky cells the way risk-aware
A* does; training only has to learn guidance that shortens the search. The cap
keeps the differentiable A*'s exp(-f) node selection from underflowing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch

from neural_astar.planner import NeuralAstar


class RiskAwareNeuralAstar(torch.nn.Module):
    def __init__(
        self,
        risk_weight: float,
        risk_cap: float = 100.0,
        guidance_scale: Optional[float] = None,
        encoder_input: str = "m+",
        encoder_arch: str = "CNN",
        encoder_depth: int = 4,
        Tmax: float = 1.0,
    ):
        super().__init__()
        self.net = NeuralAstar(
            encoder_input=encoder_input,
            encoder_arch=encoder_arch,
            encoder_depth=encoder_depth,
            const=guidance_scale,
            Tmax=Tmax,
        )
        self.risk_weight = float(risk_weight)
        self.risk_cap = float(risk_cap)

    def risk_cost(self, free_prob: torch.Tensor) -> torch.Tensor:
        return (self.risk_weight * -torch.log(free_prob.clamp_min(1e-6))).clamp_max(self.risk_cap)

    def forward(self, free_prob, start_maps, goal_maps, store_intermediate_results=False):
        guidance = self.net.encode(free_prob, start_maps, goal_maps)
        cost_maps = guidance + self.risk_cost(free_prob)
        no_walls = torch.ones_like(start_maps)
        return self.net.perform_astar(
            cost_maps, start_maps, goal_maps, no_walls, store_intermediate_results
        )

    @torch.no_grad()
    def with_constant_guidance(self, free_prob, start_maps, goal_maps, guidance: float):
        """The same search and risk cost with a constant in place of the network:
        shows how much of the saving in search effort the network provides."""
        cost_maps = torch.full_like(free_prob, guidance) + self.risk_cost(free_prob)
        return self.net.perform_astar(cost_maps, start_maps, goal_maps, torch.ones_like(start_maps))


def torch_load(path, device="cpu"):
    """torch.load on PyTorch 1.12 (no weights_only argument) and on newer versions."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_pretrained_neural_astar(checkpoint_path: Path, device="cpu") -> NeuralAstar:
    """The upstream Neural A* checkpoint (a Lightning file with ``planner.*`` weights)."""
    state = torch_load(checkpoint_path, device)["state_dict"]
    model = NeuralAstar(encoder_arch="CNN")
    model.load_state_dict(
        {k[len("planner.") :]: v for k, v in state.items() if k.startswith("planner.")}
    )
    return model.to(device).eval()


def default_pretrained_checkpoint(repo: Path) -> Path:
    found = sorted((Path(repo) / "model" / "mazes_032_moore_c8" / "lightning_logs").rglob("*.ckpt"))
    if not found:
        raise FileNotFoundError("no upstream Neural A* checkpoint under model/mazes_032_moore_c8")
    return found[-1]


def load_risk_aware(path: Path, device="cpu") -> Tuple[RiskAwareNeuralAstar, dict, dict]:
    """A checkpoint saved by risk_aware/train.py: (model in eval mode, config, checkpoint)."""
    checkpoint = torch_load(path, device)
    cfg = checkpoint["config"]
    model = RiskAwareNeuralAstar(
        cfg.get("planner_risk_weight", cfg["risk_weight"]),
        cfg["risk_cap"],
        cfg.get("guidance_scale"),
        encoder_input=cfg.get("encoder_input", "m+"),
        encoder_arch=cfg.get("encoder_arch", "CNN"),
        encoder_depth=cfg.get("encoder_depth", 4),
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), cfg, checkpoint


class _InclusiveClamp(torch.autograd.Function):
    """torch.clamp whose gradient also passes exactly at the limits, as in PyTorch 1.12."""

    @staticmethod
    def forward(ctx, x, low, high):
        ctx.save_for_backward(x)
        ctx.low, ctx.high = low, high
        return x.clamp(low, high)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        low = -float("inf") if ctx.low is None else ctx.low
        high = float("inf") if ctx.high is None else ctx.high
        return grad * ((x >= low) & (x <= high)).to(grad.dtype), None, None


class _TorchWithInclusiveClamp:
    """Stands in for ``torch`` inside the differentiable A* module; only clamp differs."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def clamp(x, min=None, max=None):
        return _InclusiveClamp.apply(x, min, max)


def fix_planner_gradients() -> bool:
    """Make the differentiable A* trainable on newer PyTorch.

    Newer PyTorch (seen on 2.x) gives torch.clamp a zero gradient exactly at its
    limits. The differentiable A* clamps the search history every step, and
    those values sit exactly at 0 or 1, so its gradient is zero everywhere and
    training silently changes nothing. PyTorch 1.12, which the repo pins, passes
    the gradient. This restores that behaviour inside the planner module only,
    and does nothing on versions that already behave that way. Returns True if
    it patched.
    """
    x = torch.tensor([0.0, 1.0], requires_grad=True)
    torch.clamp(x, 0, 1).sum().backward()
    if bool((x.grad == 1).all()):
        return False
    import neural_astar.planner.differentiable_astar as planner_module

    planner_module.torch = _TorchWithInclusiveClamp()
    return True

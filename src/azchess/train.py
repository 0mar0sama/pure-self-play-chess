from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .model import PolicyValueNetwork
from .replay import ReplayBuffer


def train_step(
    model: PolicyValueNetwork,
    optimizer: torch.optim.Optimizer,
    replay: ReplayBuffer,
    config: Config,
    device: str | torch.device = "cpu",
    rng: random.Random | None = None,
) -> dict[str, float]:
    device = torch.device(device)
    model.to(device)
    model.train()
    planes, policy_targets, value_targets = replay.sample(config.batch_size, rng=rng)
    planes = planes.to(device)
    policy_targets = policy_targets.to(device)
    value_targets = value_targets.to(device)

    policy_logits, values = model(planes)
    policy_loss = -(policy_targets * F.log_softmax(policy_logits, dim=1)).sum(dim=1).mean()
    value_loss = F.mse_loss(values, value_targets)
    loss = policy_loss + value_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    return {
        "loss": float(loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
    }


def save_checkpoint(
    path: str | Path,
    model: PolicyValueNetwork,
    optimizer: torch.optim.Optimizer | None = None,
    generation: int = 0,
    games_played: int = 0,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "config": model.config.to_dict(),
            "generation": generation,
            "games_played": games_played,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[PolicyValueNetwork, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = Config(**checkpoint["config"])
    model = PolicyValueNetwork(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint

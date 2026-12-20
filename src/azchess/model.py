from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .config import Config
from .encoding import POLICY_SIZE


class ResidualBlock(nn.Module):
    def __init__(self, filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class PolicyValueNetwork(nn.Module):
    """Residual policy/value network for pure self-play chess."""

    def __init__(self, config: Config | None = None):
        super().__init__()
        self.config = config or Config()
        filters = self.config.filters

        self.input_conv = nn.Conv2d(
            self.config.input_planes, filters, kernel_size=3, padding=1, bias=False
        )
        self.input_bn = nn.BatchNorm2d(filters)
        self.blocks = nn.Sequential(
            *(ResidualBlock(filters) for _ in range(self.config.residual_blocks))
        )

        self.policy_conv = nn.Conv2d(filters, 73, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(73)

        self.value_conv = nn.Conv2d(filters, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(64, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.input_bn(self.input_conv(x)))
        x = self.blocks(x)

        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy_logits = policy.permute(0, 2, 3, 1).reshape(-1, POLICY_SIZE)

        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.reshape(value.shape[0], -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value)).squeeze(-1)
        return policy_logits, value

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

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
    """Residual policy/value network for pure self-play chess.

    Fixed-v2 head changes (2026-12-23 review):
    - Policy head has NO ReLU.  The old ReLU zeroed 89-96% of logits
      exactly (mate logit pre-ReLU -1.55 -> 0.0, prior ~4e-6) and
      annihilated the gradient whenever the target wanted a move the
      net currently rated below zero -- the mechanism that kept mate
      priors at ~1e-6 for 59k games.  Logits are now raw
      ``BN(conv)`` permuted to (batch, 4672); legal masking happens
      in the loss / search, not by squashing logits.
    - Value head widens from a 1-channel bottleneck (94% of value_fc1
      units dead) to ``config.value_channels`` (default 8):
      ``value_conv: filters -> value_channels``,
      ``value_bn(value_channels)``,
      ``value_fc1: Linear(value_channels * 64, 256)``.  Old
      1-channel checkpoints still load: ``load_checkpoint`` infers
      ``value_channels`` from the state dict, and
      ``scripts/surgery_fixed_v2.py`` widens 1 -> 8 preserving the
      value function exactly.

    Fixed-v5 note (2026-12-23 review v3 #1): widening was not
    enough -- by 72,800 games 89-92% of value_fc1 units were dead
    again (fc1 input is ReLU output >= 0, fc1 weight mean -0.0156
    over 512 inputs, so mean pre-activation is strongly negative
    and units that fall off stay off).  The activation stays ReLU:
    LeakyReLU/GELU would change the function of every dead unit
    (pre ~ -9, fc2 column norm ~0.94) and cannot be made
    function-preserving.  Instead ``scripts/surgery_fixed_v5.py``
    revives dead rows (small random reinit centered at
    pre-activation ~0, fc2 columns near-zero) preserving the
    function to measured near-zero diff.  Re-death is possible;
    dead fraction must be monitored per chunk, not assumed fixed.
    """

    def __init__(self, config: Config | None = None):
        super().__init__()
        self.config = config or Config()
        filters = self.config.filters
        # getattr: tolerate duck-typed/older config objects.
        value_channels = int(getattr(self.config, "value_channels", 8))

        self.input_conv = nn.Conv2d(
            self.config.input_planes, filters, kernel_size=3, padding=1, bias=False
        )
        self.input_bn = nn.BatchNorm2d(filters)
        self.blocks = nn.Sequential(
            *(ResidualBlock(filters) for _ in range(self.config.residual_blocks))
        )

        self.policy_conv = nn.Conv2d(filters, 73, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(73)

        self.value_conv = nn.Conv2d(filters, value_channels, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(value_channels)
        self.value_fc1 = nn.Linear(value_channels * 64, 256)
        # Fixed-v4: 3-way WDL head (win/draw/loss logits).  Scalar
        # value = P(win) - P(loss), so every consumer (search,
        # ONNX "value" output, probes, resignation) is unchanged.
        # Legacy checkpoints have Linear(256, 1) + tanh; the shape
        # is inferred in load_checkpoint (config.wdl_head).
        self.wdl_head = bool(getattr(self.config, "wdl_head", True))
        self.value_fc2 = nn.Linear(256, 3 if self.wdl_head else 1)

    def forward_wdl(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """(policy_logits, scalar value, WDL logits or None).

        WDL logits are (batch, 3) = [win, draw, loss] from the
        side-to-move perspective; scalar value = softmax(win) -
        softmax(loss).  Legacy scalar head returns None for WDL.
        """
        x = F.relu(self.input_bn(self.input_conv(x)))
        x = self.blocks(x)

        # No ReLU: raw logits (see class docstring).
        policy = self.policy_bn(self.policy_conv(x))
        policy_logits = policy.permute(0, 2, 3, 1).reshape(-1, POLICY_SIZE)

        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.reshape(value.shape[0], -1)
        value = F.relu(self.value_fc1(value))
        head = self.value_fc2(value)
        if self.wdl_head:
            probs = torch.softmax(head, dim=-1)
            scalar = probs[:, 0] - probs[:, 2]
            return policy_logits, scalar, head
        return policy_logits, torch.tanh(head).squeeze(-1), None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        policy_logits, value, _wdl = self.forward_wdl(x)
        return policy_logits, value

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

"""Grow a checkpoint to a wider/deeper net, preserving its function.

Net2Net-style growth for PolicyValueNetwork:
- Widening (filters 32 -> 64): new channels replicate the old ones with tiny
  symmetry-breaking noise; every conv that reads the trunk has its weights
  halved across the two channel halves, so trunk activations and head
  outputs are preserved (up to the noise).
- Deepening (blocks 2 -> 4): new residual blocks start as identity
  (conv2 = 0, bn2 = identity), so they pass the trunk through unchanged
  while still receiving gradient through conv2.

The grown net therefore plays (nearly) identically to the source checkpoint
but has extra capacity that training can actually use. Pure self-play is
preserved: the only weights it inherits are its own.

Example:
    python scripts/widen_checkpoint.py \
        --checkpoint checkpoints/laptop-v4/checkpoint-010000.pt \
        --out checkpoints/laptop-v4/checkpoint-010000-grown4x64.pt \
        --blocks 4 --filters 64
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from azchess.config import Config
from azchess.model import PolicyValueNetwork
from azchess.train import load_checkpoint

NOISE_REL = 0.001  # noise std as a fraction of each tensor's own std


def _noise_like(tensor: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    scale = float(tensor.std()) * NOISE_REL
    if scale == 0.0:
        scale = 1e-4
    return torch.randn(tensor.shape, generator=gen) * scale


def _widen_conv_reading_trunk(
    new_conv: nn.Conv2d, old_conv: nn.Conv2d, old_f: int, gen: torch.Generator
) -> None:
    """Conv whose input is the trunk: duplicate input channels, halve weights.

    Handles both cases: output is trunk-sized (residual convs, also widen
    output by replication) or fixed-size (policy/value heads).
    """
    with torch.no_grad():
        new_conv.weight.zero_()
        w = old_conv.weight.data
        out_old = w.shape[0]
        # Input halves each contribute half, preserving the sum.
        new_conv.weight.data[:out_old, :old_f] = w / 2
        new_conv.weight.data[:out_old, old_f : 2 * old_f] = w / 2 + _noise_like(w / 2, gen)
        if new_conv.weight.shape[0] > out_old:
            # Output is trunk-sized too: replicate output channels.
            new_conv.weight.data[out_old:, :old_f] = w / 2 + _noise_like(w / 2, gen)
            new_conv.weight.data[out_old:, old_f : 2 * old_f] = w / 2 + _noise_like(w / 2, gen)
        if new_conv.bias is not None and old_conv.bias is not None:
            new_conv.bias.data[:out_old] = old_conv.bias.data
            if new_conv.bias.shape[0] > out_old:
                new_conv.bias.data[out_old:] = old_conv.bias.data


def _widen_bn(new_bn: nn.BatchNorm2d, old_bn: nn.BatchNorm2d, old_f: int) -> None:
    with torch.no_grad():
        for name in ("weight", "bias", "running_mean", "running_var"):
            old = getattr(old_bn, name).data
            new = getattr(new_bn, name).data
            new[:old_f] = old
            if new.shape[0] > old_f:
                new[old_f : 2 * old_f] = old
        new_bn.num_batches_tracked.copy_(old_bn.num_batches_tracked)


def _identity_block(block: nn.Module, gen: torch.Generator) -> None:
    """Make a residual block an identity map that still receives gradient."""
    with torch.no_grad():
        # conv1: small random so its activations are varied; bn1 identity.
        nn.init.kaiming_normal_(block.conv1.weight, generator=gen)
        block.conv1.weight.mul_(0.1)
        block.bn1.weight.fill_(1.0)
        block.bn1.bias.zero_()
        block.bn1.running_mean.zero_()
        block.bn1.running_var.fill_(1.0)
        # conv2 = 0 and bn2 identity => residual branch outputs exactly 0,
        # block returns relu(residual) = residual (trunk is post-ReLU).
        block.conv2.weight.zero_()
        block.bn2.weight.fill_(1.0)
        block.bn2.bias.zero_()
        block.bn2.running_mean.zero_()
        block.bn2.running_var.fill_(1.0)


def grow_model(
    old: PolicyValueNetwork, blocks: int, filters: int, seed: int = 1234
) -> PolicyValueNetwork:
    old_cfg = old.config
    if filters != 2 * old_cfg.filters:
        raise ValueError("widening currently supports exactly doubling filters")
    if blocks < old_cfg.residual_blocks:
        raise ValueError("deepening only: blocks must be >= source blocks")
    gen = torch.Generator().manual_seed(seed)
    old_f = old_cfg.filters

    new_cfg = copy.deepcopy(old_cfg)
    new_cfg.residual_blocks = blocks
    new_cfg.filters = filters
    new = PolicyValueNetwork(new_cfg)

    with torch.no_grad():
        # Input conv: output widened by replication (+noise), input unchanged.
        new.input_conv.weight.data[:old_f] = old.input_conv.weight.data
        new.input_conv.weight.data[old_f:] = (
            old.input_conv.weight.data + _noise_like(old.input_conv.weight.data, gen)
        )
        _widen_bn(new.input_bn, old.input_bn, old_f)

        for i, old_block in enumerate(old.blocks):
            new_block = new.blocks[i]
            _widen_conv_reading_trunk(new_block.conv1, old_block.conv1, old_f, gen)
            _widen_bn(new_block.bn1, old_block.bn1, old_f)
            _widen_conv_reading_trunk(new_block.conv2, old_block.conv2, old_f, gen)
            _widen_bn(new_block.bn2, old_block.bn2, old_f)
        for i in range(old_cfg.residual_blocks, blocks):
            _identity_block(new.blocks[i], gen)

        _widen_conv_reading_trunk(new.policy_conv, old.policy_conv, old_f, gen)
        new.policy_bn.load_state_dict(old.policy_bn.state_dict())
        _widen_conv_reading_trunk(new.value_conv, old.value_conv, old_f, gen)
        new.value_bn.load_state_dict(old.value_bn.state_dict())
        new.value_fc1.load_state_dict(old.value_fc1.state_dict())
        new.value_fc2.load_state_dict(old.value_fc2.state_dict())
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--filters", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    old, checkpoint = load_checkpoint(args.checkpoint, device="cpu")
    new = grow_model(old, args.blocks, args.filters, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": new.state_dict(),
            "optimizer_state_dict": None,
            "config": new.config.to_dict(),
            "generation": checkpoint.get("generation", 0),
            "games_played": checkpoint.get("games_played", 0),
            "grown_from": str(args.checkpoint),
            "grown_from_games": checkpoint.get("games_played", 0),
        },
        out,
    )
    print(
        f"GROWN {old.config.residual_blocks}x{old.config.filters} "
        f"({old.parameter_count()} params) -> {args.blocks}x{args.filters} "
        f"({new.parameter_count()} params) saved {out}"
    )


if __name__ == "__main__":
    main()

"""Fixed-v2 checkpoint surgery: widen the value head 1 -> 8 channels.

WARNING (2026-12-23 deep review F1): the zeroed channels 1-7 this
tool creates are a double-zero saddle and can never learn.  Always
follow it with scripts/revive_value_head.py, which randomises
the new conv channels + resets their BN while keeping
fc1 columns at 0, preserving the value function exactly.

Real checkpoint transform (not a demo).  Takes a pre-fix checkpoint
(value_channels=1, trained with the policy-head ReLU + unmasked CE)
and produces a fixed-v2 checkpoint that:

- copies every weight unchanged except the value head;
- value_conv: channel 0 = old channel, channels 1-7 = 0;
- value_bn: channel 0 = old gamma/beta/running stats; new channels
  gamma=0, beta=0, running_mean=0, running_var=1 (so they output
  exactly 0 and contribute nothing until training moves them);
- value_fc1: old 64 columns -> the channel-0 block (columns 0:64,
  since the flattened value tensor is channel-major: index =
  channel*64 + rank*8 + file), all other columns 0; bias copied.
  The value function is therefore preserved EXACTLY (verified
  < 1e-5 below; in practice 0.0), while 7 fresh channels give the
  head capacity the 1-channel bottleneck (94% dead fc1 units) lacked;
- policy: weights unchanged.  The only policy change is the code
  change (ReLU removed from the policy head), verified/reported as
  max |new_logits - relu(new_logits)| and the mate-position prior
  before (ReLU + legal softmax) vs after (raw logits, legal softmax);
- optimizer state is DROPPED (fresh optimizer on resume): parameter
  shapes changed, so Adam moments cannot carry over honestly;
- config: stored config with the fixed-v2 recipe defaults merged over
  it (c_puct=0.8, fpu_reduction=0.2, dirichlet_fraction=0.1,
  temperature_plies=20, value_channels=8, value_loss_weight=2.0,
  forced_budget=12, forced_uniform_floor=4, no_resign_fraction=0.1,
  pool_fraction=0.25, recency_alpha=0.5, mirror_augment=True,
  grad_clip=1.0, ema_decay=0.999); architecture and run fields
  (simulations, batch size, ...) and games_played are preserved.

Purity: no human games, no opening book, no Stockfish labels, no hand
evaluation -- the new net inherits only its own self-play weights.

Example:
    python scripts/surgery_fixed_v2.py \
        --in checkpoints/grown4x64-forced-ort/checkpoint-059400.pt \
        --out checkpoints/grown4x64-fixed-v2/checkpoint-059400.pt
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import chess
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from azchess.config import Config
from azchess.encoding import encode_board, legal_move_indices
from azchess.model import PolicyValueNetwork
from azchess.train import load_checkpoint

MATE_FEN = "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1"  # Ra8#
MATE_UCI = "a1a8"

# Recipe fields reset to the fixed-v2 defaults in the saved config.
FIXED_V2_RECIPE = {
    "c_puct": 0.8,
    "fpu_reduction": 0.2,
    "dirichlet_fraction": 0.1,
    "temperature_plies": 20,
    "value_channels": 8,
    "value_loss_weight": 2.0,
    "forced_budget": 12,
    "forced_uniform_floor": 4,
    "no_resign_fraction": 0.1,
    "pool_fraction": 0.25,
    "recency_alpha": 0.5,
    "mirror_augment": True,
    "grad_clip": 1.0,
    "ema_decay": 0.999,
}


def widen_value_head(
    old: PolicyValueNetwork, value_channels: int = 8
) -> PolicyValueNetwork:
    """Return a copy of ``old`` with the value head widened, value-exact."""
    old_channels = int(old.config.value_channels)
    if value_channels < old_channels:
        raise ValueError(
            f"cannot shrink value head {old_channels} -> {value_channels}"
        )
    new_config = copy.deepcopy(old.config)
    new_config.value_channels = value_channels
    for key, value in FIXED_V2_RECIPE.items():
        if key != "value_channels":
            setattr(new_config, key, value)
    new_config.validate()
    new = PolicyValueNetwork(new_config)

    state = {k: v.clone() for k, v in old.state_dict().items()}
    with torch.no_grad():
        # value_conv: (old_c, filters, 1, 1) -> (new_c, filters, 1, 1)
        conv = torch.zeros(
            value_channels, *old.value_conv.weight.shape[1:],
            dtype=old.value_conv.weight.dtype,
        )
        conv[:old_channels] = old.value_conv.weight
        state["value_conv.weight"] = conv

        # value_bn: new channels gamma=0, beta=0, mean=0, var=1.
        for name, fill in (
            ("weight", 0.0), ("bias", 0.0),
            ("running_mean", 0.0), ("running_var", 1.0),
        ):
            old_tensor = getattr(old.value_bn, name)
            tensor = torch.full(
                (value_channels,), fill, dtype=old_tensor.dtype
            )
            tensor[:old_channels] = old_tensor
            state[f"value_bn.{name}"] = tensor
        state["value_bn.num_batches_tracked"] = (
            old.value_bn.num_batches_tracked.clone()
        )

        # value_fc1: (256, old_c*64) -> (256, new_c*64), channel-major
        # flattening, so old channel c occupies columns c*64:(c+1)*64
        # in both layouts; everything else zero.  Bias copied as-is.
        fc1 = torch.zeros(
            old.value_fc1.weight.shape[0], value_channels * 64,
            dtype=old.value_fc1.weight.dtype,
        )
        fc1[:, : old_channels * 64] = old.value_fc1.weight
        state["value_fc1.weight"] = fc1
        state["value_fc1.bias"] = old.value_fc1.bias.clone()

    new.load_state_dict(state, strict=True)
    return new


def _legal_prior(logits: torch.Tensor, board: chess.Board, move: chess.Move,
                 relu: bool) -> tuple[float, float]:
    indices = legal_move_indices(board)
    legal = torch.tensor(sorted(indices.values()), dtype=torch.long)
    legal_logits = logits[legal]
    if relu:
        legal_logits = torch.relu(legal_logits)
    prior = torch.softmax(legal_logits, dim=0)
    position = sorted(indices.values()).index(indices[move])
    return float(logits[indices[move]]), float(prior[position])


def verify(old: PolicyValueNetwork, new: PolicyValueNetwork) -> dict:
    """Check value preservation and quantify the ReLU-removal effect."""
    old.eval()
    new.eval()
    generator = torch.Generator().manual_seed(0)
    mate_board = chess.Board(MATE_FEN)
    planes = int(old.config.input_planes)
    positions = torch.cat(
        [
            torch.from_numpy(
                encode_board(chess.Board(), input_planes=planes)).unsqueeze(0),
            torch.from_numpy(
                encode_board(mate_board, input_planes=planes)).unsqueeze(0),
            # Random binary planes: value must match on ANY input, not
            # just real positions, since the new channels output 0.
            (torch.rand(16, planes, 8, 8, generator=generator) > 0.5).float(),
        ]
    )
    with torch.no_grad():
        old_logits, old_values = old(positions)
        new_logits, new_values = new(positions)
        # Dead value_fc1 units over these positions (new net).
        trunk = torch.relu(new.input_bn(new.input_conv(positions)))
        trunk = new.blocks(trunk)
        value_hidden = torch.relu(
            new.value_bn(new.value_conv(trunk))
        ).reshape(len(positions), -1)
        fc1_out = new.value_fc1(value_hidden)
        dead_fraction = float((fc1_out.max(dim=0).values <= 0).float().mean())

    value_diff = float((old_values - new_values).abs().max())
    policy_diff = float((old_logits - new_logits).abs().max())
    # Old code applied ReLU to these same logits; that is the entire
    # policy change.  Report its size and the mate prior before/after.
    relu_effect = float((new_logits - torch.relu(new_logits)).abs().max())
    mate_move = chess.Move.from_uci(MATE_UCI)
    mate_logit, mate_prior_before = _legal_prior(
        new_logits[1], mate_board, mate_move, relu=True
    )
    _, mate_prior_after = _legal_prior(
        new_logits[1], mate_board, mate_move, relu=False
    )
    report = {
        "value_max_abs_diff": value_diff,
        "policy_max_abs_diff_same_code": policy_diff,
        "policy_relu_removal_max_abs_effect": relu_effect,
        "mate_logit": mate_logit,
        "mate_prior_before_relu": mate_prior_before,
        "mate_prior_after": mate_prior_after,
        "value_fc1_dead_unit_fraction": dead_fraction,
        "value_start": float(new_values[0]),
        "value_mate_in_1": float(new_values[1]),
    }
    assert value_diff < 1e-5, f"value not preserved: max diff {value_diff}"
    assert policy_diff < 1e-6, f"policy weights changed: max diff {policy_diff}"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--value-channels", type=int, default=8)
    args = parser.parse_args()

    old, checkpoint = load_checkpoint(args.input, device="cpu")
    print(
        f"loaded {args.input}: {old.config.residual_blocks}x"
        f"{old.config.filters}, value_channels={old.config.value_channels}, "
        f"games_played={checkpoint.get('games_played', 0)}, "
        f"params={old.parameter_count()}"
    )
    new = widen_value_head(old, value_channels=args.value_channels)
    report = verify(old, new)
    for key, value in report.items():
        print(f"  {key}: {value:.6g}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": new.state_dict(),
        # Dropped on purpose: shapes changed, Adam moments cannot carry.
        "optimizer_state_dict": None,
        "config": new.config.to_dict(),
        "generation": checkpoint.get("generation", 0),
        "games_played": checkpoint.get("games_played", 0),
        "surgery_from": str(args.input),
        "surgery": "fixed_v2 value head "
                   f"{old.config.value_channels}->{args.value_channels} channels",
        "recipe": {
            "recipe_version": "fixed-v2", "simulations": 128,
            "forced_playouts": True, "forced_budget": 12,
            "forced_uniform_floor": 4, "c_puct": 0.8,
            "fpu_reduction": 0.2, "dirichlet_alpha": 0.3,
            "dirichlet_fraction": 0.1, "temperature_plies": 20,
            "value_channels": args.value_channels,
        },
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, out)
    print(
        f"SAVED {out}: value_channels={new.config.value_channels}, "
        f"params={new.parameter_count()}, games_played="
        f"{payload['games_played']}, optimizer dropped (fresh on resume), "
        f"config c_puct={new.config.c_puct} "
        f"dirichlet_fraction={new.config.dirichlet_fraction} "
        f"temperature_plies={new.config.temperature_plies}"
    )


if __name__ == "__main__":
    main()

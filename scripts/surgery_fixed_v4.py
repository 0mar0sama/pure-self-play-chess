"""Fixed-v4 surgery bundle (2026-12-23, Omar approved).

Transforms a fixed-v2 checkpoint (18 planes, scalar tanh value)
into fixed-v4 (20 planes, WDL value head) EXACTLY function-
preserving, for raw weights, EMA weights and Adam optimizer state:

1. Repetition planes: input_conv weight [F,18,3,3] -> [F,20,3,3]
   with channels 18/19 zero-initialised.  The new planes (position
   occurrence count >=2 / >=3) therefore contribute exactly 0 to
   every output at surgery, whatever their values, while their
   gradient is nonzero as soon as a repeated position is trained
   on (verified below -- the test the value-head widening lacked).
2. WDL head: value_fc2 [1,256] -> [3,256] with rows
   [2w, 0, -2w] and bias [2b, ln2, -2b].  With a = w.h + b the
   logits are [2a, ln2, -2a], and
       P(win) - P(loss) = 2 sinh(2a) / (2 cosh(2a) + 2)
                        = sinh(2a) / (cosh(2a) + 1) = tanh(a)
   exactly, so the scalar value is preserved to float precision,
   not approximately.  P(draw) at a=0 is 1/2.
3. Optimizer Adam moments are transformed with the same linear
   maps (input channels zero-padded; WDL rows scaled [2,0,-2] for
   exp_avg and [4,0,4] for exp_avg_sq), so training continues
   without an optimizer reset.
4. Config/recipe updated to fixed-v4 (pool fraction 0.15, pool lag
   3000 -- the recipe dict is built by train_loop_rust.build_recipe
   itself so the resume guard compares like with like).

Verification (run before writing, abort on failure): policy logits
+ scalar value preserved on deterministic positions including
repeated positions, for raw and EMA; gradients into the new input
channels and all WDL rows are nonzero.

Usage:
    .venv/bin/python scripts/surgery_fixed_v4.py \
        --in checkpoints/grown4x64-fixed-v2/checkpoint-064400.pt \
        --out checkpoints/grown4x64-fixed-v4/checkpoint-064400.pt \
        --pool-checkpoint checkpoints/grown4x64-fixed-v2/checkpoint-061400.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import chess
import numpy as np
import torch
import torch.nn.functional as F

from azchess.config import Config
from azchess.encoding import encode_board
from azchess.model import PolicyValueNetwork
from azchess.train import load_checkpoint, make_optimizer, save_checkpoint


def transform_state_dict(state: dict) -> dict:
    """18-plane scalar-head state dict -> 20-plane WDL state dict."""
    out = {}
    for key, tensor in state.items():
        if key == "input_conv.weight":
            assert tensor.shape[1] == 18, tensor.shape
            padded = torch.zeros(
                tensor.shape[0], 20, tensor.shape[2], tensor.shape[3],
                dtype=tensor.dtype)
            padded[:, :18] = tensor
            out[key] = padded
        elif key == "value_fc2.weight":
            assert tensor.shape[0] == 1, tensor.shape
            out[key] = torch.cat(
                [2 * tensor, torch.zeros_like(tensor), -2 * tensor], dim=0)
        elif key == "value_fc2.bias":
            assert tensor.shape[0] == 1, tensor.shape
            out[key] = torch.tensor(
                [2 * float(tensor[0]), math.log(2.0), -2 * float(tensor[0])],
                dtype=tensor.dtype)
        else:
            out[key] = tensor.clone()
    return out


def transform_optimizer_state(old_model, new_model, optimizer_state: dict,
                              lr: float) -> dict:
    """Map Adam moments through the surgery linear transforms."""
    old_opt = make_optimizer(old_model, old_model.config, lr=lr)
    old_opt.load_state_dict(copy.deepcopy(optimizer_state))
    # id(param) -> name, via the old model's named parameters.
    name_by_id = {id(p): n for n, p in old_model.named_parameters()}
    moments: dict[str, dict] = {}
    for group in old_opt.param_groups:
        for param in group["params"]:
            name = name_by_id[id(param)]
            state = old_opt.state.get(param, {})
            moments[name] = {k: (v.clone() if torch.is_tensor(v) else v)
                             for k, v in state.items()}

    new_opt = make_optimizer(new_model, new_model.config, lr=lr)
    # Preserve hyperparameter groups (weight decay split, betas...).
    for new_group, old_group in zip(new_opt.param_groups,
                                    old_opt.param_groups):
        for key, value in old_group.items():
            if key != "params":
                new_group[key] = value
        new_group["lr"] = lr
    new_name_by_id = {id(p): n for n, p in new_model.named_parameters()}
    for group in new_opt.param_groups:
        for param in group["params"]:
            name = new_name_by_id[id(param)]
            state = moments.get(name, {})
            new_state = {}
            for key, value in state.items():
                if not torch.is_tensor(value) or value.ndim == 0:
                    new_state[key] = value
                elif name == "input_conv.weight":
                    padded = torch.zeros_like(param)
                    padded[:, :18] = value
                    new_state[key] = padded
                elif name in ("value_fc2.weight", "value_fc2.bias"):
                    scale = (4.0 if key == "exp_avg_sq" else 2.0)
                    zero = torch.zeros_like(value)
                    new_state[key] = torch.cat(
                        [scale * value, zero, -scale * value
                         if key != "exp_avg_sq" else scale * value], dim=0)
                else:
                    new_state[key] = value.clone()
            if new_state:
                new_opt.state[param] = new_state
    return new_opt.state_dict()


def probe_boards() -> list[chess.Board]:
    boards = [chess.Board(), chess.Board(
        "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")]
    # Repeated positions: startpos 2nd and 3rd occurrence.
    for plies in (4, 8):
        board = chess.Board()
        for move in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
            board.push_uci(move)
            if board.ply() == plies:
                break
        boards.append(board)
    rng = random.Random(20261223)
    for _ in range(60):
        board = chess.Board()
        for _ in range(rng.randrange(0, 90)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        boards.append(board)
    return boards


def verify(old_model, new_model, label: str) -> dict:
    boards = probe_boards()
    old_planes = torch.from_numpy(np.stack(
        [encode_board(b, input_planes=18) for b in boards]).astype(np.float32))
    new_planes = torch.from_numpy(np.stack(
        [encode_board(b, input_planes=20) for b in boards]).astype(np.float32))
    # Repetition planes must actually be exercised by the probe set.
    assert float(new_planes[:, 18].max()) == 1.0, "no 2nd-occurrence probe"
    assert float(new_planes[:, 19].max()) == 1.0, "no 3rd-occurrence probe"
    old_model.eval()
    new_model.eval()
    with torch.no_grad():
        old_logits, old_value = old_model(old_planes)
        new_logits, new_value, wdl = new_model.forward_wdl(new_planes)
    policy_diff = float((old_logits - new_logits).abs().max())
    value_diff = float((old_value - new_value).abs().max())
    assert policy_diff == 0.0, f"{label}: policy diff {policy_diff}"
    assert value_diff < 1e-6, f"{label}: value diff {value_diff}"

    # Gradient flow into new parameters (the F1 lesson: assert
    # gradients, not just shapes/zeroing).
    new_model.train()
    logits, value, wdl_logits = new_model.forward_wdl(new_planes)
    targets = torch.tensor(
        [1.0 if i % 3 == 0 else (-1.0 if i % 3 == 1 else 0.0)
         for i in range(len(boards))])
    from azchess.train import wdl_loss
    loss = logits.square().mean() + 2.0 * wdl_loss(wdl_logits, targets)
    new_model.zero_grad()
    loss.backward()
    input_grad = new_model.input_conv.weight.grad
    assert input_grad is not None
    rep_grad_norms = [float(input_grad[:, c].norm()) for c in (18, 19)]
    fc2_grad = new_model.value_fc2.weight.grad
    assert fc2_grad is not None
    wdl_row_grad_norms = [float(fc2_grad[r].norm()) for r in range(3)]
    assert all(g > 0 for g in rep_grad_norms), rep_grad_norms
    assert all(g > 0 for g in wdl_row_grad_norms), wdl_row_grad_norms
    new_model.zero_grad()
    new_model.eval()
    return {
        "label": label,
        "policy_max_abs_diff": policy_diff,
        "value_max_abs_diff": value_diff,
        "rep_channel_grad_norms": rep_grad_norms,
        "wdl_row_grad_norms": wdl_row_grad_norms,
        "probe_positions": len(boards),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool-checkpoint", required=True,
                    help="initial lagged pool opponent (recipe record)")
    ap.add_argument("--pool-games", type=int, required=True)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing output checkpoint")
    args = ap.parse_args()

    in_path, out_path = Path(args.inp), Path(args.out)
    if out_path.exists() and not args.force:
        raise SystemExit(f"output exists: {out_path} (pass --force to replace)")
    old_model, checkpoint = load_checkpoint(in_path, device="cpu")
    games = int(checkpoint["games_played"])
    if int(old_model.config.input_planes) != 18 or old_model.wdl_head:
        raise SystemExit("input checkpoint is not 18-plane scalar-head; "
                         "refusing double surgery")

    new_config = Config.from_dict(old_model.config.to_dict())
    new_config.input_planes = 20
    new_config.wdl_head = True
    new_config.pool_fraction = 0.15
    new_model = PolicyValueNetwork(new_config)
    new_model.load_state_dict(transform_state_dict(checkpoint["model_state_dict"]))

    reports = [verify(old_model, new_model, "raw")]
    ema_state = checkpoint.get("ema_state_dict")
    new_ema = None
    if ema_state:
        new_ema = transform_state_dict(ema_state)
        ema_model = PolicyValueNetwork(new_config)
        ema_model.load_state_dict(new_ema)
        old_ema_model = PolicyValueNetwork(old_model.config)
        old_ema_model.load_state_dict(ema_state)
        reports.append(verify(old_ema_model, ema_model, "ema"))

    lr = float((checkpoint.get("recipe") or {}).get("lr", 5e-4))
    new_optimizer_state = None
    if checkpoint.get("optimizer_state_dict"):
        new_optimizer_state = transform_optimizer_state(
            old_model, new_model, checkpoint["optimizer_state_dict"], lr)

    # Recipe built by the training loop itself (like-with-like guard).
    import train_loop_rust as loop
    loop_args = loop.build_parser().parse_args([
        "--resume", str(out_path), "--target-games", str(games + 100),
        "--checkpoint-dir", str(out_path.parent),
        "--replay-path", str(out_path.parent / "replay-buffer.npz"),
        "--pool-checkpoint", args.pool_checkpoint,
    ])
    loop.apply_config(loop_args, new_config, lr)
    recipe = loop.build_recipe(
        loop_args, new_config, Path(args.pool_checkpoint),
        args.pool_games, lr, "schedule(train.lr_for_games)")
    # apply_config may have touched config fields; architecture is fixed.
    new_config.input_planes = 20
    new_config.wdl_head = True
    new_model.config = new_config

    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra = {"recipe": recipe, "surgery": {
        "from": str(in_path), "bundle": "fixed-v4",
        "verification": reports,
    }}
    if new_ema is not None:
        extra["ema_state_dict"] = new_ema

    class _Opt:
        def state_dict(self):
            return new_optimizer_state

    save_checkpoint(out_path, new_model,
                    optimizer=_Opt() if new_optimizer_state else None,
                    generation=int(checkpoint.get("generation", 0)),
                    games_played=games, extra=extra)
    print(json.dumps({
        "out": str(out_path), "games_played": games,
        "verification": reports, "recipe": recipe,
    }, indent=2))
    print(f"SURGERY-OK {in_path} -> {out_path} games={games}")


if __name__ == "__main__":
    main()

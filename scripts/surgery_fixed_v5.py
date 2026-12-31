"""Fixed-v5 surgery bundle (2026-12-23 review v3 #1/#2/#3/#6).

Transforms a fixed-v4 checkpoint (20 planes, WDL head, dead value
head, dead plane-19 channel) into fixed-v5:

1. Value-head revival (finding 1): 89-92% of value_fc1 units were
   dead at 72,800 (pre-activation <= 0 on every probe position;
   fc1 input is ReLU output >= 0 and fc1 weight mean is -0.0156
   over 512 inputs, so mean pre-activation is strongly negative
   and units that fall off stay off).  Dead rows are reinitialised
   small-random with the bias shifted so pre-activation is centred
   near 0 on the probe set (~50% active, pre std ~1), and their
   value_fc2 columns are set small-random (default std 0.002;
   --fc2-scale 0 is exactly function-preserving on any position
   where the revived units were dead).  Alive rows/columns are
   untouched bit-for-bit, so policy logits are preserved exactly
   and scalar value / WDL probs to measured near-zero diff
   (verified below on the probe set, raw and EMA, before writing;
   abort on failure).  LeakyReLU/GELU on value_fc1 was rejected:
   dead units sit at pre ~ -9 with fc2 column norm ~0.94, so any
   leaky activation changes every dead unit's contribution and
   cannot be made function-preserving.
   The same dead set and the same reinitialised rows are applied
   to raw and EMA weights; the dead set is the INTERSECTION of
   raw-dead and EMA-dead (a unit alive in either variant keeps
   its row/column in both -- reviving a unit that is alive in
   EMA would delete its real fc2 contribution there; measured
   0.09 value diff on checkpoint-072800 before this fix).
   Preservation is verified for both variants.  Adam moments for revived
   parameters are reset to zero (fresh parameters; stale moments
   from the dead regime would give an arbitrary first step).
   Re-death is possible -- dead fraction must be monitored per
   chunk after surgery, not assumed fixed.

2. Plane 19 (finding 2) needs no weight surgery: its input-conv
   channel norm is exactly 0.0, so repurposing plane 19 from
   "occurrence count >= 3" (dead by construction) to "side to move
   can claim a draw" (azchess.encoding.claimable_draw, Rust
   history::can_claim_draw) is exactly function-preserving at
   surgery, and old replay (plane 19 = 0 on every recorded root,
   which is also the correct new value -- roots are never
   claimable) stays valid.  Rust search now treats claimable
   nodes as exact-draw terminals aligned with the game claim
   rule, and Rust self-play records the final claimable position
   value-only so the channel actually trains.  Verified below:
   gradient into the plane-19 channel from claimable positions
   reached by a real game sequence.

3. WDL label fixes (finding 3) live in azchess.train, not in the
   weights: value_loss_weight 2.0 -> 1.0 and root-Q lambda blend
   z' = 0.75*z + 0.25*root_q where root_q was stored
   (pre-registered lambda=0.25).  Resignation -0.95 sustained 8
   own moves (was -0.9 x 5).  This script writes the FULL
   fixed-v5 recipe into checkpoint["recipe"], built with the
   training loop's own build_recipe() at loop defaults (pool
   identity inherited from the input recipe, or --pool-checkpoint
   / --pool-games if given; pool_checkpoint/pool_games are the
   guard's allowlisted lag-switch keys), so the loop recipe guard
   accepts the surgery checkpoint on a default resume and still
   refuses any deliberate deviation.  The deltas vs fixed-v4 are
   also recorded under checkpoint["surgery"]["recipe_deltas"],
   and the saved config carries the same values
   (value_loss_weight, root_q_lambda, resign_*) so config and
   recipe cannot disagree.

4. LR schedule (finding 6) lives in azchess.train.lr_for_games:
   unchanged through 100k, then cosine decay 1.25e-4 -> 6e-5 by
   200k with a 6e-5 floor.  No checkpoint change needed.

Probe set: dead detection / preservation / gradient verification
run on real positions -- replay examples if --replay-npz is given
(the laptop path; planes_u8 + results + root_qs), otherwise
seeded random-playout positions with their game outcomes plus
startpos, a mate-in-1, the knight-shuffle claimable sequence and
a fifty-move-claimable FEN (documented proxy: random-playout
distribution is not self-play distribution, so dead-set and
preservation numbers from the proxy are estimates; re-run with
--replay-npz on the laptop before the real surgery).  Gradient
verification uses eval-mode BatchNorm so probe forwards cannot
mutate BN buffers (the fixed-v4 surgery flaw); the after-steps
dead-fraction check trains a deepcopy, never the saved model.

Usage:
    .venv/bin/python scripts/surgery_fixed_v5.py \
        --in checkpoints/grown4x64-fixed-v4/checkpoint-100000.pt \
        --out checkpoints/grown4x64-fixed-v5/checkpoint-100000.pt \
        [--replay-npz checkpoints/grown4x64-fixed-v4/replay-buffer.npz]
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import chess
import numpy as np
import torch

from azchess.encoding import claimable_draw, encode_board
from azchess.model import PolicyValueNetwork
from azchess.train import (
    ROOT_Q_LAMBDA,
    VALUE_LOSS_WEIGHT,
    blended_value_targets,
    load_checkpoint,
    make_optimizer,
    save_checkpoint,
    wdl_loss,
)

MATE_FEN = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"  # Ra8#
FIFTY_CLAIM_FEN = "7k/8/6K1/8/8/8/8/R7 w - - 99 80"


def probe_from_playouts(n_positions: int, seed: int) -> dict:
    """Seeded random playouts to claim_draw termination.

    Returns planes (float32), results (side-to-move perspective),
    root_qs/root_q_valid (all invalid: no search was run).
    """
    rng = random.Random(seed)
    planes, results = [], []
    while len(planes) < n_positions:
        board = chess.Board()
        game_planes, game_players = [], []
        while not board.is_game_over(claim_draw=True) and board.ply() < 256:
            game_planes.append(encode_board(board))
            game_players.append(board.turn)
            board.push(rng.choice(list(board.legal_moves)))
        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            result_white = 0.0
        else:
            result_white = 1.0 if outcome.winner == chess.WHITE else -1.0
        for p, player in zip(game_planes, game_players):
            planes.append(p)
            results.append(result_white if player == chess.WHITE else -result_white)
    planes = np.stack(planes[:n_positions]).astype(np.float32)
    results = np.asarray(results[:n_positions], dtype=np.float32)
    return {
        "planes": torch.from_numpy(planes),
        "results": torch.from_numpy(results),
        "root_qs": torch.zeros(len(results)),
        "root_q_valid": torch.zeros(len(results), dtype=torch.bool),
        "source": f"seeded random playouts (seed={seed}, proxy distribution)",
    }


def probe_from_replay_npz(path: Path, n_positions: int, seed: int) -> dict:
    """Real replay examples: planes_u8 (x100), results, root_qs."""
    data = np.load(path)
    planes_u8 = data["planes_u8"]
    results = data["results"].astype(np.float32)
    n = len(results)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n_positions, n), replace=False)
    idx.sort()
    root_qs = (data["root_qs"][idx].astype(np.float32)
               if "root_qs" in data else np.zeros(len(idx), np.float32))
    root_q_valid = (data["root_q_valid"][idx].astype(bool)
                    if "root_q_valid" in data
                    else np.zeros(len(idx), bool))
    return {
        "planes": torch.from_numpy(
            planes_u8[idx].astype(np.float32) / 100.0),
        "results": torch.from_numpy(results[idx]),
        "root_qs": torch.from_numpy(root_qs),
        "root_q_valid": torch.from_numpy(root_q_valid),
        "source": f"replay npz {path} ({len(idx)} of {n} examples)",
    }


def extra_probe_boards() -> list[chess.Board]:
    """Startpos, mate-in-1, fifty-claimable, and the real knight
    shuffle sequence through the claimable position (ply 7) and
    the third occurrence (ply 8).  Labels: mate = +1, claimable /
    fifty / shuffle = 0 (exact draw), startpos = 0."""
    boards = [chess.Board(), chess.Board(MATE_FEN),
              chess.Board(FIFTY_CLAIM_FEN)]
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        board.push_uci(move)
        boards.append(board.copy())
    return boards


def value_fc1_inputs(model: PolicyValueNetwork,
                     planes: torch.Tensor) -> torch.Tensor:
    """value_fc1 input activations (post value_bn ReLU), eval mode."""
    captured = {}

    def hook(_module, inputs, _output):
        captured["v"] = inputs[0].detach()

    handle = model.value_fc1.register_forward_hook(hook)
    try:
        model.eval()
        with torch.no_grad():
            model(planes)
    finally:
        handle.remove()
    return captured["v"]


def dead_mask(model: PolicyValueNetwork, planes: torch.Tensor) -> tuple:
    """(dead_always mask, pre-activations) on the probe set."""
    v = value_fc1_inputs(model, planes)
    with torch.no_grad():
        pre = model.value_fc1(v)
    return (pre <= 0).all(dim=0), pre, v


def make_revival(model: PolicyValueNetwork, planes: torch.Tensor,
                 seed: int, fc2_scale: float,
                 ema_model: PolicyValueNetwork | None = None) -> dict:
    """Dead set + reinitialised rows/biases/fc2 columns.

    Dead set is raw-dead intersected with EMA-dead when an EMA
    model is given (see module docstring).  Row scale:
    sigma = 1 / sqrt(sum_i E[v_i^2]) so pre-activation std over
    the probe set is ~1; bias = -(row . E[v]) centres
    pre-activation at ~0 (~50% active).  fc2 columns small-random
    std=fc2_scale (0 = exactly preserving where units were dead).
    """
    dead, pre, v = dead_mask(model, planes)
    raw_dead = dead
    ema_dead = None
    if ema_model is not None:
        ema_dead, _pre, _v = dead_mask(ema_model, planes)
        dead = raw_dead & ema_dead
    n_dead = int(dead.sum())
    gen = torch.Generator().manual_seed(seed)
    in_features = model.value_fc1.in_features
    sigma = 1.0 / float(torch.sqrt((v * v).mean(dim=0).sum()))
    rows = torch.randn(n_dead, in_features, generator=gen) * sigma
    biases = -(rows @ v.mean(dim=0))
    fc2_cols = (torch.randn(model.value_fc2.out_features, n_dead,
                            generator=gen) * fc2_scale)
    return {
        "dead": dead,
        "rows": rows,
        "biases": biases,
        "fc2_cols": fc2_cols,
        "sigma": sigma,
        "pre_max_dead": float(pre[:, dead].max()) if n_dead else None,
        "pre_mean": float(pre.mean()),
        "dead_always": n_dead,
        "units": int(dead.numel()),
        "raw_dead_always": int(raw_dead.sum()),
        "ema_dead_always": (int(ema_dead.sum())
                            if ema_dead is not None else None),
        "dead_set_symmetric_difference": (
            int((raw_dead != ema_dead).sum())
            if ema_dead is not None else None),
    }


def apply_revival(state: dict, revival: dict) -> dict:
    """Copy of state dict with dead value-head units revived."""
    out = {k: t.clone() for k, t in state.items()}
    dead = revival["dead"]
    out["value_fc1.weight"][dead] = revival["rows"]
    out["value_fc1.bias"][dead] = revival["biases"]
    out["value_fc2.weight"][:, dead] = revival["fc2_cols"]
    return out


def reset_optimizer_moments(model: PolicyValueNetwork,
                            optimizer_state: dict,
                            revival: dict) -> dict:
    """Zero Adam moments for revived parameters only."""
    optimizer = make_optimizer(model, model.config, lr=1.25e-4)
    optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    name_by_id = {id(p): n for n, p in model.named_parameters()}
    dead = revival["dead"]
    for group in optimizer.param_groups:
        for param in group["params"]:
            name = name_by_id[id(param)]
            state = optimizer.state.get(param, {})
            for key in ("exp_avg", "exp_avg_sq"):
                moment = state.get(key)
                if moment is None:
                    continue
                if name == "value_fc1.weight":
                    moment[dead] = 0.0
                elif name == "value_fc1.bias":
                    moment[dead] = 0.0
                elif name == "value_fc2.weight":
                    moment[:, dead] = 0.0
    return optimizer.state_dict()


def verify(old_model: PolicyValueNetwork, new_model: PolicyValueNetwork,
           probe: dict, label: str, fc2_scale: float,
           dead: torch.Tensor | None = None) -> dict:
    """Preservation + gradient-alive verification (eval-mode BN).

    Aborts (AssertionError) on failure; called before any write.
    """
    planes, results = probe["planes"], probe["results"]
    old_model.eval()
    new_model.eval()
    with torch.no_grad():
        old_logits, old_value, old_wdl = old_model.forward_wdl(planes)
        new_logits, new_value, new_wdl = new_model.forward_wdl(planes)
    policy_diff = float((old_logits - new_logits).abs().max())
    value_diff = (old_value - new_value).abs()
    wdl_diff = (torch.softmax(old_wdl, -1)
                - torch.softmax(new_wdl, -1)).abs()
    # Value head only: policy must be bit-exact.
    assert policy_diff == 0.0, f"{label}: policy diff {policy_diff}"
    if fc2_scale == 0.0:
        assert float(value_diff.max()) == 0.0, (
            f"{label}: fc2_scale=0 must preserve value exactly on "
            f"probe, got {float(value_diff.max())}")
    else:
        assert float(value_diff.max()) < 0.05, (
            f"{label}: value max diff {float(value_diff.max())} too large")

    def dead_stats(model):
        dead, pre, _v = dead_mask(model, planes)
        return {
            "dead_always": int(dead.sum()),
            "mean_dead_frac": float((pre <= 0).float().mean()),
        }

    # Gradient alive: WDL loss vs (lambda-blended) labels on the
    # probe set, eval-mode BN (buffers cannot mutate).  Includes
    # claimable positions, so plane-19 channel gradient is tested
    # on positions a real game sequence reaches.
    targets = blended_value_targets(
        results, probe["root_qs"], probe["root_q_valid"], ROOT_Q_LAMBDA)
    _logits, _value, wdl_logits = new_model.forward_wdl(planes)
    loss = VALUE_LOSS_WEIGHT * wdl_loss(wdl_logits, targets)
    new_model.zero_grad()
    loss.backward()
    fc1_grad = new_model.value_fc1.weight.grad
    fc2_grad = new_model.value_fc2.weight.grad
    input_grad = new_model.input_conv.weight.grad
    assert fc1_grad is not None and fc2_grad is not None
    assert input_grad is not None
    report = {
        "label": label,
        "probe_positions": int(len(planes)),
        "policy_max_abs_diff": policy_diff,
        "value_max_abs_diff": float(value_diff.max()),
        "value_mean_abs_diff": float(value_diff.mean()),
        "wdl_prob_max_abs_diff": float(wdl_diff.max()),
        "dead_before": dead_stats(old_model),
        "dead_after": dead_stats(new_model),
        "fc1_row_grad_norm_mean": float(fc1_grad.norm(dim=1).mean()),
        "fc1_row_grad_norm_min": float(fc1_grad.norm(dim=1).min()),
        # Revived rows specifically: units dead in only one of
        # raw/EMA are not revived and may still have zero gradient
        # on the probe set -- that is reported, not asserted away.
        "revived_fc1_row_grad_norm_mean": (
            float(fc1_grad[dead].norm(dim=1).mean())
            if dead is not None and bool(dead.any()) else None),
        "revived_fc1_row_grad_norm_min": (
            float(fc1_grad[dead].norm(dim=1).min())
            if dead is not None and bool(dead.any()) else None),
        "revived_fc2_col_grad_norm_mean": (
            float(fc2_grad[:, dead].norm(dim=0).mean())
            if dead is not None and bool(dead.any()) else None),
        "fc2_col_grad_norm_mean": float(fc2_grad.norm(dim=0).mean()),
        "plane18_channel_grad_norm": float(input_grad[:, 18].norm()),
        "plane19_channel_grad_norm": float(input_grad[:, 19].norm()),
        "claimable_probe_positions": int(
            (planes[:, 19].amax(dim=(1, 2)) > 0).sum()),
    }
    assert report["claimable_probe_positions"] > 0, (
        "probe set has no claimable position; plane-19 gradient "
        "test would be vacuous")
    assert report["plane19_channel_grad_norm"] > 0, report
    assert report["fc2_col_grad_norm_mean"] > 0, report
    if fc2_scale > 0 and dead is not None:
        # Small-random fc2 columns give revived fc1 rows immediate
        # (tiny but nonzero) gradient; at fc2_scale=0 their first
        # gradient is exactly 0 and flow starts after fc2 moves.
        assert report["revived_fc1_row_grad_norm_min"] > 0, report
        assert report["revived_fc2_col_grad_norm_mean"] > 0, report
    new_model.zero_grad()
    return report


def after_steps_check(new_model: PolicyValueNetwork, probe: dict,
                      steps: int, seed: int) -> dict:
    """Train a DEEP COPY for `steps` Adam steps on probe batches;
    report dead fraction / revived-row movement afterwards.

    Eval-mode BN on the copy: with a proxy probe distribution,
    train-mode BN would drag running stats toward the proxy and
    confound re-death measurement (measured: dead_always 1 -> 15
    in 30 steps on random-playout probe, mean dead frac still
    falling).  The saved model is never stepped (fixed-v4 surgery
    mutated BN buffers via its probe).  LR 1.25e-4 = schedule
    value at the 100k surgery seam.
    """
    model = copy.deepcopy(new_model)
    optimizer = make_optimizer(model, model.config, lr=1.25e-4)
    rng = random.Random(seed)
    planes, results = probe["planes"], probe["results"]
    targets_all = blended_value_targets(
        results, probe["root_qs"], probe["root_q_valid"], ROOT_Q_LAMBDA)
    fc1_before = model.value_fc1.weight.detach().clone()
    model.eval()  # BN frozen; gradients/optimizer still step
    for _ in range(steps):
        idx = torch.tensor(
            [rng.randrange(len(planes)) for _ in range(256)])
        _logits, _value, wdl_logits = model.forward_wdl(planes[idx])
        loss = VALUE_LOSS_WEIGHT * wdl_loss(wdl_logits, targets_all[idx])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    dead, pre, _v = dead_mask(model, planes)
    moved = (model.value_fc1.weight.detach() - fc1_before).norm(dim=1)
    return {
        "steps": steps,
        "lr": 1.25e-4,
        "dead_always_after_steps": int(dead.sum()),
        "mean_dead_frac_after_steps": float((pre <= 0).float().mean()),
        "fc1_row_movement_l2_mean": float(moved.mean()),
        "fc1_row_movement_l2_min": float(moved.min()),
    }



def full_fixed_v5_recipe(checkpoint: dict, config, games: int,
                         pool_checkpoint: str | None = None,
                         pool_games: int | None = None) -> dict:
    """Full fixed-v5 recipe for the surgery checkpoint.

    Built with train_loop_rust.build_recipe at loop defaults,
    then pinned to fixed-v5 (v6 keys dropped, version forced;
    the loop moved to fixed-v6 on 2026-12-24 and accepts this
    recipe via its deliberate v5 -> v6 seam).  Pool identity defaults to the
    input checkpoint's recipe (allowlisted lag-switch keys; a
    different pool on resume is loud but allowed, while dropping
    the pool changes guarded pool_fraction and refuses).  With no
    pool anywhere, pool_fraction is honestly 0.0.  Asserts the
    fixed-v5 constants so a loop-default drift fails surgery
    loudly instead of writing a mislabelled recipe.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_loop_rust as loop

    stored = checkpoint.get("recipe") or {}
    if pool_checkpoint is None:
        pool_checkpoint = stored.get("pool_checkpoint")
    if pool_games is None:
        pool_games = stored.get("pool_games")
    argv = ["--resume", "surgery-output.pt",
            "--target-games", str(games + 100)]
    if pool_checkpoint:
        argv += ["--pool-checkpoint", str(pool_checkpoint)]
    args = loop.parse_args(argv)
    lr, lr_source = loop.effective_lr(games, None)
    recipe = loop.build_recipe(
        args, config,
        Path(pool_checkpoint) if pool_checkpoint else None,
        pool_games, lr, lr_source)
    # Pin to the historical fixed-v5 recipe: the loop now emits
    # fixed-v6 (2026-12-24), but this surgery's output is a v5
    # checkpoint.  Dropping the v6 keys + forcing the version
    # keeps the written recipe honest; the loop guard accepts it
    # only via the deliberate fixed-v5 -> fixed-v6 seam.
    for key in loop.RECIPE_V6_KEYS:
        recipe.pop(key, None)
    recipe["recipe_version"] = "fixed-v5"
    expected = {
        "recipe_version": "fixed-v5",
        "value_loss_weight": VALUE_LOSS_WEIGHT,
        "root_q_lambda": ROOT_Q_LAMBDA,
        "plane19_semantics": "claimable_draw_indicator",
        "resign_value": -0.95,
        "resign_plies": 8,
        "resign_min_ply": 40,
        "temperature": 1.0,
        "max_plies": 256,
        "input_planes": 20,
        "wdl_head": True,
    }
    for key, want in expected.items():
        assert recipe.get(key) == want, (
            f"fixed-v5 recipe {key}={recipe.get(key)!r} != {want!r}; "
            "loop defaults drifted from the surgery contract")
    assert VALUE_LOSS_WEIGHT == 1.0 and ROOT_Q_LAMBDA == 0.25
    return recipe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replay-npz", default=None,
                    help="real replay examples for probe (laptop path)")
    ap.add_argument("--probe-positions", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--fc2-scale", type=float, default=0.002,
                    help="std of revived fc2 columns (0 = exact)")
    ap.add_argument("--steps", type=int, default=30,
                    help="after-steps dead-fraction check steps")
    ap.add_argument("--pool-checkpoint", default=None,
                    help="pool identity recorded in the recipe "
                         "(default: inherit input recipe's pool)")
    ap.add_argument("--pool-games", type=int, default=None,
                    help="pool checkpoint games (default: inherit)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    in_path, out_path = Path(args.inp), Path(args.out)
    if out_path.exists() and not args.force:
        raise SystemExit(f"output exists: {out_path} (pass --force)")
    old_model, checkpoint = load_checkpoint(in_path, device="cpu")
    if int(old_model.config.input_planes) != 20 or not old_model.wdl_head:
        raise SystemExit("input is not a 20-plane WDL (fixed-v4) "
                         "checkpoint; refusing surgery")
    if (checkpoint.get("surgery") or {}).get("bundle") == "fixed-v5":
        raise SystemExit("input already fixed-v5; refusing double surgery")
    games = int(checkpoint["games_played"])

    probe = (probe_from_replay_npz(Path(args.replay_npz),
                                   args.probe_positions, args.seed)
             if args.replay_npz
             else probe_from_playouts(args.probe_positions, args.seed))
    # Append exact-label extras (claimable sequence etc.).
    extras = extra_probe_boards()
    extra_planes = torch.from_numpy(np.stack(
        [encode_board(b) for b in extras]).astype(np.float32))
    extra_results = torch.tensor(
        [1.0 if b.fen() == MATE_FEN else 0.0 for b in extras])
    assert any(claimable_draw(b) for b in extras)
    probe["planes"] = torch.cat([probe["planes"], extra_planes])
    probe["results"] = torch.cat([probe["results"], extra_results])
    probe["root_qs"] = torch.cat(
        [probe["root_qs"], torch.zeros(len(extras))])
    probe["root_q_valid"] = torch.cat(
        [probe["root_q_valid"], torch.zeros(len(extras), dtype=torch.bool)])

    old_ema = None
    if checkpoint.get("ema_state_dict"):
        old_ema = PolicyValueNetwork(old_model.config)
        old_ema.load_state_dict(checkpoint["ema_state_dict"])
    revival = make_revival(old_model, probe["planes"], args.seed,
                           args.fc2_scale, ema_model=old_ema)
    new_state = apply_revival(checkpoint["model_state_dict"], revival)
    new_model = PolicyValueNetwork(old_model.config)
    new_model.load_state_dict(new_state)

    reports = [verify(old_model, new_model, probe, "raw",
                      args.fc2_scale, dead=revival["dead"])]

    new_ema = None
    ema_state = checkpoint.get("ema_state_dict")
    if ema_state:
        new_ema = apply_revival(ema_state, revival)
        ema_model = PolicyValueNetwork(old_model.config)
        ema_model.load_state_dict(new_ema)
        reports.append(verify(old_ema, ema_model, probe, "ema",
                              args.fc2_scale, dead=revival["dead"]))

    steps_report = after_steps_check(new_model, probe, args.steps,
                                     args.seed)

    new_optimizer_state = None
    if checkpoint.get("optimizer_state_dict"):
        new_optimizer_state = reset_optimizer_moments(
            old_model, checkpoint["optimizer_state_dict"], revival)

    new_config = copy.deepcopy(old_model.config)
    new_config.value_loss_weight = VALUE_LOSS_WEIGHT
    new_config.root_q_lambda = ROOT_Q_LAMBDA
    new_config.resign_value = -0.95
    new_config.resign_plies = 8
    new_config.resign_min_ply = 40
    new_model.config = new_config

    recipe = full_fixed_v5_recipe(
        checkpoint, new_config, games,
        pool_checkpoint=args.pool_checkpoint,
        pool_games=args.pool_games)

    extra = {
        # FULL fixed-v5 recipe (see full_fixed_v5_recipe): the loop
        # guard accepts this checkpoint on a default resume.
        "recipe": recipe,
        "surgery": {
            "from": str(in_path),
            "bundle": "fixed-v5",
            "probe_source": probe["source"],
            "fc2_scale": args.fc2_scale,
            "seed": args.seed,
            "revival": {
                "dead_always": revival["dead_always"],
                "units": revival["units"],
                "raw_dead_always": revival["raw_dead_always"],
                "ema_dead_always": revival["ema_dead_always"],
                "dead_set_symmetric_difference":
                    revival["dead_set_symmetric_difference"],
                "sigma": revival["sigma"],
                "pre_max_dead": revival["pre_max_dead"],
                "pre_mean_before": revival["pre_mean"],
            },
            "verification": reports,
            "after_steps": steps_report,
            "recipe_deltas": {
                "recipe_version": "fixed-v5",
                "value_loss_weight": VALUE_LOSS_WEIGHT,
                "root_q_lambda": ROOT_Q_LAMBDA,
                "plane19": "claimable_draw",
                "plane19_semantics": "claimable_draw_indicator",
                "resign_value": -0.95,
                "resign_plies": 8,
                "resign_min_ply": 40,
                "temperature": 1.0,
                "max_plies": 256,
                "search_terminal": "claim_aligned",
                "terminal_claimable_example": True,
                "lr_schedule": "cosine 1.25e-4@100k -> 6e-5@200k floor",
            },
        },
    }
    if new_ema is not None:
        extra["ema_state_dict"] = new_ema

    class _Opt:
        def state_dict(self):
            return new_optimizer_state

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, new_model,
                    optimizer=_Opt() if new_optimizer_state else None,
                    generation=int(checkpoint.get("generation", 0)),
                    games_played=games, extra=extra)
    print(json.dumps({
        "out": str(out_path), "games_played": games,
        "probe_source": probe["source"],
        "revival": extra["surgery"]["revival"],
        "verification": reports,
        "after_steps": steps_report,
        "recipe_deltas": extra["surgery"]["recipe_deltas"],
        "recipe": recipe,
    }, indent=2))
    print("RECIPE: full fixed-v5 recipe written to "
          "checkpoint['recipe'] (value_loss_weight=1.0, "
          "root_q_lambda=0.25, plane19=claimable_draw_indicator, "
          "resign=-0.95x8); the loop guard accepts a default "
          "resume with --pool-checkpoint, pool identity is the "
          "allowlisted lag-switch key.")
    print(f"SURGERY-OK {in_path} -> {out_path} games={games}")


if __name__ == "__main__":
    main()

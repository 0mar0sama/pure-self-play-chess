"""Fixed-v5 core fixes (2026-12-23 review v3 #1/#2/#3/#6).

Covers: plane 19 = claimable draw (real game sequence, fifty-move
FEN, gradient into a zeroed channel), value-head revival surgery
(exact preservation at fc2_scale=0, near preservation + gradient
alive at default scale, alive rows untouched, real checkpoint
072800 when present), WDL weight/root-Q lambda blend in train_step,
and the post-100k LR schedule extension.
"""
import importlib.util
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess
import numpy as np
import pytest
import torch

from azchess.config import Config
from azchess.mcts import MCTS, is_terminal
from azchess.encoding import claimable_draw, encode_board, repetition_count
from azchess.model import PolicyValueNetwork
from azchess.replay import ReplayBuffer, mirror_planes
from azchess.self_play import TrainingExample
from azchess.train import (
    LR_FLOOR,
    ROOT_Q_LAMBDA,
    VALUE_LOSS_WEIGHT,
    blended_value_targets,
    load_checkpoint,
    lr_for_games,
    make_optimizer,
    train_step,
    wdl_loss,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_72800 = (ROOT / "checkpoints" / "grown4x64-fixed-v4"
              / "checkpoint-072800.pt")


def small_config(**overrides):
    base = dict(residual_blocks=1, filters=16, batch_size=4)
    base.update(overrides)
    return Config(**base)


def load_surgery_v5():
    path = ROOT / "scripts" / "surgery_fixed_v5.py"
    spec = importlib.util.spec_from_file_location("surgery_fixed_v5", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def shuffle_board(plies):
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        board.push_uci(move)
        if board.ply() == plies:
            break
    return board


# -- plane 19: claimable draw ---------------------------------------------

def test_plane19_claimable_real_game_sequence():
    # Ply 4: startpos 2nd occurrence, not claimable.
    board = shuffle_board(4)
    assert repetition_count(board) == 2
    assert not claimable_draw(board)
    planes = encode_board(board)
    assert planes[18].min() == 1.0 and planes[19].max() == 0.0

    # Ply 7: Black to move can claim threefold (...Ng8 reaches the
    # start position a 3rd time).  This position is reached in a
    # real game (it ends the game) and is where fixed-v4 plane 19
    # (count >= 3) was still 0 -- dead by construction.
    board = shuffle_board(7)
    assert repetition_count(board) == 2
    assert board.can_claim_draw()
    assert claimable_draw(board)
    planes = encode_board(board)
    assert planes[18].min() == 1.0 and planes[19].min() == 1.0

    # Ply 8: third occurrence, also claimable.
    board = shuffle_board(8)
    assert repetition_count(board) == 3
    assert encode_board(board)[19].min() == 1.0

    # Startpos: neither plane.
    planes = encode_board(chess.Board())
    assert planes[18].max() == 0.0 and planes[19].max() == 0.0

    # Legacy 18-plane encoding unchanged.
    legacy = encode_board(shuffle_board(7), input_planes=18)
    assert np.array_equal(legacy, encode_board(shuffle_board(7))[:18])

    # Mirror leaves constant planes 18/19 unchanged.
    mirrored = mirror_planes(encode_board(shuffle_board(7)))
    assert mirrored[19].min() == 1.0


def test_plane19_fifty_move_claimable_fen():
    # Halfmove 99 with a quiet move: fifty-move claimable now.
    board = chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 99 80")
    assert board.can_claim_draw()
    planes = encode_board(board)
    assert planes[19].min() == 1.0 and planes[18].max() == 0.0
    # Halfmove 98: not yet claimable.
    board = chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 98 80")
    assert not board.can_claim_draw()
    assert encode_board(board)[19].max() == 0.0


def test_plane19_gradient_flows_into_zeroed_channel():
    # Fixed-v4 state: plane-19 input channel norm exactly 0.
    # Feeding the claimable position with a value loss must still
    # produce nonzero gradient into that channel (input nonzero),
    # or the repurposed plane would stay dead.
    torch.manual_seed(0)
    model = PolicyValueNetwork(small_config())
    with torch.no_grad():
        model.input_conv.weight[:, 19] = 0.0
    assert float(model.input_conv.weight[:, 19].norm()) == 0.0
    boards = [shuffle_board(7), chess.Board(),
              chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 99 80")]
    planes = torch.from_numpy(
        np.stack([encode_board(b) for b in boards]).astype(np.float32))
    assert planes[0, 19].min() == 1.0 and planes[2, 19].min() == 1.0
    model.eval()
    _logits, _value, wdl = model.forward_wdl(planes)
    loss = wdl_loss(wdl, torch.zeros(3))  # exact draw labels
    model.zero_grad()
    loss.backward()
    grad = model.input_conv.weight.grad
    assert grad is not None
    assert float(grad[:, 19].norm()) > 0.0


# -- LR schedule extension --------------------------------------------------

def test_lr_schedule_unchanged_through_100k_then_cosine_floor():
    assert lr_for_games(0) == 5e-4
    assert lr_for_games(69_999) == 5e-4
    assert lr_for_games(70_000) == 2.5e-4
    assert lr_for_games(89_999) == 2.5e-4
    assert lr_for_games(90_000) == 1.25e-4
    assert lr_for_games(100_000) == 1.25e-4
    # Cosine decay to the floor at 200k, continuous at 100k.
    assert lr_for_games(150_000) == pytest.approx(
        LR_FLOOR + 0.5 * (1.25e-4 - LR_FLOOR))
    assert lr_for_games(200_000) == LR_FLOOR
    assert lr_for_games(1_000_000) == LR_FLOOR
    # Monotonic non-increasing past 100k, never below floor.
    values = [lr_for_games(g) for g in range(100_000, 300_001, 5_000)]
    assert all(a >= b >= LR_FLOOR for a, b in zip(values, values[1:]))
    with pytest.raises(ValueError):
        lr_for_games(-1)


# -- root-Q lambda blend + WDL weight ---------------------------------------

def test_blended_value_targets_exact():
    z = torch.tensor([0.0, 1.0, -1.0, 0.0])
    root_q = torch.tensor([0.8, -0.4, 0.4, 0.9])
    valid = torch.tensor([True, True, False, True])
    blended = blended_value_targets(z, root_q, valid, 0.25)
    assert blended.tolist() == pytest.approx(
        [0.2, 0.65, -1.0, 0.225])
    # lambda=0 and missing root_q are exact no-ops.
    assert torch.equal(blended_value_targets(z, root_q, valid, 0.0), z)
    assert torch.equal(blended_value_targets(z, None, None, 0.25), z)
    # Out-of-range stored root_q is clamped, never invalid target.
    blended = blended_value_targets(
        torch.tensor([0.0]), torch.tensor([5.0]),
        torch.tensor([True]), 0.25)
    assert float(blended[0]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        blended_value_targets(z, root_q, valid, 1.5)
    assert ROOT_Q_LAMBDA == 0.25  # pre-registered
    assert VALUE_LOSS_WEIGHT == 1.0


def _replay_with_root_q(config, root_q, valid=True):
    board = chess.Board()
    from azchess.encoding import legal_move_indices
    indices = np.array(sorted(legal_move_indices(board).values()),
                       dtype=np.int64)
    probs = np.full(len(indices), 1.0 / len(indices), dtype=np.float32)
    replay = ReplayBuffer(capacity=100, config=config)
    replay.extend([
        TrainingExample(
            planes=encode_board(board), policy_indices=indices,
            policy_probabilities=probs, player=chess.WHITE, result=0.0,
            root_q=root_q, root_q_valid=valid)
        for _ in range(20)
    ])
    return replay


def test_train_step_lambda_blend_and_weight():
    # Same seed/model/replay; only lambda differs.  z=0 (draw),
    # root_q=+0.8 (search thought White winning -- the
    # winning-threefold label case): blended target +0.2 must move
    # the WDL loss vs the unblended draw target.
    metrics = {}
    for lam in (0.0, ROOT_Q_LAMBDA):
        torch.manual_seed(3)
        config = small_config(value_loss_weight=VALUE_LOSS_WEIGHT)
        config.root_q_lambda = lam
        model = PolicyValueNetwork(config)
        optimizer = make_optimizer(model, config, lr=1e-4)
        replay = _replay_with_root_q(config, root_q=0.8)
        metrics[lam] = train_step(
            model, optimizer, replay, config, rng=random.Random(0))
    assert metrics[0.0]["root_q_valid_frac"] == 1.0
    assert metrics[ROOT_Q_LAMBDA]["root_q_lambda"] == ROOT_Q_LAMBDA
    assert metrics[0.0]["wdl_loss"] != pytest.approx(
        metrics[ROOT_Q_LAMBDA]["wdl_loss"])
    # Optimized loss = policy + 1.0 * WDL (fixed-v5 weight).
    m = metrics[ROOT_Q_LAMBDA]
    assert m["loss"] == pytest.approx(
        m["policy_loss"] + 1.0 * m["wdl_loss"], rel=1e-5)
    # Raw value_loss metric still vs z=0 in both runs (same model
    # init, same batch): identical before the step.
    assert metrics[0.0]["value_loss"] == pytest.approx(
        metrics[ROOT_Q_LAMBDA]["value_loss"])


def test_train_step_no_root_q_no_blend():
    torch.manual_seed(3)
    config = small_config(value_loss_weight=VALUE_LOSS_WEIGHT)
    model = PolicyValueNetwork(config)
    optimizer = make_optimizer(model, config, lr=1e-4)
    replay = _replay_with_root_q(config, root_q=0.8, valid=False)
    metrics = train_step(model, optimizer, replay, config,
                         rng=random.Random(0))
    assert metrics["root_q_valid_frac"] == 0.0


# -- value-head revival surgery ----------------------------------------------

def _dead_model():
    """Small WDL model with most value_fc1 units forced dead."""
    torch.manual_seed(1)
    model = PolicyValueNetwork(small_config())
    with torch.no_grad():
        model.value_fc1.bias[:200] = -100.0  # dead on any input
        model.input_conv.weight[:, 19] = 0.0  # fixed-v4 channel
    return model


def test_revival_exact_preservation_at_fc2_zero():
    surgery = load_surgery_v5()
    model = _dead_model()
    probe = surgery.probe_from_playouts(128, seed=7)
    extras = surgery.extra_probe_boards()
    probe["planes"] = torch.cat([probe["planes"], torch.from_numpy(
        np.stack([encode_board(b) for b in extras]).astype(np.float32))])
    probe["results"] = torch.cat(
        [probe["results"], torch.zeros(len(extras))])
    probe["root_qs"] = torch.cat(
        [probe["root_qs"], torch.zeros(len(extras))])
    probe["root_q_valid"] = torch.cat(
        [probe["root_q_valid"],
         torch.zeros(len(extras), dtype=torch.bool)])

    revival = surgery.make_revival(model, probe["planes"], seed=7,
                                   fc2_scale=0.0)
    assert revival["dead_always"] >= 200
    new_state = surgery.apply_revival(model.state_dict(), revival)
    # Alive rows/columns untouched bit-for-bit.
    alive = ~revival["dead"]
    assert torch.equal(new_state["value_fc1.weight"][alive],
                       model.state_dict()["value_fc1.weight"][alive])
    assert torch.equal(new_state["value_fc2.weight"][:, alive],
                       model.state_dict()["value_fc2.weight"][:, alive])
    new_model = PolicyValueNetwork(model.config)
    new_model.load_state_dict(new_state)
    report = surgery.verify(model, new_model, probe, "raw",
                            fc2_scale=0.0, dead=revival["dead"])
    assert report["policy_max_abs_diff"] == 0.0
    assert report["value_max_abs_diff"] == 0.0  # exact on probe
    assert report["dead_after"]["dead_always"] < \
        report["dead_before"]["dead_always"]
    assert report["plane19_channel_grad_norm"] > 0
    assert report["revived_fc2_col_grad_norm_mean"] > 0


def test_revival_default_scale_near_preservation_gradient_alive():
    surgery = load_surgery_v5()
    model = _dead_model()
    probe = surgery.probe_from_playouts(128, seed=7)
    extras = surgery.extra_probe_boards()
    probe["planes"] = torch.cat([probe["planes"], torch.from_numpy(
        np.stack([encode_board(b) for b in extras]).astype(np.float32))])
    probe["results"] = torch.cat(
        [probe["results"], torch.zeros(len(extras))])
    probe["root_qs"] = torch.cat(
        [probe["root_qs"], torch.zeros(len(extras))])
    probe["root_q_valid"] = torch.cat(
        [probe["root_q_valid"],
         torch.zeros(len(extras), dtype=torch.bool)])
    revival = surgery.make_revival(model, probe["planes"], seed=7,
                                   fc2_scale=0.002)
    new_model = PolicyValueNetwork(model.config)
    new_model.load_state_dict(
        surgery.apply_revival(model.state_dict(), revival))
    report = surgery.verify(model, new_model, probe, "raw",
                            fc2_scale=0.002, dead=revival["dead"])
    assert report["value_max_abs_diff"] < 0.05
    assert report["revived_fc1_row_grad_norm_min"] > 0
    steps = surgery.after_steps_check(new_model, probe, steps=10, seed=7)
    assert steps["fc1_row_movement_l2_mean"] > 0
    assert steps["mean_dead_frac_after_steps"] < 0.9


@pytest.mark.skipif(not CKPT_72800.exists(),
                    reason="checkpoint-072800 not present locally")
def test_revival_real_checkpoint_072800():
    # Real checkpoint, proxy probe (random playouts; no replay npz
    # local -- laptop re-run with --replay-npz is the authority).
    surgery = load_surgery_v5()
    model, checkpoint = load_checkpoint(CKPT_72800)
    ema = PolicyValueNetwork(model.config)
    ema.load_state_dict(checkpoint["ema_state_dict"])
    probe = surgery.probe_from_playouts(256, seed=20261223)
    extras = surgery.extra_probe_boards()
    probe["planes"] = torch.cat([probe["planes"], torch.from_numpy(
        np.stack([encode_board(b) for b in extras]).astype(np.float32))])
    probe["results"] = torch.cat(
        [probe["results"], torch.zeros(len(extras))])
    probe["root_qs"] = torch.cat(
        [probe["root_qs"], torch.zeros(len(extras))])
    probe["root_q_valid"] = torch.cat(
        [probe["root_q_valid"],
         torch.zeros(len(extras), dtype=torch.bool)])
    revival = surgery.make_revival(model, probe["planes"],
                                   seed=20261223, fc2_scale=0.002,
                                   ema_model=ema)
    # Review v3: 89-92% dead.  Intersection dead set still >75%.
    assert revival["dead_always"] > 190
    for label, old, state in (
            ("raw", model, checkpoint["model_state_dict"]),
            ("ema", ema, checkpoint["ema_state_dict"])):
        new_model = PolicyValueNetwork(model.config)
        new_model.load_state_dict(surgery.apply_revival(state, revival))
        report = surgery.verify(old, new_model, probe, label,
                                fc2_scale=0.002, dead=revival["dead"])
        assert report["policy_max_abs_diff"] == 0.0
        assert report["value_max_abs_diff"] < 0.05
        assert report["dead_after"]["dead_always"] <= 10
        assert report["revived_fc1_row_grad_norm_min"] > 0
        assert report["plane19_channel_grad_norm"] > 0

# -- claim-aligned search terminal (Python mcts) ---------------------------

def test_is_terminal_claim_aligned():
    # Knight shuffle: ply 6 not claimable, ply 7 claimable via
    # ...Ng8 reaching startpos a 3rd time (is_repetition(3) is
    # still False -- the old terminal test missed this ply).
    board = chess.Board()
    for i, move in enumerate(
            ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"], 1):
        board.push_uci(move)
        assert is_terminal(board) == (i == 7), (i, board.fen())
    assert not board.is_repetition(3)
    assert MCTS._terminal_value(board) == 0.0
    # Fifty-move claimable at halfmove 99, not at 98.
    assert is_terminal(chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 99 80"))
    assert not is_terminal(chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 98 80"))
    assert not is_terminal(chess.Board())
    # Mate keeps precedence over a fifty-move claim.
    mate = chess.Board(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR "
        "w KQkq - 100 3")
    assert mate.is_checkmate() and is_terminal(mate)
    assert MCTS._terminal_value(mate) == -1.0


# -- surgery full recipe vs loop guard -------------------------------------

def test_surgery_full_recipe_accepted_by_loop_guard():
    surgery = load_surgery_v5()
    sys.path.insert(0, str(ROOT / "scripts"))
    import train_loop_rust as loop

    config = small_config(value_channels=8)
    config.value_loss_weight = VALUE_LOSS_WEIGHT
    config.root_q_lambda = ROOT_Q_LAMBDA
    checkpoint = {"recipe": {
        "recipe_version": "fixed-v4", "value_loss_weight": 2.0,
        "resign_value": -0.9,
        "pool_checkpoint": "checkpoints/grown4x64-fixed-v4/"
                           "checkpoint-069700.pt",
        "pool_games": 69700}}
    recipe = surgery.full_fixed_v5_recipe(checkpoint, config, 72800)
    assert recipe["recipe_version"] == "fixed-v5"
    assert recipe["value_loss_weight"] == 1.0
    assert recipe["root_q_lambda"] == 0.25
    assert recipe["plane19_semantics"] == "claimable_draw_indicator"
    assert recipe["resign_value"] == -0.95
    assert recipe["resign_plies"] == 8
    assert recipe["pool_fraction"] == 0.15
    # Loop guard accepts a default resume: fixed-v5 surgery recipe
    # under the fixed-v6 loop via the deliberate RECIPE-SEAM (pool
    # identity may also move to a newer lag checkpoint --
    # allowlisted, loud).
    args = loop.parse_args(
        ["--resume", "v5.pt", "--target-games", "72900",
         "--pool-checkpoint",
         "checkpoints/grown4x64-fixed-v5/checkpoint-072800.pt"])
    lr, lr_source = loop.effective_lr(72800, None)
    current = loop.build_recipe(
        args, config,
        Path("checkpoints/grown4x64-fixed-v5/checkpoint-072800.pt"),
        72800, lr, lr_source)
    assert loop.check_recipe_compatibility(
        recipe, current, False, games_played=72800) == {}
    # ...and still refuses deliberate deviations.
    for override in ({"resign_value": -0.9}, {"root_q_lambda": 0.0},
                     {"value_loss_weight": 2.0},
                     {"plane19_semantics": "repetition_count_ge3"}):
        bad_args = loop.parse_args(
            ["--resume", "v5.pt", "--target-games", "72900",
             "--pool-checkpoint", "p.pt"])
        for key, value in override.items():
            setattr(bad_args, key, value)
        bad = loop.build_recipe(bad_args, config, Path("p.pt"), 72800,
                                lr, lr_source)
        with pytest.raises(loop.RecipeMismatch):
            loop.check_recipe_compatibility(
                recipe, bad, False, games_played=72800)


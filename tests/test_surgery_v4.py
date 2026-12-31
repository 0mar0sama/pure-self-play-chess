"""Fixed-v4 surgery bundle tests (2026-12-23, Omar approved).

Covers: repetition planes (Python), function-preserving surgery
transform + gradient flow into new parameters, WDL head init/loss,
pool-side value-only loss weights, replay format round-trip with
weights/root-Q and 18->20 padding, flock lock behaviour, legacy
entry-point refusal, checkpoint filename/internal games assert,
pool candidate search across branch dirs.
"""
import importlib.util
import math
import random
import sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from azchess.config import Config
from azchess.encoding import encode_board, repetition_count
from azchess.model import PolicyValueNetwork
from azchess.replay import ReplayBuffer, mirror_planes
from azchess.self_play import TrainingExample
from azchess.train import (
    load_checkpoint,
    masked_policy_loss,
    refuse_if_recipe_checkpoint,
    save_checkpoint,
    train_step,
    wdl_loss,
    wdl_target_distribution,
)

spec = importlib.util.spec_from_file_location(
    "surgery_fixed_v4", ROOT / "scripts" / "surgery_fixed_v4.py")
surgery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(surgery)

import train_loop_rust as loop


def small_config(**kw):
    base = dict(residual_blocks=1, filters=8, value_channels=2,
                batch_size=4)
    base.update(kw)
    return Config(**base)


def shuffle_board(plies):
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        board.push_uci(move)
        if board.ply() == plies:
            break
    return board


# -- repetition planes ----------------------------------------------------

def test_repetition_planes_python():
    start = chess.Board()
    planes = encode_board(start)
    assert planes.shape == (20, 8, 8)
    assert planes[18].max() == 0.0 and planes[19].max() == 0.0
    assert repetition_count(start) == 1

    second = shuffle_board(4)  # startpos 2nd occurrence
    planes = encode_board(second)
    assert repetition_count(second) == 2
    assert planes[18].min() == 1.0 and planes[19].max() == 0.0

    third = shuffle_board(8)  # startpos 3rd occurrence
    planes = encode_board(third)
    assert repetition_count(third) == 3
    assert planes[18].min() == 1.0 and planes[19].min() == 1.0

    # Legacy encoding is exactly the first 18 planes.
    legacy = encode_board(third, input_planes=18)
    assert legacy.shape == (18, 8, 8)
    assert np.array_equal(legacy, planes[:18])

    # Mirror leaves constant repetition planes unchanged.
    mirrored = mirror_planes(planes)
    assert np.array_equal(mirrored[18], planes[18])
    assert np.array_equal(mirrored[19], planes[19])


def test_repetition_resets_after_irreversible():
    board = chess.Board()
    board.push_uci("e2e4")
    for move in ["g8f6", "g1f3", "f6g8", "f3g1"]:
        board.push_uci(move)
    # Position after e4 (black to move) occurred twice.
    assert repetition_count(board) == 2
    assert encode_board(board)[18].min() == 1.0


# -- surgery transform ----------------------------------------------------

def test_surgery_exactly_function_preserving_and_gradients_flow():
    torch.manual_seed(3)
    old = PolicyValueNetwork(small_config(input_planes=18, wdl_head=False))
    new_config = small_config(input_planes=20, wdl_head=True)
    new = PolicyValueNetwork(new_config)
    new.load_state_dict(surgery.transform_state_dict(old.state_dict()))
    report = surgery.verify(old, new, "test")
    assert report["policy_max_abs_diff"] == 0.0
    assert report["value_max_abs_diff"] < 1e-6
    assert all(g > 0 for g in report["rep_channel_grad_norms"])
    assert all(g > 0 for g in report["wdl_row_grad_norms"])


def test_wdl_init_identity_for_all_a():
    # logits [2a, ln2, -2a] => P(win)-P(loss) == tanh(a) exactly.
    for a in (-3.0, -1.0, -0.1, 0.0, 0.37, 1.0, 2.5):
        logits = torch.tensor([[2 * a, math.log(2.0), -2 * a]])
        probs = torch.softmax(logits, dim=-1)
        assert float(probs[0, 0] - probs[0, 2]) == pytest.approx(
            math.tanh(a), abs=1e-7)


def test_wdl_loss_and_targets():
    results = torch.tensor([1.0, 0.0, -1.0, 0.5])
    targets = wdl_target_distribution(results)
    assert torch.allclose(targets.sum(dim=-1), torch.ones(4))
    assert torch.allclose(
        targets[:, 0] - targets[:, 2], results)
    logits = torch.zeros(4, 3, requires_grad=True)
    loss = wdl_loss(logits, results)
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0
    # Value-only weighting: zero weight example contributes nothing.
    weighted = wdl_loss(
        torch.zeros(2, 3), torch.tensor([1.0, -1.0]),
        weights=torch.tensor([1.0, 0.0]))
    single = wdl_loss(torch.zeros(1, 3), torch.tensor([1.0]))
    assert float(weighted) == pytest.approx(float(single))


def test_masked_policy_loss_pool_weight_zero():
    logits = torch.randn(3, 4672, requires_grad=True)
    indices = torch.tensor([[0, 1], [2, 3], [4, 5]])
    probs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    weights = torch.tensor([1.0, 0.0, 1.0])  # middle = pool-side
    loss = masked_policy_loss(logits, indices, probs, weights=weights)
    loss.backward()
    # No gradient flows from the pool-side example's legal logits.
    assert float(logits.grad[1, 2]) == 0.0
    assert float(logits.grad[1, 3]) == 0.0
    assert float(logits.grad[0, 0]) != 0.0


# -- replay format --------------------------------------------------------

def _example(planes_shape=(20, 8, 8), **kw):
    return TrainingExample(
        planes=np.zeros(planes_shape, dtype=np.float32),
        policy_indices=np.array([0, 1], dtype=np.int64),
        policy_probabilities=np.array([0.25, 0.75], dtype=np.float32),
        player=chess.WHITE, result=1.0, **kw)


def test_replay_round_trip_weights_root_q_and_padding(tmp_path):
    buffer = ReplayBuffer(capacity=100, input_planes=20)
    buffer.extend([
        _example(policy_weight=0.0, value_weight=1.0,
                 root_q=-0.4, root_q_valid=True),
        _example(planes_shape=(18, 8, 8)),  # legacy, padded to 20
    ])
    # Fixed-v6: extend shuffles within the cohort, so identify
    # examples by policy_weight rather than position.
    assert all(e.planes.shape == (20, 8, 8) for e in buffer.examples)
    path = tmp_path / "replay.npz"
    buffer.save(path)
    loaded = ReplayBuffer.load(path, capacity=100, input_planes=20)
    pool = next(e for e in loaded.examples if e.policy_weight == 0.0)
    current = next(e for e in loaded.examples if e.policy_weight == 1.0)
    assert pool.value_weight == 1.0
    assert pool.root_q == pytest.approx(-0.4)
    assert pool.root_q_valid is True
    assert current.root_q_valid is False
    batch = loaded.sample_batch(8, rng=random.Random(0))
    assert batch["planes"].shape[1] == 20
    assert set(batch["policy_weights"].tolist()) <= {0.0, 1.0}


def test_replay_loads_legacy_npz_without_v4_arrays(tmp_path):
    buffer = ReplayBuffer(capacity=100)
    buffer.extend([_example(planes_shape=(18, 8, 8))])
    path = tmp_path / "legacy.npz"
    # Save then strip v4 arrays to simulate a pre-v4 file.
    buffer.save(path)
    data = dict(np.load(path))
    for key in ("policy_weights", "value_weights", "root_qs",
                "root_q_valid"):
        data.pop(key, None)
    np.savez_compressed(path, **data)
    loaded = ReplayBuffer.load(path, capacity=100, input_planes=20)
    assert loaded.examples[0].planes.shape == (20, 8, 8)
    assert loaded.examples[0].policy_weight == 1.0
    assert loaded.examples[0].root_q_valid is False


def test_train_step_wdl_with_pool_examples():
    torch.manual_seed(0)
    config = small_config()
    model = PolicyValueNetwork(config)
    replay = ReplayBuffer(capacity=1000, input_planes=20)
    replay.extend([
        _example(policy_weight=0.0, root_q=0.2, root_q_valid=True)
        for _ in range(20)])
    from azchess.train import make_optimizer
    optimizer = make_optimizer(model, config, lr=1e-3)
    metrics = train_step(model, optimizer, replay, config,
                         rng=random.Random(0))
    assert math.isfinite(metrics["loss"])
    assert metrics["wdl_loss"] is not None
    assert metrics["policy_loss"] == 0.0  # all pool-side


# -- lock / legacy / filename / pool candidate ----------------------------

def test_flock_lock_excludes_second_holder_and_releases(tmp_path):
    first = loop.LoopLock(tmp_path).acquire()
    with pytest.raises(RuntimeError, match="another training loop"):
        loop.LoopLock(tmp_path).acquire()
    first.release()
    second = loop.LoopLock(tmp_path).acquire()  # no stale reclaim needed
    second.release()
    # Lock file remains (never unlinked: unlink race), but is free.
    assert (tmp_path / ".train-loop.lock").exists()


def test_legacy_refuses_recipe_checkpoint():
    with pytest.raises(SystemExit, match="REFUSING"):
        refuse_if_recipe_checkpoint(
            {"recipe": {"recipe_version": "fixed-v4"},
             "model_state_dict": {}, "config": {}}, "test legacy")
    with pytest.raises(SystemExit, match="REFUSING"):
        refuse_if_recipe_checkpoint(
            {"model_state_dict": {
                "input_conv.weight": torch.zeros(4, 20, 3, 3)},
             "config": {}}, "test legacy")
    # Pre-recipe checkpoint passes.
    refuse_if_recipe_checkpoint(
        {"model_state_dict": {
            "input_conv.weight": torch.zeros(4, 18, 3, 3),
            "value_fc2.weight": torch.zeros(1, 256)},
         "config": {"input_planes": 18}}, "test legacy")


def test_assert_checkpoint_games_filename_vs_internal():
    assert loop.assert_checkpoint_games(
        Path("checkpoint-064400.pt"), {"games_played": 64400}) == 64400
    assert loop.assert_checkpoint_games(
        Path("checkpoint-064400-v4.pt"), {"games_played": 64400}) == 64400
    with pytest.raises(SystemExit, match="filename games"):
        loop.assert_checkpoint_games(
            Path("checkpoint-064400.pt"), {"games_played": 64300})


def test_pool_candidate_searches_both_branch_dirs(tmp_path):
    old_dir = tmp_path / "fixed-v2"
    new_dir = tmp_path / "fixed-v4"
    old_dir.mkdir()
    new_dir.mkdir()
    for games in (61400, 61500, 64400):
        (old_dir / f"checkpoint-{games:06d}.pt").touch()
    (new_dir / "checkpoint-064400.pt").touch()
    pool = old_dir / "checkpoint-061400.pt"
    # Lag window inside old branch: tracks through the seam.
    assert loop.find_pool_candidate(new_dir, pool, 61500)[0] == 61500
    # Once v4 checkpoints enter the window they win ties/newer.
    (new_dir / "checkpoint-064500.pt").touch()
    candidate = loop.find_pool_candidate(new_dir, pool, 64500)
    assert candidate[0] == 64500 and candidate[1].parent == new_dir


def test_recipe_v5_defaults_and_guard_keys():
    args = loop.build_parser().parse_args(
        ["--resume", "x.pt", "--target-games", "100000",
         "--pool-checkpoint", "p.pt"])
    assert args.pool_fraction == 0.15
    assert args.pool_lag_games == 3000
    config = small_config()
    recipe = loop.build_recipe(args, config, Path("p.pt"), 61400,
                               5e-4, "schedule(train.lr_for_games)")
    # Fixed-v5 recipe (loop defaults moved v4 -> v5; this test
    # previously asserted fixed-v4 and went stale).
    assert recipe["recipe_version"] == "fixed-v6"
    assert recipe["input_planes"] == 20 and recipe["wdl_head"] is True
    assert recipe["pool_record_value_only"] is True
    assert recipe["value_loss_weight"] == 1.0  # was 2.0 in v4
    assert recipe["root_q_lambda"] == 0.25
    assert recipe["resign_value"] == -0.95  # was -0.9 x 5 in v4
    assert recipe["resign_plies"] == 8
    assert recipe["plane19_semantics"] == "claimable_draw_indicator"
    # Stored v2/v4 recipes must diff loudly against v5.
    diff = loop.recipe_diff(
        {"recipe_version": "fixed-v2", "pool_fraction": 0.25}, recipe)
    assert "recipe_version" in diff and "pool_fraction" in diff
    diff_v4 = loop.recipe_diff(
        {"recipe_version": "fixed-v4", "value_loss_weight": 2.0,
         "resign_value": -0.9}, recipe)
    assert set(diff_v4) == {"recipe_version", "value_loss_weight",
                            "resign_value"}


def test_load_checkpoint_infers_wdl_and_planes(tmp_path):
    model = PolicyValueNetwork(small_config())
    path = tmp_path / "checkpoint-000100.pt"
    save_checkpoint(path, model, games_played=100)
    loaded, _ = load_checkpoint(path)
    assert loaded.config.input_planes == 20
    assert loaded.config.wdl_head is True
    legacy = PolicyValueNetwork(
        small_config(input_planes=18, wdl_head=False))
    path2 = tmp_path / "checkpoint-000200.pt"
    save_checkpoint(path2, legacy, games_played=200)
    loaded2, _ = load_checkpoint(path2)
    assert loaded2.config.input_planes == 18
    assert loaded2.config.wdl_head is False

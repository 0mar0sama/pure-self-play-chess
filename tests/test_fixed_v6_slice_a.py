"""Fixed-v6 slice A (review v4 findings 1, 2, 3, 6, 7, 14).

Cohort recency + shuffle, EMA BN buffer copy, mirror-castling seam,
terminal/resign-root value-only recording (Python side), pool
root_q invalid/masked, per-head grad norms.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from azchess.config import Config
from azchess.encoding import encode_board, encode_move, legal_move_indices
from azchess.model import PolicyValueNetwork
from azchess.replay import (
    CASTLING_POLICY_INDICES,
    LEGACY_COHORT_EXAMPLES,
    ReplayBuffer,
    mirror_planes,
    mirror_policy_indices,
)
from azchess.self_play import TrainingExample, play_self_play_game
from azchess.train import (
    ExponentialMovingAverage,
    make_optimizer,
    masked_policy_loss,
    train_step,
)


def _example(board=None, probs=None, **kw):
    board = board or chess.Board()
    indices = np.array(
        sorted(legal_move_indices(board).values()), dtype=np.int64)
    if probs is None:
        probs = np.full(len(indices), 1.0 / len(indices), dtype=np.float32)
    return TrainingExample(
        planes=encode_board(board), policy_indices=indices,
        policy_probabilities=np.asarray(probs, dtype=np.float32),
        player=board.turn, result=kw.pop("result", 0.0), **kw)


def _tagged(i):
    return TrainingExample(
        planes=np.zeros((20, 8, 8), dtype=np.float32),
        policy_indices=np.array([0], dtype=np.int64),
        policy_probabilities=np.array([1.0], dtype=np.float32),
        player=chess.WHITE, result=float(i))


# -- finding 1: cohort recency ----------------------------------------------

def test_cohort_weights_equal_within_chunk_age_gradient():
    replay = ReplayBuffer(
        capacity=100_000, recency_alpha=0.5, mirror_augment=False,
        startpos_weight=1.0)
    for cohort in range(16):
        replay.extend([_tagged(cohort) for _ in range(100)])
    weights = replay.sampling_weights()
    for cohort in range(16):
        block = weights[cohort * 100:(cohort + 1) * 100]
        # Every example in a cohort shares one weight: append order
        # (worker/game/ply) cannot bias training.
        assert np.all(block == block[0])
        age = 15 - cohort
        assert block[0] == pytest.approx((age + 1) ** -0.5)
    # Newest chunk share ~15% (was ~25% rank-weighted), ESS ~82%.
    assert weights[-100:].sum() / weights.sum() == pytest.approx(
        0.15, abs=0.01)
    assert replay.sampling_ess() / len(replay) == pytest.approx(
        0.82, abs=0.02)


def test_extend_shuffles_cohort_without_mutating_caller_list():
    replay = ReplayBuffer(capacity=1000, mirror_augment=False)
    chunk = [_tagged(i) for i in range(100)]
    replay.extend(chunk)
    assert [e.result for e in chunk] == [float(i) for i in range(100)]
    stored = [e.result for e in replay.examples]
    assert sorted(stored) == [float(i) for i in range(100)]
    assert stored != [float(i) for i in range(100)]  # shuffled


def test_cohorts_persist_save_load_and_legacy_synthesis(tmp_path):
    replay = ReplayBuffer(
        capacity=100_000, recency_alpha=0.5, mirror_augment=False,
        startpos_weight=1.0)
    for cohort in range(4):
        replay.extend([_tagged(cohort) for _ in range(50)])
    path = tmp_path / "replay.npz"
    replay.save(path)
    loaded = ReplayBuffer.load(path)
    loaded.recency_alpha = 0.5
    loaded.startpos_weight = 1.0
    # Order and weights round-trip exactly (load does not reshuffle).
    assert [e.result for e in loaded.examples] == [
        e.result for e in replay.examples]
    assert np.allclose(loaded.sampling_weights(),
                       replay.sampling_weights())
    # Next extend after load is a strictly newer cohort.
    loaded.extend([_tagged(99)])
    assert loaded.sampling_weights()[-1] == pytest.approx(1.0)
    assert loaded.sampling_weights()[0] == pytest.approx(5 ** -0.5)

    # Legacy file without cohorts: position-block synthesis keeps a
    # recency gradient instead of one uniform mega-cohort.
    data = dict(np.load(path))
    data.pop("cohorts")
    legacy_path = tmp_path / "legacy.npz"
    np.savez_compressed(legacy_path, **data)
    legacy = ReplayBuffer.load(legacy_path)
    legacy.recency_alpha = 0.5
    legacy.startpos_weight = 1.0
    assert len(legacy) == 200 < LEGACY_COHORT_EXAMPLES
    # 200 examples fit one synthesized block: uniform, documented.
    assert np.allclose(legacy.sampling_weights(),
                       legacy.sampling_weights()[0])


# -- finding 3: mirror castling seam -----------------------------------------

def test_startpos_mirrors_c3_to_f3():
    board = chess.Board()
    indices = legal_move_indices(board)
    probs = np.zeros(len(indices), dtype=np.float32)
    ordered = sorted(indices.items(), key=lambda kv: kv[1])
    # All mass on c2c3; mirrored must put it on f2f3.
    for row, (move, _idx) in enumerate(ordered):
        if move.uci() == "c2c3":
            probs[row] = 1.0
    example = TrainingExample(
        planes=encode_board(board),
        policy_indices=np.array([idx for _m, idx in ordered]),
        policy_probabilities=probs, player=chess.WHITE, result=0.0)
    replay = ReplayBuffer(
        capacity=10, recency_alpha=0.0, mirror_augment=True,
        startpos_weight=1.0)
    replay.extend([example])
    _planes, sampled, sampled_probs, _values = replay.sample_sparse(
        200, rng=random.Random(3))
    c3 = encode_move(board, chess.Move.from_uci("c2c3"))
    f3 = int(mirror_policy_indices(np.array([c3]))[0])
    assert f3 == encode_move(board, chess.Move.from_uci("f2f3"))
    saw_c3 = saw_f3 = False
    for row in range(200):
        mass = {int(i): float(p) for i, p in
                zip(sampled[row].tolist(), sampled_probs[row].tolist())
                if i >= 0 and p > 0}
        assert len(mass) == 1
        saw_c3 |= c3 in mass
        saw_f3 |= f3 in mass
    assert saw_c3 and saw_f3


def test_mirror_drops_own_castling_and_renormalizes():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    example = _example(board)
    # Put half the mass on each castling move, rest uniform-ish:
    # simpler -- equal mass on e1g1 and a1a2 only.
    indices = example.policy_indices
    probs = np.zeros(len(indices), dtype=np.float32)
    castle = encode_move(board, chess.Move.from_uci("e1g1"))
    rook = encode_move(board, chess.Move.from_uci("a1a2"))
    assert castle == CASTLING_POLICY_INDICES[0]
    probs[list(indices).index(castle)] = 0.5
    probs[list(indices).index(rook)] = 0.5
    example.policy_probabilities = probs
    policy = ReplayBuffer._policy(example, mirror=True)
    assert policy is not None
    mirrored_indices, mirrored_probs = policy
    mirrored_castle = int(mirror_policy_indices(np.array([castle]))[0])
    assert mirrored_castle not in mirrored_indices.tolist()
    assert castle not in mirrored_indices.tolist()
    # Remaining mass renormalized to exactly the mirrored rook move.
    assert mirrored_probs.sum() == pytest.approx(1.0)
    rook_mirrored = int(mirror_policy_indices(np.array([rook]))[0])
    mass = dict(zip(mirrored_indices.tolist(), mirrored_probs.tolist()))
    assert mass[rook_mirrored] == pytest.approx(1.0)


def test_mirror_all_castling_mass_falls_back_unmirrored():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    example = _example(board)
    probs = np.zeros(len(example.policy_indices), dtype=np.float32)
    castle = encode_move(board, chess.Move.from_uci("e1c1"))
    assert castle == CASTLING_POLICY_INDICES[1]
    probs[list(example.policy_indices).index(castle)] = 1.0
    example.policy_probabilities = probs
    assert ReplayBuffer._policy(example, mirror=True) is None
    replay = ReplayBuffer(
        capacity=10, recency_alpha=0.0, mirror_augment=True,
        startpos_weight=1.0)
    replay.extend([example])
    planes, _i, _p, _v = replay.sample_sparse(50, rng=random.Random(0))
    for row in range(50):
        assert np.allclose(planes[row].numpy(), encode_board(board))


def test_mirror_keeps_queen_two_square_without_rights():
    # Queen on oriented e1, no castling rights: index 307 is an
    # ordinary queen move and must mirror exactly, not drop.
    board = chess.Board("4k3/8/8/8/8/8/8/4Q2K w - - 0 1")
    example = _example(board)
    queen = encode_move(board, chess.Move.from_uci("e1g1"))
    assert queen == CASTLING_POLICY_INDICES[0]
    probs = np.zeros(len(example.policy_indices), dtype=np.float32)
    probs[list(example.policy_indices).index(queen)] = 1.0
    example.policy_probabilities = probs
    mirrored_indices, mirrored_probs = ReplayBuffer._policy(
        example, mirror=True)
    expected = int(mirror_policy_indices(np.array([queen]))[0])
    mass = dict(zip(mirrored_indices.tolist(), mirrored_probs.tolist()))
    assert mass[expected] == pytest.approx(1.0)


def test_mirrored_castling_planes_swap_rights():
    board = chess.Board()  # all rights
    mirrored = mirror_planes(encode_board(board))
    # Rights planes still all set (K<->Q swap of all-ones), king on
    # d1 in the mirrored placement (documented off-manifold seam).
    assert mirrored[12:16, 0, 0].tolist() == [1.0, 1.0, 1.0, 1.0]
    king_plane = mirrored[5]
    assert king_plane[0, 3] == 1.0 and king_plane.sum() == 1.0


# -- finding 7: pool root_q ---------------------------------------------------

def test_sample_batch_masks_pool_root_q():
    replay = ReplayBuffer(
        capacity=100, recency_alpha=0.0, mirror_augment=False)
    replay.extend([
        _example(policy_weight=0.0, root_q=0.8, root_q_valid=True),
        _example(policy_weight=1.0, root_q=0.8, root_q_valid=True),
    ])
    batch = replay.sample_batch(200, rng=random.Random(1))
    pool_rows = batch["policy_weights"] == 0
    assert pool_rows.any() and (~pool_rows).any()
    # Legacy pool examples (recorded valid pre-v6) are masked;
    # current-net examples keep the blend.
    assert not batch["root_q_valid"][pool_rows].any()
    assert batch["root_q_valid"][~pool_rows].all()


# -- finding 2: EMA BN buffers ------------------------------------------------

def test_train_loop_ema_copies_bn_buffers():
    from train_loop_rust import copy_bn_buffers, ema_update

    ema = {
        "blocks.0.conv1.weight": torch.zeros(2),
        "blocks.0.bn1.weight": torch.zeros(2),
        "blocks.0.bn1.running_mean": torch.zeros(2),
        "blocks.0.bn1.running_var": torch.ones(2),
        "blocks.0.bn1.num_batches_tracked": torch.tensor(3),
    }
    raw = {
        "blocks.0.conv1.weight": torch.ones(2),
        "blocks.0.bn1.weight": torch.ones(2),
        "blocks.0.bn1.running_mean": torch.full((2,), 5.0),
        "blocks.0.bn1.running_var": torch.full((2,), 7.0),
        "blocks.0.bn1.num_batches_tracked": torch.tensor(9),
    }
    ema_update(ema, raw, decay=0.999)
    # Parameters averaged, BN buffers copied exactly.
    assert torch.allclose(
        ema["blocks.0.conv1.weight"], torch.full((2,), 0.001))
    assert torch.allclose(
        ema["blocks.0.bn1.weight"], torch.full((2,), 0.001))
    assert torch.equal(
        ema["blocks.0.bn1.running_mean"], torch.full((2,), 5.0))
    assert torch.equal(
        ema["blocks.0.bn1.running_var"], torch.full((2,), 7.0))
    assert int(ema["blocks.0.bn1.num_batches_tracked"]) == 9
    # Resume path: averaged buffers in a pre-v6 checkpoint are
    # replaced by raw before first export; weights untouched.
    stale = {k: v.clone() for k, v in ema.items()}
    stale["blocks.0.bn1.running_mean"].zero_()
    copy_bn_buffers(stale, raw)
    assert torch.equal(
        stale["blocks.0.bn1.running_mean"], torch.full((2,), 5.0))
    assert torch.allclose(
        stale["blocks.0.conv1.weight"], torch.full((2,), 0.001))


def test_train_ema_class_copies_bn_buffers():
    config = Config(residual_blocks=1, filters=8)
    model = PolicyValueNetwork(config)
    ema = ExponentialMovingAverage(model, decay=0.999)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.fill_(3.0)
                module.running_var.fill_(4.0)
    ema.update(model)
    for module in ema.shadow.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            assert torch.all(module.running_mean == 3.0)
            assert torch.all(module.running_var == 4.0)


# -- finding 14: per-head grad norms; finding 6: empty policy -----------------

def _small_config(**kw):
    base = dict(residual_blocks=1, filters=8, batch_size=16,
                recency_alpha=0.0, mirror_augment=False)
    base.update(kw)
    return Config(**base)


def test_train_step_reports_per_head_grad_norms():
    torch.manual_seed(0)
    config = _small_config()
    model = PolicyValueNetwork(config)
    replay = ReplayBuffer(capacity=1000, config=config)
    replay.extend([_example(result=1.0) for _ in range(32)])
    metrics = train_step(
        model, make_optimizer(model, config), replay, config,
        rng=random.Random(0))
    for key in ("grad_norm_trunk", "grad_norm_policy", "grad_norm_value",
                "grad_norm_value_fc1", "grad_norm_value_fc2"):
        assert key in metrics and metrics[key] > 0, key
    # Groups partition the total (trunk+policy+value = total^2).
    total_sq = (metrics["grad_norm_trunk"] ** 2
                + metrics["grad_norm_policy"] ** 2
                + metrics["grad_norm_value"] ** 2)
    assert total_sq == pytest.approx(metrics["grad_norm"] ** 2, rel=1e-4)


def test_masked_policy_loss_empty_width_is_zero():
    logits = torch.randn(4, 4672, requires_grad=True)
    loss = masked_policy_loss(
        logits, torch.full((4, 0), -1, dtype=torch.int64),
        torch.zeros(4, 0))
    assert float(loss.detach()) == 0.0
    loss.backward()  # graph-carrying exact zero


def test_train_step_all_terminal_value_only_batch():
    # Replay of only checkmate terminals: empty policy indices,
    # policy_weight 0, exact -1.  Training must stay finite.
    torch.manual_seed(0)
    config = _small_config()
    model = PolicyValueNetwork(config)
    mate = chess.Board(
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert mate.is_checkmate()
    replay = ReplayBuffer(capacity=1000, config=config)
    replay.extend([
        TrainingExample(
            planes=encode_board(mate),
            policy_indices=np.zeros(0, dtype=np.int64),
            policy_probabilities=np.zeros(0, dtype=np.float32),
            player=mate.turn, result=-1.0, policy_weight=0.0,
            value_weight=1.0, root_q_valid=False)
        for _ in range(32)])
    metrics = train_step(
        model, make_optimizer(model, config), replay, config,
        rng=random.Random(0))
    assert np.isfinite(metrics["loss"])
    assert metrics["policy_loss"] == 0.0
    assert metrics["root_q_valid_frac"] == 0.0


# -- finding 6: Python self-play terminal / resign recording ------------------

class _ScriptedMCTS:
    """Plays a fixed UCI sequence; root_value configurable."""

    def __init__(self, ucis, root_value=0.0):
        self.ucis = ucis
        self.root_value = root_value
        self.last_stats = {}

    def search(self, board, simulations=None, add_root_noise=False):
        move = chess.Move.from_uci(self.ucis[board.ply()])
        self.last_stats = {"root_value": self.root_value,
                           "prior_visit_kl": 0.0}
        return {move: 1.0}


def test_python_self_play_records_checkmate_terminal():
    config = _small_config(
        resign_value=0.0, no_resign_fraction=0.0, temperature_plies=0)
    game = play_self_play_game(
        _ScriptedMCTS(["f2f3", "e7e5", "g2g4", "d8h4"]),
        config=config, rng=random.Random(0))
    assert game.termination == "Termination.CHECKMATE"
    assert game.result == -1.0  # White mated
    assert len(game.examples) == 5  # 4 roots + terminal
    terminal = game.examples[-1]
    assert terminal.player == chess.WHITE  # mated side to move
    assert terminal.result == -1.0
    assert terminal.policy_weight == 0.0
    assert terminal.value_weight == 1.0
    assert not terminal.root_q_valid
    assert len(terminal.policy_indices) == 0


def test_python_self_play_records_resign_root():
    config = _small_config(
        resign_value=-0.95, resign_plies=1, resign_min_ply=0,
        no_resign_fraction=0.0, temperature_plies=0)
    game = play_self_play_game(
        _ScriptedMCTS(["e2e4"], root_value=-0.99),
        config=config, rng=random.Random(0))
    assert game.termination == "resignation"
    assert len(game.examples) == 1  # resign root only
    root = game.examples[0]
    assert root.player == chess.WHITE
    assert root.result == -1.0
    assert root.policy_weight == 0.0
    assert not root.root_q_valid

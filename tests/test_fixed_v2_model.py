"""Fixed-v2 model/train/replay fixes (2026-12-23 review).

Covers: policy ReLU removal + legal-masked loss (mate gradient),
8-channel value head + surgery value preservation, mirror augmentation
legal-set exactness, recency-weighted sampling, config defaults/
validation/unknown keys, LR schedule, optimizer param groups.
"""
import importlib.util
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess
import numpy as np
import pytest
import torch

from azchess.config import Config
from azchess.encoding import encode_board, encode_move, legal_move_indices
from azchess.model import PolicyValueNetwork
from azchess.replay import (
    MIRROR_POLICY_INDEX,
    ReplayBuffer,
    mirror_planes,
    mirror_policy_indices,
)
from azchess.self_play import TrainingExample
from azchess.train import (
    load_checkpoint,
    lr_for_games,
    make_optimizer,
    masked_policy_loss,
    save_checkpoint,
    train_step,
)

MATE_FEN = "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1"  # Ra8#


def small_config(**overrides):
    base = dict(residual_blocks=1, filters=16, batch_size=4)
    base.update(overrides)
    return Config(**base)


def load_surgery_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "surgery_fixed_v2.py"
    spec = importlib.util.spec_from_file_location("surgery_fixed_v2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mate_example():
    board = chess.Board(MATE_FEN)
    indices = legal_move_indices(board)
    mate_index = indices[chess.Move.from_uci("a1a8")]
    ordered = sorted(indices.values())
    probs = np.array(
        [1.0 if i == mate_index else 0.0 for i in ordered], dtype=np.float32
    )
    return board, np.array(ordered, dtype=np.int64), probs, mate_index


# -- config ------------------------------------------------------------------

def test_config_fixed_v2_defaults():
    config = Config()
    assert config.c_puct == 0.8
    assert config.fpu_reduction == 0.2
    assert config.dirichlet_fraction == 0.1
    assert config.temperature_plies == 20
    assert config.value_channels == 8
    assert config.value_loss_weight == 1.0  # fixed-v5 (was 2.0)
    assert config.resign_value == -0.95 and config.resign_plies == 8
    assert config.simulations == 128
    assert config.evaluation_simulations == 64
    assert config.max_plies == 256
    assert config.forced_budget == 12
    assert config.forced_uniform_floor == 4
    assert config.no_resign_fraction == 0.1
    assert config.pool_fraction == 0.15
    assert config.input_planes == 20
    assert config.wdl_head is True
    assert config.recency_alpha == 0.5
    assert config.mirror_augment is True
    assert config.grad_clip == 1.0
    assert config.ema_decay == 0.999
    config.validate()


def test_config_validation():
    for overrides in (
        dict(simulations=0),
        dict(evaluation_simulations=0),
        dict(c_puct=0.0),
        dict(c_puct=-1.0),
        dict(dirichlet_fraction=1.0),
        dict(dirichlet_fraction=-0.1),
        dict(dirichlet_alpha=0.0),
        dict(no_resign_fraction=1.5),
        dict(pool_fraction=-0.1),
        dict(value_channels=0),
        dict(recency_alpha=-0.5),
        dict(ema_decay=1.0),
        dict(grad_clip=-1.0),
        dict(filters=0),
        dict(batch_size=0),
    ):
        with pytest.raises(ValueError):
            Config(**overrides).validate()


def test_config_from_json_ignores_unknown_keys():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "config.json"
        path.write_text(json.dumps(
            {"filters": 32, "some_future_key": 123, "c_puct": 0.8}
        ))
        config = Config.from_json(path)
        assert config.filters == 32
        # Old checkpoint config (pre-fixed-v2 keys only) also loads.
        old = Config.from_dict({"c_puct": 1.5, "dirichlet_fraction": 0.25})
        assert old.value_channels == 8  # new default fills in


def test_lr_schedule():
    assert lr_for_games(0) == 5e-4
    assert lr_for_games(59_400) == 5e-4
    assert lr_for_games(69_999) == 5e-4
    assert lr_for_games(70_000) == 2.5e-4
    assert lr_for_games(89_999) == 2.5e-4
    assert lr_for_games(90_000) == 1.25e-4
    assert lr_for_games(100_000) == 1.25e-4
    with pytest.raises(ValueError):
        lr_for_games(-1)


# -- model heads ---------------------------------------------------------------

def test_value_head_width_and_policy_logits_can_be_negative():
    model = PolicyValueNetwork(small_config())
    assert model.value_conv.weight.shape == (8, 16, 1, 1)
    assert model.value_bn.num_features == 8
    assert model.value_fc1.weight.shape == (256, 8 * 64)
    with torch.no_grad():
        model.policy_bn.bias.fill_(-5.0)
        model.policy_bn.weight.fill_(0.0)
    model.eval()
    logits, value = model(torch.zeros(2, 20, 8, 8))
    # No ReLU: logits sit at the BN bias, not clamped to 0.
    assert torch.allclose(logits, torch.full_like(logits, -5.0), atol=1e-5)
    assert value.shape == (2,)


def test_load_old_checkpoint_infers_value_channels_1():
    old = PolicyValueNetwork(small_config(value_channels=1))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "old.pt"
        save_checkpoint(path, old, games_played=59_400)
        # Simulate a pre-fix config dict: no value_channels key, plus an
        # unknown key that must not crash loading.
        payload = torch.load(path, weights_only=False)
        payload["config"].pop("value_channels")
        payload["config"]["unknown_old_key"] = True
        torch.save(payload, path)
        loaded, checkpoint = load_checkpoint(path)
    assert loaded.config.value_channels == 1
    assert loaded.value_fc1.weight.shape == (256, 64)
    assert checkpoint["games_played"] == 59_400


# -- masked policy loss / mate gradient ---------------------------------------

def test_masked_loss_ignores_illegal_logits():
    board, indices, probs, _ = mate_example()
    torch.manual_seed(0)
    logits = torch.randn(1, 4672, requires_grad=True)
    loss = masked_policy_loss(
        logits, torch.from_numpy(indices).unsqueeze(0),
        torch.from_numpy(probs).unsqueeze(0),
    )
    (grad,) = torch.autograd.grad(loss, logits)
    legal = set(indices.tolist())
    illegal = [i for i in range(4672) if i not in legal]
    assert torch.all(grad[0, illegal] == 0)
    # Changing an illegal logit by +100 cannot change the loss.
    with torch.no_grad():
        bumped = logits.detach().clone()
        bumped[0, illegal[0]] += 100.0
    loss2 = masked_policy_loss(
        bumped, torch.from_numpy(indices).unsqueeze(0),
        torch.from_numpy(probs).unsqueeze(0),
    )
    assert float(loss.detach()) == pytest.approx(float(loss2), abs=1e-6)


def test_mate_gradient_nonzero_and_prior_rises():
    torch.manual_seed(0)
    config = small_config()
    model = PolicyValueNetwork(config)
    model.eval()  # BN on running stats: deterministic gradient path
    board, indices, probs, mate_index = mate_example()
    planes = torch.from_numpy(encode_board(board)).unsqueeze(0)
    idx = torch.from_numpy(indices).unsqueeze(0)
    target = torch.from_numpy(probs).unsqueeze(0)

    def mate_prior():
        with torch.no_grad():
            logits, _ = model(planes)
        legal_logits = logits[0, idx[0]]
        return float(torch.softmax(legal_logits, dim=0)[
            indices.tolist().index(mate_index)
        ])

    # Gradient wrt the mate logit itself: nonzero, and negative (loss
    # falls as the mate logit rises).  Under the old ReLU head a
    # negative pre-ReLU mate logit got exactly 0 gradient.
    logits, _ = model(planes)
    logits = logits.detach().requires_grad_(True)
    loss = masked_policy_loss(logits, idx, target)
    (grad,) = torch.autograd.grad(loss, logits)
    mate_grad = float(grad[0, mate_index])
    assert mate_grad != 0.0
    assert mate_grad < 0.0

    prior_before = mate_prior()
    optimizer = make_optimizer(model, config, lr=0.01)
    for _ in range(50):
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(planes)
        step_loss = masked_policy_loss(logits, idx, target)
        step_loss.backward()
        optimizer.step()
    prior_after = mate_prior()
    print(f"\nmate prior {prior_before:.6f} -> {prior_after:.6f}, "
          f"mate logit grad {mate_grad:.6f}")
    assert prior_after > prior_before


def test_train_step_metrics_and_optimizer_groups():
    torch.manual_seed(0)
    config = small_config()
    model = PolicyValueNetwork(config)
    optimizer = make_optimizer(model, config, lr=5e-4)
    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    for name, param in model.named_parameters():
        if param.ndim <= 1 or name.endswith(".bias"):
            assert id(param) not in decay_ids, name
        else:
            assert id(param) in decay_ids, name
    assert optimizer.param_groups[0]["weight_decay"] == config.weight_decay
    assert optimizer.param_groups[1]["weight_decay"] == 0.0

    board, indices, probs, _ = mate_example()
    replay = ReplayBuffer(capacity=100, config=config)
    replay.extend([
        TrainingExample(
            planes=encode_board(board), policy_indices=indices,
            policy_probabilities=probs, player=chess.WHITE, result=1.0,
        )
        for _ in range(20)
    ])
    metrics = train_step(model, optimizer, replay, config, rng=random.Random(0))
    for key in ("loss", "policy_loss", "value_loss", "grad_norm", "weight_norm"):
        assert np.isfinite(metrics[key]), key
    # Fixed-v4: optimized value term is WDL cross-entropy;
    # value_loss metric remains scalar MSE for trend comparison.
    # Fixed-v5: value_loss_weight 2.0 -> 1.0 (review v3 #3).
    assert metrics["loss"] == pytest.approx(
        metrics["policy_loss"] + 1.0 * metrics["wdl_loss"], rel=1e-5
    )
    assert metrics["grad_norm"] > 0
    assert metrics["weight_norm"] > 0


# -- surgery -------------------------------------------------------------------

def test_surgery_preserves_value_and_zeroes_new_channels():
    surgery = load_surgery_module()
    torch.manual_seed(1)
    old = PolicyValueNetwork(small_config(value_channels=1, c_puct=1.5))
    old.eval()
    new = surgery.widen_value_head(old, value_channels=8)
    new.eval()
    assert new.config.value_channels == 8
    assert new.config.c_puct == 0.8  # fixed-v2 recipe merged
    assert torch.all(new.value_conv.weight[1:] == 0)
    assert torch.equal(new.value_conv.weight[0], old.value_conv.weight[0])
    assert torch.all(new.value_bn.weight[1:] == 0)
    assert torch.all(new.value_bn.bias[1:] == 0)
    assert torch.all(new.value_bn.running_mean[1:] == 0)
    assert torch.all(new.value_bn.running_var[1:] == 1)
    assert torch.equal(new.value_fc1.weight[:, :64], old.value_fc1.weight)
    assert torch.all(new.value_fc1.weight[:, 64:] == 0)
    assert torch.equal(new.value_fc1.bias, old.value_fc1.bias)

    generator = torch.Generator().manual_seed(2)
    positions = torch.cat([
        torch.from_numpy(encode_board(chess.Board())).unsqueeze(0),
        torch.from_numpy(encode_board(chess.Board(MATE_FEN))).unsqueeze(0),
        (torch.rand(8, 20, 8, 8, generator=generator) > 0.5).float(),
    ])
    with torch.no_grad():
        old_logits, old_values = old(positions)
        new_logits, new_values = new(positions)
    assert float((old_values - new_values).abs().max()) < 1e-5
    assert float((old_logits - new_logits).abs().max()) < 1e-6
    report = surgery.verify(old, new)
    assert report["value_max_abs_diff"] < 1e-5


# -- mirror augmentation ---------------------------------------------------------

def mirrored_board(board: chess.Board) -> chess.Board:
    """File-flip a board: pieces a<->h, castling K<->Q, ep file flipped."""
    mirrored = chess.Board(fen=None)
    mirrored.clear()
    for square, piece in board.piece_map().items():
        file, rank = chess.square_file(square), chess.square_rank(square)
        mirrored.set_piece_at(chess.square(7 - file, rank), piece)
    mirrored.turn = board.turn
    rights = 0
    for own, swapped in (
        (chess.BB_H1, chess.BB_A1), (chess.BB_A1, chess.BB_H1),
        (chess.BB_H8, chess.BB_A8), (chess.BB_A8, chess.BB_H8),
    ):
        if board.castling_rights & own:
            rights |= swapped
    mirrored.castling_rights = rights
    if board.ep_square is not None:
        mirrored.ep_square = chess.square(
            7 - chess.square_file(board.ep_square),
            chess.square_rank(board.ep_square),
        )
    mirrored.halfmove_clock = board.halfmove_clock
    mirrored.fullmove_number = board.fullmove_number
    return mirrored


@pytest.mark.parametrize("fen", [
    MATE_FEN,
    # En-passant target, no castling rights.
    "4k3/pppp1ppp/8/4pP2/8/8/PPPP1PPP/4K3 w - e6 0 1",
    # Promotions incl. underpromotions and captures, both wings.
    "1r2k3/P6P/8/8/8/8/8/4K3 w - - 0 1",
    # Knights everywhere-ish, black to move (oriented encoding flip).
    "4k3/8/2n3n1/8/3N4/8/8/4K3 b - - 3 7",
    # Queens/rooks/bishops, black to move, no castling.
    "r3k2r/8/1b6/8/8/6B1/8/R3K2R b - - 5 9",
])
def test_mirror_legal_set_and_planes(fen):
    board = chess.Board(fen)
    mirrored = mirrored_board(board)
    # Planes: mirroring the encoding == encoding the mirrored board.
    assert np.array_equal(
        mirror_planes(encode_board(board)), encode_board(mirrored)
    )
    # Legal moves: mirrored indices == legal indices of mirrored board.
    original = {encode_move(board, move) for move in board.legal_moves}
    expected = {encode_move(mirrored, move) for move in mirrored.legal_moves}
    assert set(mirror_policy_indices(np.array(sorted(original))).tolist()) == expected
    # Involution on the whole policy space.
    assert np.array_equal(
        MIRROR_POLICY_INDEX[MIRROR_POLICY_INDEX], np.arange(4672)
    )


def test_castling_positions_mirror_with_seam():
    # Fixed-v6 (review v4 finding 3) supersedes the pre-v6
    # never-mirror-castling rule, which kept the mirror out of the
    # opening entirely and collapsed priors asymmetrically
    # (c3 41% vs f3 0.4%).  Castling examples now mirror with own
    # castling indices dropped + renormalized; at startpos castling
    # is not yet legal, so the mirrored target is the exact mirror
    # of the legal set.  Seam details in replay.py header and
    # tests/test_fixed_v6_slice_a.py.
    board = chess.Board()  # startpos: all castling rights
    indices = np.array(sorted(legal_move_indices(board).values()), dtype=np.int64)
    probs = np.full(len(indices), 1.0 / len(indices), dtype=np.float32)
    replay = ReplayBuffer(
        capacity=10, recency_alpha=0.0, mirror_augment=True,
        startpos_weight=1.0,
    )
    replay.extend([TrainingExample(
        planes=encode_board(board), policy_indices=indices,
        policy_probabilities=probs, player=chess.WHITE, result=0.0,
    )])
    planes, sampled_indices, _, _ = replay.sample_sparse(
        200, rng=random.Random(3)
    )
    mirrored_planes = mirror_planes(encode_board(board))
    mirrored_indices = set(mirror_policy_indices(indices).tolist())
    saw_original = saw_mirrored = False
    for row in range(200):
        row_planes = planes[row].numpy()
        row_indices = set(sampled_indices[row].numpy().tolist()) - {-1}
        if np.allclose(row_planes, encode_board(board)):
            assert row_indices == set(indices.tolist())
            saw_original = True
        else:
            assert np.allclose(row_planes, mirrored_planes)
            assert row_indices == mirrored_indices
            saw_mirrored = True
    assert saw_original and saw_mirrored


def test_mirror_augment_in_sample_sparse():
    board = chess.Board(MATE_FEN)
    indices = np.array(sorted(legal_move_indices(board).values()), dtype=np.int64)
    probs = np.full(len(indices), 1.0 / len(indices), dtype=np.float32)
    replay = ReplayBuffer(
        capacity=10, recency_alpha=0.0, mirror_augment=True,
        startpos_weight=1.0,
    )
    replay.extend([TrainingExample(
        planes=encode_board(board), policy_indices=indices,
        policy_probabilities=probs, player=chess.WHITE, result=1.0,
    )])
    planes, sampled_indices, _, _ = replay.sample_sparse(
        200, rng=random.Random(3)
    )
    mirrored_planes = mirror_planes(encode_board(board))
    mirrored_indices = set(mirror_policy_indices(indices).tolist())
    saw_original = saw_mirrored = False
    for row in range(200):
        row_planes = planes[row].numpy()
        row_indices = set(sampled_indices[row].numpy().tolist()) - {-1}
        if np.allclose(row_planes, encode_board(board)):
            assert row_indices == set(indices.tolist())
            saw_original = True
        else:
            assert np.allclose(row_planes, mirrored_planes)
            assert row_indices == mirrored_indices
            saw_mirrored = True
    assert saw_original and saw_mirrored


# -- recency sampling ------------------------------------------------------------

def _indexed_replay(recency_alpha):
    replay = ReplayBuffer(
        capacity=1000, recency_alpha=recency_alpha, mirror_augment=False,
        startpos_weight=1.0,
    )
    replay.extend([
        TrainingExample(
            planes=np.zeros((18, 8, 8), dtype=np.float32),
            policy_indices=np.array([0], dtype=np.int64),
            policy_probabilities=np.array([1.0], dtype=np.float32),
            player=chess.WHITE, result=float(i),  # result tags the position
        )
        for i in range(100)
    ])
    return replay


def test_recency_sampling_skew():
    # Fixed-v6 (finding 1): recency is by COHORT age, not example
    # rank.  _indexed_replay extends once, so all 100 examples are
    # one cohort with equal weight (pre-v6 the newest example had
    # ~19x the lifetime training of the chunk-start example).
    replay = _indexed_replay(recency_alpha=0.5)
    weights = replay.sampling_weights()
    assert np.all(weights == weights[0])
    _, _, _, values = replay.sample_sparse(4000, rng=random.Random(42))
    assert 45 < float(values.mean()) < 54  # uniform within cohort

    # Across cohorts the age gradient applies: 10 cohorts of 10,
    # newest cohort weight 1, oldest 10**-0.5, monotone by cohort.
    cohorted = ReplayBuffer(
        capacity=1000, recency_alpha=0.5, mirror_augment=False,
        startpos_weight=1.0)
    for cohort in range(10):
        cohorted.extend([
            TrainingExample(
                planes=np.zeros((18, 8, 8), dtype=np.float32),
                policy_indices=np.array([0], dtype=np.int64),
                policy_probabilities=np.array([1.0], dtype=np.float32),
                player=chess.WHITE, result=float(cohort),
            )
            for _ in range(10)
        ])
    weights = cohorted.sampling_weights()
    assert weights[-1] == pytest.approx(1.0)
    assert weights[0] == pytest.approx(10 ** -0.5)
    assert np.all(np.diff(weights) >= 0)
    _, _, _, values = cohorted.sample_sparse(4000, rng=random.Random(42))
    mean_cohort = float(values.mean())
    newest = int((values >= 9).sum())
    oldest = int((values < 1).sum())
    print(f"\ncohort recency mean {mean_cohort:.2f} (uniform 4.5), "
          f"newest cohort {newest} vs oldest {oldest}")
    assert mean_cohort > 5.2
    assert newest > 1.8 * oldest


def test_startpos_downweight():
    replay = ReplayBuffer(capacity=10, recency_alpha=0.0, mirror_augment=False)
    start = TrainingExample(
        planes=encode_board(chess.Board()),
        policy_indices=np.array([0], dtype=np.int64),
        policy_probabilities=np.array([1.0], dtype=np.float32),
        player=chess.WHITE, result=0.0,
    )
    other_board = chess.Board()
    other_board.push_uci("e2e4")
    other = TrainingExample(
        planes=encode_board(other_board),
        policy_indices=np.array([0], dtype=np.int64),
        policy_probabilities=np.array([1.0], dtype=np.float32),
        player=chess.BLACK, result=0.0,
    )
    replay.extend([start, other])
    weights = replay.sampling_weights()
    # Fixed-v6 extend shuffles within the cohort: compare sorted.
    assert weights.min() == pytest.approx(0.1 * weights.max())

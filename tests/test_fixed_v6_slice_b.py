"""Fixed-v6 slice B (review v4 findings 4/5/8/10/12, Python side).

Fresh-root FPU anchor in azchess.mcts, vectorized sampling glue
equivalence, and the pool ONNX export cache in train_loop_rust.
Rust-side behavior (delta disagreement, forced revisit, clean-prior
forced ranking, legal-move pass-through, queue refill) is covered
by cargo tests in rust-engine/src/{lib,selfplay,evaluator}.rs.
"""
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from azchess.config import Config
from azchess.mcts import (
    MCTS,
    Node,
    add_dirichlet_noise,
    prior_visit_kl,
    select_child,
)

import train_loop_rust

E4 = chess.Move.from_uci("e2e4")
D4 = chess.Move.from_uci("d2d4")


def fresh_root(anchor, visited_q=0.0):
    """Fresh root (no backups) with an FPU anchor; e4 visited once
    with root-perspective Q=visited_q, d4 unvisited.  Equal priors
    so only Q/FPU decides."""
    root = Node(prior=1.0)
    root.expand({E4: 0.5, D4: 0.5}, anchor)
    child = root.materialize(0)
    child.visit_count = 1
    child.value_sum = -visited_q  # child perspective
    return root


def test_fresh_root_fpu_anchored_at_expansion_value():
    # Won root (+0.9): unvisited Q = 0.9 - 0.2 = 0.7 beats the
    # visited move's Q=0 even after its prior bonus; search
    # explores.  Pre-v6 the discarded root value made unvisited
    # Q = -0.2 and the visited move won again.
    move, _ = select_child(fresh_root(0.9), c_puct=0.8, fpu_reduction=0.2)
    assert move == D4
    # Lost root (-0.9): unvisited Q = -1.1, visited Q=0 wins;
    # junk moves no longer look like draws.
    move, _ = select_child(fresh_root(-0.9), c_puct=0.8, fpu_reduction=0.2)
    assert move == E4
    # No anchor (never evaluated): legacy parent_Q = 0.
    root = Node(prior=1.0)
    root.expand({E4: 0.5, D4: 0.5})
    assert root.fpu_anchor is None
    assert root.fpu_parent_q == 0.0


def test_anchor_yields_to_backup_mean():
    root = fresh_root(0.9)
    assert root.fpu_parent_q == pytest.approx(0.9)
    root.visit_count = 2
    root.value_sum = 0.4
    assert root.fpu_parent_q == pytest.approx(0.2)
    # Anchor is not a seeded visit.
    root2 = fresh_root(-0.5)
    assert root2.visit_count == 0
    assert root2.mean_value == 0.0


class ConstantEvaluator:
    def __init__(self, value):
        self.value = value

    def evaluate(self, board):
        moves = list(board.legal_moves)
        return {m: 1.0 / len(moves) for m in moves}, self.value


def test_mcts_search_records_root_anchor():
    mcts = MCTS(ConstantEvaluator(0.75), Config(), random.Random(1))
    dist = mcts.search(chess.Board(), simulations=16)
    assert dist
    assert sum(dist.values()) == pytest.approx(1.0)
    assert mcts.last_stats["root_fpu_anchor"] == pytest.approx(0.75)
    assert mcts.last_stats["simulations_run"] == 16


def test_prior_visit_kl_vectorized_matches_definition():
    priors = [0.5, 0.3, 0.2, 0.0]
    visits = [0.25, 0.25, 0.5, 0.0]
    expected = sum(
        v * math.log(v / max(p, 1e-12)) for p, v in zip(priors, visits) if v > 0
    )
    assert prior_visit_kl(priors, visits) == pytest.approx(expected)
    assert prior_visit_kl(priors, [0.0] * 4) == 0.0
    assert prior_visit_kl([1.0], [1.0]) == pytest.approx(0.0)


def test_dirichlet_noise_vectorized_still_valid_distribution():
    root = Node(prior=1.0)
    moves = list(chess.Board().legal_moves)
    root.expand({m: 1.0 / len(moves) for m in moves}, 0.0)
    add_dirichlet_noise(root, 0.3, 0.1, random.Random(7))
    assert root.priors is not None
    assert sum(root.priors) == pytest.approx(1.0, abs=1e-9)
    assert all(p > 0 for p in root.priors)
    # Base priors untouched (reset path intact).
    assert root.base_priors == [1.0 / len(moves)] * len(moves)


def test_neural_evaluator_priors_are_legal_distribution():
    from azchess.mcts import NeuralEvaluator
    from azchess.model import PolicyValueNetwork

    model = PolicyValueNetwork(Config())
    evaluator = NeuralEvaluator(model)
    boards = [chess.Board(), chess.Board(
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")]
    for board, (priors, value) in zip(
            boards, evaluator.evaluate_batch(boards)):
        assert set(priors) == set(board.legal_moves)
        assert sum(priors.values()) == pytest.approx(1.0, abs=1e-6)
        assert all(p > 0 for p in priors.values())
        assert -1.0 <= value <= 1.0


def test_pool_onnx_export_only_when_checkpoint_changes(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint-001000.pt"
    checkpoint.write_bytes(b"fake-checkpoint-v1")
    pool_onnx = tmp_path / "pool-model.onnx"
    exports = []

    def fake_load(path, device="cpu"):
        model = SimpleNamespace(
            config=SimpleNamespace(input_planes=20))
        return model, {"games_played": 1000, "ema_state_dict": {"w": 1}}

    def fake_export(model, state, out):
        exports.append(str(out))
        Path(out).write_bytes(b"onnx")

    monkeypatch.setattr(train_loop_rust, "load_checkpoint", fake_load)
    monkeypatch.setattr(
        train_loop_rust, "export_weights_onnx", fake_export)

    assert train_loop_rust.load_pool_onnx(checkpoint, pool_onnx) == (1000, 20)
    assert len(exports) == 1
    # Same checkpoint: cached, no second export.
    assert train_loop_rust.load_pool_onnx(checkpoint, pool_onnx) == (1000, 20)
    assert len(exports) == 1
    # Checkpoint content changes: re-export.
    checkpoint.write_bytes(b"fake-checkpoint-v2-different")
    assert train_loop_rust.load_pool_onnx(checkpoint, pool_onnx) == (1000, 20)
    assert len(exports) == 2
    # ONNX deleted but sidecar present: fail-safe full export.
    pool_onnx.unlink()
    assert train_loop_rust.load_pool_onnx(checkpoint, pool_onnx) == (1000, 20)
    assert len(exports) == 3
    # Corrupt sidecar: fail-safe full export, no crash.
    sidecar = tmp_path / "pool-model.onnx.json"
    sidecar.write_text("not json", encoding="utf-8")
    assert train_loop_rust.load_pool_onnx(checkpoint, pool_onnx) == (1000, 20)
    assert len(exports) == 4

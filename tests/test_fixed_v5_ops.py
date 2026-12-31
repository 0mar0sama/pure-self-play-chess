"""Fixed-v5 measurement+ops fixes (review v3 findings 4, 5, 8).

Real intervals against boundary cases, label-symmetric openings with
two genuinely different evaluators, hand-written (non-echoed)
SUMMARY_JSON cross-check failures, crash-recovery diagnosis, UCI
fallback, and EMA-correct checkpoint averaging.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import chess
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from azchess.arena import (
    ArenaResult,
    bayesian_score_ci,
    elo_diff_ci,
    pair_level_se,
    paired_score_ci,
    pentanomial_counts,
    sample_opening,
    wilson_score_ci,
)
from azchess.config import Config
from azchess.model import PolicyValueNetwork
from azchess.train import save_checkpoint

import arena_generic
import average_checkpoints
import stockfish_elo_arena
import tactical_suite
import train_loop_rust
import uci_engine
from train_loop_rust import (
    ReplayMismatch,
    check_replay_meta,
    parse_rust_output,
    verify_binary_sha,
)


# --- finding 4: intervals never collapse ----------------------------------

@pytest.mark.parametrize("wdl", [(0, 0, 20), (20, 0, 0), (0, 20, 0),
                                 (0, 80, 0), (0, 1, 19), (40, 0, 40)])
def test_bayesian_ci_no_boundary_collapse(wdl):
    score, lo, hi = bayesian_score_ci(*wdl)
    assert 0.0 < lo < hi < 1.0
    assert hi - lo > 0.01
    elo, elo_lo, elo_hi = elo_diff_ci(*wdl)
    assert elo_lo is not None and elo_hi is not None
    assert elo_lo < elo_hi


def test_bayesian_ci_boundary_values():
    # 0/20: honest upper bound, not the old collapsed ~0.
    _, lo, hi = bayesian_score_ci(0, 0, 20)
    assert 0.10 < hi < 0.16 and lo < 0.01
    # 20/20 mirrors 0/20.
    _, lo20, hi20 = bayesian_score_ci(20, 0, 0)
    assert lo20 == pytest.approx(1.0 - hi, abs=1e-6)
    assert hi20 == pytest.approx(1.0 - lo, abs=1e-6)
    # All draws 80: narrow (draws are informative) but nonzero.
    _, lo_d, hi_d = bayesian_score_ci(0, 80, 0)
    assert lo_d < 0.5 < hi_d and 0.01 < hi_d - lo_d < 0.05
    # More games at the same score -> narrower interval.
    _, lo1, hi1 = bayesian_score_ci(5, 10, 5)
    _, lo2, hi2 = bayesian_score_ci(20, 40, 20)
    assert hi2 - lo2 < hi1 - lo1


def test_wilson_ci_boundaries():
    assert wilson_score_ci(0, 20)[2] > 0.1
    assert wilson_score_ci(20, 20)[1] < 0.9
    rate, lo, hi = wilson_score_ci(11, 12)
    assert lo < rate < hi and hi - lo > 0.2  # 11/12 is not precise


def test_paired_ci_and_pair_se():
    # Every pair identical still yields nonzero width (prior).
    for pairs in ([0.0] * 40, [0.5] * 40, [1.0] * 40):
        score, lo, hi = paired_score_ci(pairs)
        assert 0.0 < lo < hi < 1.0 and hi - lo > 0.02
    # Pair-level SE is the cluster SE of pair means.
    pairs = [1.0, 0.0, 1.0, 0.0]
    assert pair_level_se(pairs) == pytest.approx(0.288675, abs=1e-5)
    assert pentanomial_counts([0, 0.25, 0.5, 0.75, 1, 0.5]) == {
        "0": 1, "0.25": 1, "0.5": 2, "0.75": 1, "1": 1}
    with pytest.raises(ValueError):
        pentanomial_counts([0.3])
    # Positive within-pair correlation widens the pair interval vs
    # the same W/D/L treated as independent games: 20 pairs of
    # (W,W) and 20 of (L,L) vs alternating splits.
    correlated = [1.0] * 20 + [0.0] * 20
    _, lo_c, hi_c = paired_score_ci(correlated)
    _, lo_u, hi_u = bayesian_score_ci(40, 0, 40)
    assert hi_c - lo_c > hi_u - lo_u


def test_arena_result_summary_uses_pairs():
    result = ArenaResult(wins=30, draws=40, losses=10,
                         pair_scores=[0.75] * 20 + [0.5] * 20)
    summary = result.summary()
    assert summary["ci_method"].startswith("pentanomial")
    assert summary["pair_level_se"] is not None
    assert summary["pentanomial_counts"]["0.75"] == 20
    assert "search_delta" in summary


class _BiasedEvaluator:
    """Deterministic evaluator preferring pawn moves / knight moves."""

    def __init__(self, piece_type, value=0.1):
        self.piece_type = piece_type
        self.value = value

    def evaluate(self, board):
        moves = list(board.legal_moves)
        weights = []
        for move in moves:
            piece = board.piece_at(move.from_square)
            weights.append(10.0 if piece and piece.piece_type == self.piece_type
                           else 1.0)
        total = sum(weights)
        return {m: w / total for m, w in zip(moves, weights)}, self.value

    def evaluate_batch(self, boards):
        return [self.evaluate(b) for b in boards]


def test_sample_opening_label_symmetric():
    config = Config(residual_blocks=1, filters=8, evaluation_simulations=4)
    pawnish = _BiasedEvaluator(chess.PAWN)
    knightish = _BiasedEvaluator(chess.KNIGHT, value=-0.2)
    opening_ab = sample_opening(
        pawnish, knightish, config, random.Random(99),
        temperature_plies=8, simulations=4)
    opening_ba = sample_opening(
        knightish, pawnish, config, random.Random(99),
        temperature_plies=8, simulations=4)
    # Swapping labels yields the identical opening for the same seed.
    assert opening_ab.fen() == opening_ba.fen()
    assert opening_ab.ply() == 8


def test_stockfish_boundary_bounds_honest():
    detail = stockfish_elo_arena.elo_estimate_detail(1320, 0.0, 20, 0, 0, 20)
    assert detail["point_elo"] is None
    assert 900 < detail["upper_bound_elo"] < 1100  # was <~120 collapsed
    detail = stockfish_elo_arena.elo_estimate_detail(1320, 1.0, 20, 20, 0, 0)
    assert detail["point_elo"] is None
    assert 1550 < detail["lower_bound_elo"] < 1750  # was >~2520 collapsed


def test_tactical_opening_moves_track_c3_and_suite_frozen():
    assert "c3" in tactical_suite.OPENING_MOVES
    assert tactical_suite.CASES_V1 == tactical_suite.CASES
    assert len(tactical_suite.CASES) == 12
    assert len(tactical_suite.SUITE_HASH) == 64


# --- finding 5: loop hardening ---------------------------------------------

def _summary_text(**overrides):
    summary = {
        "games": 100, "examples": 1000, "decisive": 60,
        "terminations": {"Termination.CHECKMATE": 60},
        "seed": 7, "sims": 128, "model": "m.onnx",
        "workers": 6, "parallel_per_worker": 17, "evaluator": "ort",
        "c_puct": 0.8, "fpu_reduction": 0.2,
        "dirichlet_alpha": 0.3, "dirichlet_fraction": 0.1,
        "temperature": 1.0, "temperature_plies": 20,
        "forced_playouts": True, "forced_budget": 12,
        "forced_uniform_floor": 4,
        "resign_value": -0.95, "resign_plies": 8, "resign_min_ply": 40,
        "max_plies": 256,
        "plane19_semantics": "claimable_draw_indicator",
        "no_resign_fraction": 0.1, "model_planes": 20,
    }
    summary.update(overrides)
    return (f"decisive 60/100 terminations {{'Termination.CHECKMATE': 60}}\n"
            f"SUMMARY_JSON {json.dumps(summary)}\n"
            "wrote 1000 examples to c.npz\n"), summary


_EXPECTED = {
    "seed": 7, "sims": 128, "model": "m.onnx", "games": 100,
    "workers": 6, "parallel_per_worker": 17, "evaluator": "ort",
    "temperature": 1.0, "forced_playouts": True,
    "resign_value": -0.95, "resign_plies": 8, "max_plies": 256,
    "plane19_semantics": "claimable_draw_indicator",
}


def test_summary_cross_check_handwritten_mismatches():
    # Hand-written summary (not flag-echoing): each v5 field that
    # drifts from what Python requested must refuse the chunk.
    text, _ = _summary_text()
    stats = parse_rust_output(text, expected=dict(_EXPECTED))
    assert stats["positions"] == 1000
    for override in ({"temperature": 0.5}, {"resign_value": -0.9},
                     {"resign_plies": 5}, {"max_plies": 512},
                     {"forced_playouts": False},
                     {"plane19_semantics": "repetition_count_ge3"},
                     {"workers": 1}):
        bad_text, _ = _summary_text(**override)
        with pytest.raises(RuntimeError, match="cross-check failed"):
            parse_rust_output(bad_text, expected=dict(_EXPECTED))
    # Missing v5 field (old binary) also refuses.
    text, summary = _summary_text()
    del summary["plane19_semantics"]
    old_text = f"SUMMARY_JSON {json.dumps(summary)}\n"
    with pytest.raises(RuntimeError, match="cross-check failed"):
        parse_rust_output(old_text, expected=dict(_EXPECTED))


def test_replay_meta_crash_diagnosis(tmp_path):
    meta = {"games_covered": 1000, "branch": str(tmp_path),
            "positions": 5000}
    # Crash after replay save, before meta: positions grew.
    warnings = check_replay_meta(
        meta, 1100, tmp_path, False,
        actual_positions=6200, chunk_games=100)
    assert warnings and "after replay save" in warnings[0]
    # Crash after checkpoint, before replay: positions unchanged.
    with pytest.raises(ReplayMismatch, match="before the replay"):
        check_replay_meta(
            meta, 1100, tmp_path, False,
            actual_positions=5000, chunk_games=100)
    # Replay ahead of checkpoint: wrong pairing.
    with pytest.raises(ReplayMismatch, match="ahead of the checkpoint"):
        check_replay_meta(
            dict(meta, games_covered=1200), 1100, tmp_path, False,
            actual_positions=6200, chunk_games=100)
    # Exact match: silent.
    assert check_replay_meta(
        meta, 1000, tmp_path, False,
        actual_positions=5000, chunk_games=100) == []


def test_verify_binary_sha(tmp_path):
    binary = tmp_path / "selfplay"
    binary.write_bytes(b"v1")
    sha = train_loop_rust.sha256_file(binary)
    assert verify_binary_sha(binary, sha) == sha
    binary.write_bytes(b"v2-rebuilt")
    with pytest.raises(RuntimeError, match="changed during the run"):
        verify_binary_sha(binary, sha)


def test_config_default_json_matches_defaults(capsys, tmp_path):
    loaded = Config.from_json(ROOT / "configs" / "default.json")
    assert loaded == Config()
    assert loaded.value_loss_weight == 1.0
    assert loaded.resign_value == -0.95 and loaded.resign_plies == 8
    # Unknown keys in a user config file are named, not silent.
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"filters": 32, "bogus_key": 1}))
    Config.from_json(bad)
    assert "bogus_key" in capsys.readouterr().err


# --- finding 8: UCI + averaging ---------------------------------------------

@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    ckpt = tmp_path_factory.mktemp("uci5") / "tiny.pt"
    save_checkpoint(
        ckpt,
        PolicyValueNetwork(Config(residual_blocks=1, filters=8)),
        generation=1, games_played=100000)
    return ckpt


def test_uci_search_exception_emits_bestmove(tiny_checkpoint, capsys,
                                             monkeypatch):
    engine = uci_engine.UciEngine(str(tiny_checkpoint), sims=4)
    def boom(*a, **k):
        raise RuntimeError("simulated search crash")
    monkeypatch.setattr(engine.mcts, "search", boom)
    engine.cmd_go([])
    out = capsys.readouterr().out
    assert "info string error: search failed" in out
    bestmoves = [l.split()[1] for l in out.splitlines()
                 if l.startswith("bestmove ")]
    assert len(bestmoves) == 1
    assert chess.Move.from_uci(bestmoves[0]) in chess.Board().legal_moves


def test_uci_infinite_budget_and_weights_report(tiny_checkpoint, capsys):
    engine = uci_engine.UciEngine(str(tiny_checkpoint), sims=8)
    sims, time_limit = engine._budget(["infinite"])
    assert sims > 1_000_000 and time_limit is None  # until stop
    engine.cmd_uci()
    out = capsys.readouterr().out
    assert "weights=" in out and "sha256=" in out
    assert "checkpoint=" in out


def test_uci_default_checkpoint_discovery(tmp_path):
    assert uci_engine.default_checkpoint(tmp_path) is None
    branch = tmp_path / "checkpoints" / "grown4x64-fixed-v4"
    branch.mkdir(parents=True)
    (branch / "checkpoint-001000.pt").write_bytes(b"x")
    (branch / "checkpoint-002000.pt").write_bytes(b"x")
    (branch / "checkpoint-003000-v5.pt").write_bytes(b"x")  # suffixed: skip
    found = uci_engine.default_checkpoint(tmp_path)
    assert found.endswith("checkpoint-002000.pt")
    # fixed-v5 branch wins over fixed-v4 when present.
    v5 = tmp_path / "checkpoints" / "grown4x64-fixed-v5"
    v5.mkdir(parents=True)
    (v5 / "checkpoint-000500.pt").write_bytes(b"x")
    assert uci_engine.default_checkpoint(tmp_path).endswith(
        "checkpoint-000500.pt")


def _checkpoint_with_ema(path, raw_bias, ema_bias, games):
    config = Config(residual_blocks=1, filters=8)
    model = PolicyValueNetwork(config)
    with torch.no_grad():
        model.value_fc2.bias.fill_(raw_bias)
    extra = {}
    if ema_bias is not None:
        ema = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            ema["value_fc2.bias"].fill_(ema_bias)
        extra["ema_state_dict"] = ema
    save_checkpoint(path, model, generation=1, games_played=games,
                    extra=extra)


def test_average_checkpoints_averages_ema(tmp_path):
    a, b, out = tmp_path / "a.pt", tmp_path / "b.pt", tmp_path / "avg.pt"
    _checkpoint_with_ema(a, raw_bias=0.0, ema_bias=1.0, games=100)
    _checkpoint_with_ema(b, raw_bias=2.0, ema_bias=3.0, games=200)
    payload = average_checkpoints.average_checkpoints(
        [str(a), str(b)], str(out))
    # Raw averaged (1.0) AND EMA averaged (2.0), not stale-copied (3.0).
    assert float(payload["model_state_dict"]["value_fc2.bias"][0]) == \
        pytest.approx(1.0)
    assert float(payload["ema_state_dict"]["value_fc2.bias"][0]) == \
        pytest.approx(2.0)
    assert payload["optimizer_state_dict"] is None


def test_average_checkpoints_drops_ema_when_missing(tmp_path, capsys):
    a, b, out = tmp_path / "a.pt", tmp_path / "b.pt", tmp_path / "avg.pt"
    _checkpoint_with_ema(a, raw_bias=0.0, ema_bias=1.0, games=100)
    _checkpoint_with_ema(b, raw_bias=2.0, ema_bias=None, games=200)
    payload = average_checkpoints.average_checkpoints(
        [str(a), str(b)], str(out))
    assert "ema_state_dict" not in payload
    assert "EMA dropped" in capsys.readouterr().out


def test_arena_generic_small_run_protocol(tmp_path):
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    _checkpoint_with_ema(a, raw_bias=0.0, ema_bias=0.0, games=100)
    _checkpoint_with_ema(b, raw_bias=0.0, ema_bias=0.0, games=200)
    out = tmp_path / "arena.jsonl"
    args = arena_generic.parse_args([
        "--a", str(a), "--b", str(b), "--games", "2", "--sims", "2",
        "--temperature-plies", "2", "--out", str(out)])
    with open(out, "w", encoding="utf-8") as handle:
        summary = arena_generic._run_arena(args, None, None, handle)
    assert summary["checkpoint_a_sha256"]
    assert summary["checkpoint_b_sha256"]
    assert len(summary["pair_scores"]) == 1
    assert summary["ci_method"].startswith("pentanomial")
    assert "search_delta" in summary
    header = json.loads(out.read_text().splitlines()[0])
    assert header["type"] == "header"
    assert header["opening_generation"].startswith("label-symmetric")

"""Fixed-v2 search: c_puct/FPU, delta targets, no-resign, paired arena."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import chess
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from azchess.arena import elo_diff_ci, play_arena_match, sample_opening, trinomial_score_ci
from azchess.config import Config
from azchess.mcts import MCTS, Node, select_child
from azchess.parallel import ParallelSelfPlay, delta_probabilities, fresh_root_value
from azchess.self_play import play_self_play_game

E4 = chess.Move.from_uci("e2e4")
D4 = chess.Move.from_uci("d2d4")


def make_config(**overrides):
    """Config with contract fields set via setattr (works before/after
    the Config fields themselves land)."""
    known = {k: v for k, v in overrides.items() if k in Config.__dataclass_fields__}
    config = Config(**known)
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


class UniformEvaluator:
    """White is losing badly: value is perspective-consistent."""

    def evaluate(self, board):
        moves = list(board.legal_moves)
        value = -0.95 if board.turn == chess.WHITE else 0.95
        return {m: 1.0 / len(moves) for m in moves}, value

    def evaluate_batch(self, boards):
        return [self.evaluate(b) for b in boards]


def root_with(parent_q, visited_q, visited_prior=0.01, unvisited_prior=0.1):
    root = Node(prior=1.0)
    root.expand({E4: visited_prior, D4: unvisited_prior})
    root.visit_count = 4
    root.value_sum = parent_q * 4
    child = root.materialize(0)
    child.visit_count = 10
    child.value_sum = -visited_q * 10  # child value is opponent-perspective
    return root


def test_fpu_unvisited_q_tracks_parent_q():
    # Same priors/bonuses; only parent Q changes. Unvisited Q is
    # parent_Q - 0.2, so it wins in a won position, loses in a lost one.
    # (Old FPU Q=0 picked the unvisited move in both.)
    move, _ = select_child(root_with(parent_q=0.8, visited_q=0.0),
                           c_puct=0.8, fpu_reduction=0.2)
    assert move == D4
    move, _ = select_child(root_with(parent_q=-0.8, visited_q=-0.5),
                           c_puct=0.8, fpu_reduction=0.2)
    assert move == E4


def test_c_puct_controls_prior_bonus():
    # Visited move Q=0.3, unvisited high-prior move FPU Q=-0.2.
    root = root_with(parent_q=0.0, visited_q=0.3,
                     visited_prior=0.01, unvisited_prior=0.5)
    move, _ = select_child(root, c_puct=0.1, fpu_reduction=0.2)
    assert move == E4
    root = root_with(parent_q=0.0, visited_q=0.3,
                     visited_prior=0.01, unvisited_prior=0.5)
    move, _ = select_child(root, c_puct=1.5, fpu_reduction=0.2)
    assert move == D4


def test_mcts_config_contract_defaults():
    # Config object without the new fields: contract defaults apply.
    config = SimpleNamespace(simulations=8, max_plies=10)
    mcts = MCTS(UniformEvaluator(), config, rng=random.Random(0))
    dist = mcts.search(chess.Board(), simulations=8, add_root_noise=True)
    assert abs(sum(dist.values()) - 1.0) < 1e-9
    assert mcts.last_stats["c_puct"] == 0.8
    assert mcts.last_stats["fpu_reduction"] == 0.2
    assert mcts.last_stats["simulations_run"] == 8
    assert mcts.last_stats["prior_visit_kl"] >= 0.0
    assert mcts.last_stats["carried_visit_fraction"] == 0.0


def test_delta_target_excludes_carried_visits():
    root = Node(prior=1.0)
    root.expand({E4: 0.5, D4: 0.5})
    a = root.materialize(0)
    b = root.materialize(1)
    snapshot = {E4: 90, D4: 0}  # carried from opponent search
    a.visit_count = 100  # 90 carried + 10 fresh
    b.visit_count = 10   # 10 fresh
    probs, carried_fraction, kl = delta_probabilities(root, snapshot)
    assert probs[E4] == pytest.approx(0.5)  # not 100/110
    assert probs[D4] == pytest.approx(0.5)
    assert carried_fraction == pytest.approx(90 / 110)
    assert kl == pytest.approx(0.0, abs=1e-9)  # delta dist == prior here


def test_fresh_root_value_excludes_carried():
    root = Node(prior=1.0)
    root.visit_count = 100
    root.value_sum = 90 * 0.9 + 10 * -0.9  # carried rosy, fresh dire
    assert fresh_root_value(root, 90, 90 * 0.9) == pytest.approx(-0.9)
    assert fresh_root_value(root, 100, root.value_sum) is None


def _resign_config(no_resign_fraction):
    return make_config(
        simulations=4, max_plies=8, temperature_plies=0,
        resign_value=-0.9, resign_plies=1, resign_min_ply=0,
        no_resign_fraction=no_resign_fraction, c_puct=0.8, fpu_reduction=0.2,
        dirichlet_fraction=0.1,
    )


def test_parallel_no_resign_calibration_game():
    games = ParallelSelfPlay(
        UniformEvaluator(), _resign_config(1.0),
        rng=random.Random(1), show_progress=False,
    ).play_games(games=2, parallel_games=2)
    for game in games:
        assert game.stats["no_resign"] is True
        assert game.stats["would_have_resigned"] is True
        assert game.termination != "resignation"
        assert "carried_visit_fraction" in game.stats
        assert "prior_visit_kl" in game.stats


def test_parallel_resign_when_not_calibration():
    games = ParallelSelfPlay(
        UniformEvaluator(), _resign_config(0.0),
        rng=random.Random(1), show_progress=False,
    ).play_games(games=1, parallel_games=1)
    assert games[0].termination == "resignation"
    assert games[0].stats["would_have_resigned"] is True
    assert games[0].result == -1.0  # White resigns


def test_self_play_no_resign_and_resign():
    config = _resign_config(1.0)
    game = play_self_play_game(
        MCTS(UniformEvaluator(), config, rng=random.Random(2)),
        config, rng=random.Random(2),
    )
    assert game.stats["no_resign"] is True
    assert game.stats["would_have_resigned"] is True
    assert game.termination != "resignation"

    config = _resign_config(0.0)
    game = play_self_play_game(
        MCTS(UniformEvaluator(), config, rng=random.Random(2)),
        config, rng=random.Random(2),
    )
    assert game.termination == "resignation"
    assert game.result == -1.0


def test_paired_arena_same_opening_both_colors():
    config = make_config(max_plies=12, evaluation_simulations=2,
                         c_puct=0.8, fpu_reduction=0.2)
    result = play_arena_match(
        UniformEvaluator(), UniformEvaluator(), games=2, config=config,
        rng=random.Random(7), temperature_plies=4, simulations=2,
    )
    assert len(result.openings) == 1  # one opening, played both colors
    assert len(result.game_results) == 2
    assert result.wins + result.draws + result.losses == 2
    # Seeded opening sampling is reproducible.
    opening1 = sample_opening(UniformEvaluator(), UniformEvaluator(), config,
                              random.Random(7), temperature_plies=4, simulations=2)
    opening2 = sample_opening(UniformEvaluator(), UniformEvaluator(), config,
                              random.Random(7), temperature_plies=4, simulations=2)
    assert opening1.fen() == opening2.fen() == result.openings[0]
    with pytest.raises(ValueError):
        play_arena_match(UniformEvaluator(), UniformEvaluator(), games=3,
                         config=config, rng=random.Random(0))
    with pytest.raises(ValueError):
        play_arena_match(UniformEvaluator(), UniformEvaluator(), games=2,
                         config=config, rng=random.Random(0), simulations=0)


def test_trinomial_ci_and_elo():
    score, lo, hi = trinomial_score_ci(10, 20, 10)
    assert score == 0.5 and lo < 0.5 < hi
    # All draws: Bayesian interval is narrow but NOT collapsed
    # (the old Wald interval returned (0.5, 0.5, 0.5) -- fake
    # precision, review v3 finding 4).
    score, lo, hi = trinomial_score_ci(0, 40, 0)
    assert score == 0.5 and lo < 0.5 < hi and hi - lo < 0.1
    elo, elo_lo, elo_hi = elo_diff_ci(15, 10, 5)
    assert elo > 0 and elo_lo < elo < elo_hi
    # Unbounded at the extremes, reported as None not a fake number.
    assert elo_diff_ci(0, 0, 20)[0] is None
    assert elo_diff_ci(20, 0, 0)[0] is None

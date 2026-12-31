"""Speed package 2026-12-21: fast encoding, lazy nodes, dynamic tasks, refill.

Equivalence is the point: outputs must match the pre-speed-package logic
exactly (reference implementations copied below), only faster.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess
import numpy as np

from azchess.config import Config
from azchess.encoding import _encode_move_unchecked, encode_board, legal_move_indices
from azchess.mcts import MCTS, Node
from azchess.multiprocess import plan_tasks
from azchess.parallel import ParallelSelfPlay

# --- reference (old) encoding logic -------------------------------------

_QUEEN_DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
_KNIGHT_OFFSETS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
_UNDER_PROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def _ref_oriented(square, turn):
    oriented = square if turn == chess.WHITE else chess.square_mirror(square)
    return chess.square_file(oriented), chess.square_rank(oriented)


def ref_encode_board(board):
    planes = np.zeros((20, 8, 8), dtype=np.float32)
    turn, opponent = board.turn, not board.turn
    for color_offset, color in ((0, turn), (6, opponent)):
        for piece_index, piece_type in enumerate(
            (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
        ):
            for square in board.pieces(piece_type, color):
                file, rank = _ref_oriented(square, turn)
                planes[color_offset + piece_index, rank, file] = 1.0
    if board.has_kingside_castling_rights(turn):
        planes[12] = 1.0
    if board.has_queenside_castling_rights(turn):
        planes[13] = 1.0
    if board.has_kingside_castling_rights(opponent):
        planes[14] = 1.0
    if board.has_queenside_castling_rights(opponent):
        planes[15] = 1.0
    if board.ep_square is not None:
        file, rank = _ref_oriented(board.ep_square, turn)
        planes[16, rank, file] = 1.0
    planes[17] = min(board.halfmove_clock, 100) / 100.0
    if board.is_repetition(2):
        planes[18] = 1.0
    # Fixed-v5 plane 19: claimable draw (was is_repetition(3),
    # dead by construction -- the game ends on the claimable
    # position one ply before the third occurrence).
    if board.can_claim_draw():
        planes[19] = 1.0
    return planes


def ref_encode_move(board, move):
    from_file, from_rank = _ref_oriented(move.from_square, board.turn)
    to_file, to_rank = _ref_oriented(move.to_square, board.turn)
    dx, dy = to_file - from_file, to_rank - from_rank
    if move.promotion in _UNDER_PROMOTIONS:
        plane = 64 + _UNDER_PROMOTIONS.index(move.promotion) * 3 + (dx + 1)
    elif (dx, dy) in _KNIGHT_OFFSETS:
        plane = 56 + _KNIGHT_OFFSETS.index((dx, dy))
    else:
        distance = max(abs(dx), abs(dy))
        direction = (0 if dx == 0 else dx // abs(dx), 0 if dy == 0 else dy // abs(dy))
        plane = _QUEEN_DIRECTIONS.index(direction) * 7 + (distance - 1)
    return (from_rank * 8 + from_file) * 73 + plane


def random_boards(count=300, seed=0):
    rng = random.Random(seed)
    boards = []
    for _ in range(count):
        board = chess.Board()
        for _ in range(rng.randrange(0, 100)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        boards.append(board)
    # Targeted positions: castling, en passant, promotions (incl. black
    # underpromotion), halfmove clock.
    for fen in (
        chess.STARTING_FEN,
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 37 1",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "8/P7/8/8/8/8/k6K/8 w - - 0 1",
        "8/8/8/8/8/8/K6k/1p6 b - - 99 1",
        "1r6/P7/8/8/8/8/k6K/8 w - - 0 1",
        "8/8/8/8/8/8/K6k/1P6 b - - 0 1",
    ):
        boards.append(chess.Board(fen))
    return boards


def test_encode_board_matches_reference():
    for board in random_boards():
        assert np.array_equal(encode_board(board), ref_encode_board(board)), board.fen()


def test_move_indices_match_reference():
    for board in random_boards():
        expected = {move: ref_encode_move(board, move) for move in board.legal_moves}
        assert legal_move_indices(board) == expected, board.fen()
        for move, index in expected.items():
            assert _encode_move_unchecked(board, move) == index


# --- lazy nodes ----------------------------------------------------------


class UniformEvaluator:
    def evaluate(self, board):
        moves = list(board.legal_moves)
        return {move: 1.0 / len(moves) for move in moves}, 0.0

    def evaluate_batch(self, boards):
        return [self.evaluate(board) for board in boards]


def test_expansion_allocates_no_child_nodes():
    root = Node(prior=1.0)
    priors, _ = UniformEvaluator().evaluate(chess.Board())
    root.expand(priors)
    assert root.is_expanded
    assert root.children == {}  # lazy: nothing materialized yet
    assert len(root.moves) == 20
    assert root.child_visits() == [0] * 20


def test_lazy_search_finds_mate_in_1_uniform_priors():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1")
    probs = MCTS(UniformEvaluator(), Config(), rng=random.Random(0)).search(
        board, simulations=400
    )
    assert max(probs, key=probs.get) == chess.Move.from_uci("a1a8")
    assert abs(sum(probs.values()) - 1.0) < 1e-9


def test_lazy_search_visit_accounting():
    probs = MCTS(UniformEvaluator(), Config(), rng=random.Random(1)).search(
        chess.Board(), simulations=64, add_root_noise=True
    )
    assert len(probs) == 20
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    # 64 sims cannot visit every move many times; unvisited stay exactly 0.
    assert all(0.0 <= p <= 1.0 for p in probs.values())


def test_tree_reuse_carryover_preserves_visits():
    config = Config(simulations=16, temperature_plies=0, max_plies=256)
    sp = ParallelSelfPlay(
        UniformEvaluator(), config, rng=random.Random(3), show_progress=False
    )
    state = sp._new_state()
    sp._initialize_roots([state])
    for _ in range(config.simulations):
        sp._simulate_once([state])
    root_before = state.root
    visits_before = dict(
        zip(root_before.moves, root_before.child_visits())
    )
    sp._advance(state)
    assert not state.finished
    # Played move is the most-visited (temperature 0); its subtree, with
    # visit counts intact, must become the next root.
    played = max(visits_before, key=visits_before.get)
    assert state.root is root_before.children[played]
    assert state.root.visit_count == visits_before[played]
    assert state.root.is_expanded


def test_dirichlet_reset_from_base_priors():
    config = Config(simulations=4)
    sp = ParallelSelfPlay(
        UniformEvaluator(), config, rng=random.Random(4), show_progress=False
    )
    state = sp._new_state()
    sp._initialize_roots([state])
    assert state.root.priors != state.root.base_priors  # noise applied
    state.root.reset_priors_to_base()
    assert state.root.priors == state.root.base_priors


# --- dynamic tasks + refill ----------------------------------------------


def test_plan_tasks_dynamic():
    plan = plan_tasks(100, workers=6, parallel_games=100)
    assert sum(games for games, _ in plan) == 100
    assert len(plan) == 6  # laptop-tuned: full-width batch, refill keeps it full
    assert all(1 <= slots <= games for games, slots in plan)
    assert plan_tasks(0, 6, 100) == []
    assert sum(g for g, _ in plan_tasks(7, 6, 7)) == 7


def test_refill_keeps_batch_full_and_completes_all():
    batch_sizes = []

    class RecordingEvaluator(UniformEvaluator):
        def evaluate_batch(self, boards):
            batch_sizes.append(len(boards))
            return super().evaluate_batch(boards)

    config = Config(simulations=4, temperature_plies=0, max_plies=6)
    sp = ParallelSelfPlay(
        RecordingEvaluator(), config, rng=random.Random(5), show_progress=False
    )
    games = sp.play_games(games=6, parallel_games=2)
    assert len(games) == 6
    assert all(game.plies > 0 for game in games)
    # Inference batches reach the full parallel width (refill works).
    assert max(batch_sizes) == 2

from __future__ import annotations

import random
from dataclasses import dataclass, field

import chess
import numpy as np

from .config import Config
from .encoding import encode_board, encode_move
from .mcts import MCTS, config_value


@dataclass
class TrainingExample:
    planes: np.ndarray
    policy_indices: np.ndarray
    policy_probabilities: np.ndarray
    player: chess.Color
    result: float = 0.0
    # Fixed-v4 (2026-12-23 surgery bundle):
    # - policy_weight/value_weight: pool-opponent positions are
    #   recorded value-only (policy 0, value 1) so the value label
    #   distribution is unbiased without teaching the current net
    #   to imitate the older pool net's search (deep review F4).
    # - root_q: fresh root search value at recording time (side to
    #   move perspective), stored for a later lambda-blend value
    #   target (F10); root_q_valid False for pre-v4 examples.
    policy_weight: float = 1.0
    value_weight: float = 1.0
    root_q: float = 0.0
    root_q_valid: bool = False


@dataclass
class SelfPlayGame:
    examples: list[TrainingExample]
    result: float  # From White's perspective: 1, 0, or -1.
    plies: int
    termination: str
    # Instrumentation: carried_visit_fraction, prior_visit_kl (means over
    # measured plies), no_resign, would_have_resigned. Default keeps old
    # positional constructions working.
    stats: dict = field(default_factory=dict)


def no_resign_game(config, rng: random.Random) -> bool:
    """AlphaZero calibration games: a fraction play without resignation
    so the resign threshold's false-positive rate is measurable."""
    fraction = float(config_value(config, "no_resign_fraction", 0.1))
    return rng.random() < min(1.0, max(0.0, fraction))


def play_self_play_game(
    mcts: MCTS,
    config: Config | None = None,
    rng: random.Random | None = None,
) -> SelfPlayGame:
    config = config or Config()
    rng = rng or random.Random()
    board = chess.Board()
    for _ in range(config_value(config, "random_opening_plies", 0)):
        if board.is_game_over(claim_draw=True):
            break
        board.push(rng.choice(list(board.legal_moves)))
    examples: list[TrainingExample] = []
    # Index of the exact-terminal value-only example (fixed-v6),
    # whose draw label must bypass draw contempt in finish labeling.
    exact_terminal_index: int | None = None

    def record_value_only(board: chess.Board) -> None:
        """Append current position value-only (policy 0, value 1,
        root_q invalid): terminal positions and the resign root.
        Uniform probs over legal moves are placeholders keeping
        probs-sum validation exact; checkmate/stalemate have no
        legal moves and record empty indices/probs."""
        moves = list(board.legal_moves)
        examples.append(TrainingExample(
            planes=encode_board(
                board,
                input_planes=int(config_value(config, "input_planes", 20)),
            ),
            policy_indices=np.array(
                [encode_move(board, move) for move in moves],
                dtype=np.int64),
            policy_probabilities=(
                np.full(len(moves), 1.0 / len(moves), dtype=np.float32)
                if moves else np.zeros(0, dtype=np.float32)),
            player=board.turn,
            policy_weight=0.0,
            value_weight=1.0,
            root_q=0.0,
            root_q_valid=False,
        ))

    no_resign = no_resign_game(config, rng)
    would_have_resigned = False
    resign_streak = {chess.WHITE: 0, chess.BLACK: 0}
    resigned_by: chess.Color | None = None
    kl_sum = 0.0
    measured = 0
    temperature_plies = config_value(config, "temperature_plies", 20)
    temperature = config_value(config, "temperature", 1.0)

    while not board.is_game_over(claim_draw=True) and board.ply() < config.max_plies:
        visit_probabilities = mcts.search(
            board,
            simulations=config.simulations,
            add_root_noise=True,
        )
        if not visit_probabilities:
            break
        kl_sum += float(mcts.last_stats.get("prior_visit_kl", 0.0))
        measured += 1

        # Resignation from the net's own fresh root value (this search
        # builds a fresh root every ply, so no carried visits pollute
        # it; Python self-play has no forced playouts to exclude).
        resign_value = config_value(config, "resign_value", 0.0)
        if resign_value < 0 and board.ply() >= config_value(config, "resign_min_ply", 40):
            side = board.turn
            if mcts.last_stats.get("root_value", 0.0) < resign_value:
                resign_streak[side] += 1
            else:
                resign_streak[side] = 0
            if resign_streak[side] >= config_value(config, "resign_plies", 8):
                would_have_resigned = True
                if not no_resign:
                    resigned_by = side
                    # Fixed-v6 (finding 6): record the resign root
                    # value-only with the exact -1 label (assigned
                    # below); pre-v6 it returned unrecorded, so the
                    # most-lost roots never trained value.
                    record_value_only(board)
                    break

        moves = list(visit_probabilities)
        probabilities = np.array(
            [visit_probabilities[move] for move in moves], dtype=np.float64
        )
        probabilities = probabilities / probabilities.sum()

        examples.append(
            TrainingExample(
                planes=encode_board(
                    board,
                    input_planes=int(config_value(config, "input_planes", 20)),
                ),
                policy_indices=np.array(
                    [encode_move(board, move) for move in moves], dtype=np.int64
                ),
                policy_probabilities=probabilities.astype(np.float32),
                player=board.turn,
                root_q=float(mcts.last_stats.get("root_value", 0.0)),
                root_q_valid=True,
            )
        )

        if board.ply() < temperature_plies and temperature > 0:
            adjusted = probabilities ** (1.0 / temperature)
            adjusted = adjusted / adjusted.sum()
            move = rng.choices(moves, weights=adjusted, k=1)[0]
        else:
            move = moves[int(np.argmax(probabilities))]
        board.push(move)

    if resigned_by is not None:
        result = -1.0 if resigned_by == chess.WHITE else 1.0
        termination = "resignation"
    else:
        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            result = 0.0
            termination = "max_plies" if outcome is None else str(outcome.termination)
        else:
            result = 1.0 if outcome.winner == chess.WHITE else -1.0
            termination = str(outcome.termination)
        if outcome is not None:
            # Fixed-v6 (finding 6): record the final terminal
            # position value-only with its exact label -- checkmate
            # side-to-move -1, stalemate/insufficient/claimable and
            # other draws 0.  Pre-v6 only claimable draws were
            # recorded (Rust) / nothing here, so value never saw a
            # checkmated side to move labeled -1.  max_plies is an
            # adjudication, not a chess terminal, and is not
            # recorded.  Player is the side to move at the final
            # position, so the sign assignment below is exact.
            exact_terminal_index = len(examples)
            record_value_only(board)

    for index, example in enumerate(examples):
        if result == 0.0 and index == exact_terminal_index:
            example.result = 0.0  # exact terminal draw, no contempt
        else:
            example.result = (
                -config.draw_contempt
                if result == 0.0
                else (result if example.player == chess.WHITE else -result)
            )

    return SelfPlayGame(
        examples=examples,
        result=result,
        plies=board.ply(),
        termination=termination,
        stats={
            "carried_visit_fraction": 0.0,  # fresh root every ply here
            "prior_visit_kl": kl_sum / measured if measured else 0.0,
            "measured_plies": measured,
            "no_resign": no_resign,
            "would_have_resigned": would_have_resigned,
        },
    )

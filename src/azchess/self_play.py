from __future__ import annotations

import random
from dataclasses import dataclass

import chess
import numpy as np

from .config import Config
from .encoding import encode_board, encode_move
from .mcts import MCTS


@dataclass
class TrainingExample:
    planes: np.ndarray
    policy_indices: np.ndarray
    policy_probabilities: np.ndarray
    player: chess.Color
    result: float = 0.0


@dataclass
class SelfPlayGame:
    examples: list[TrainingExample]
    result: float  # From White's perspective: 1, 0, or -1.
    plies: int
    termination: str


def play_self_play_game(
    mcts: MCTS,
    config: Config | None = None,
    rng: random.Random | None = None,
) -> SelfPlayGame:
    config = config or Config()
    rng = rng or random.Random()
    board = chess.Board()
    for _ in range(config.random_opening_plies):
        if board.is_game_over(claim_draw=False):
            break
        board.push(rng.choice(list(board.legal_moves)))
    examples: list[TrainingExample] = []

    while not board.is_game_over(claim_draw=False) and board.ply() < config.max_plies:
        visit_probabilities = mcts.search(
            board,
            simulations=config.simulations,
            add_root_noise=True,
        )
        if not visit_probabilities:
            break

        moves = list(visit_probabilities)
        probabilities = np.array(
            [visit_probabilities[move] for move in moves], dtype=np.float64
        )
        probabilities = probabilities / probabilities.sum()

        examples.append(
            TrainingExample(
                planes=encode_board(board),
                policy_indices=np.array(
                    [encode_move(board, move) for move in moves], dtype=np.int64
                ),
                policy_probabilities=probabilities.astype(np.float32),
                player=board.turn,
            )
        )

        if board.ply() < config.temperature_plies and config.temperature > 0:
            adjusted = probabilities ** (1.0 / config.temperature)
            adjusted = adjusted / adjusted.sum()
            move = rng.choices(moves, weights=adjusted, k=1)[0]
        else:
            move = moves[int(np.argmax(probabilities))]
        board.push(move)

    outcome = board.outcome(claim_draw=False)
    if outcome is None or outcome.winner is None:
        result = 0.0
        termination = "max_plies" if outcome is None else str(outcome.termination)
    else:
        result = 1.0 if outcome.winner == chess.WHITE else -1.0
        termination = str(outcome.termination)

    for example in examples:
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
    )
